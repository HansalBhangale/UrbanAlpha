import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
import h3
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import (
    apply_conformal_cqr,
    enforce_non_crossing,
    evaluate_avm_predictions,
    fit_conformal_cqr,
)
from src.models.tabular import build_avm_dataset, get_physical_feature_groups, load_config


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dynamic_graph_tensors(
    cfg: dict,
    hex_ids: list[str],
    quarters: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build dynamic graph tensors of shape:
      adj_mask : (T, N, N) float32 binary mask (spatial H3 ring-1 + dynamic infra edges + self-loops)
      edge_feat: (T, N, N, 3) float32 [is_spatial_adj, is_infra_edge, proximity_weight]
    Auto-detects column schema from mmr_dynamic_edges.parquet / mmr_base_edges.parquet.
    """
    n_nodes = len(hex_ids)
    n_q = len(quarters)
    h2i = {h: i for i, h in enumerate(hex_ids)}
    q2i = {q: i for i, q in enumerate(quarters)}

    adj_mask = np.zeros((n_q, n_nodes, n_nodes), dtype=np.float32)
    edge_feat = np.zeros((n_q, n_nodes, n_nodes, 3), dtype=np.float32)

    # 1. Always guarantee self-loops + H3 spatial ring-1 connectivity across all quarters
    for i, h in enumerate(hex_ids):
        adj_mask[:, i, i] = 1.0
        edge_feat[:, i, i, 0] = 1.0
        edge_feat[:, i, i, 2] = 1.0
        for nb in h3.grid_disk(h, 1):
            j = h2i.get(nb)
            if j is not None and j != i:
                adj_mask[:, i, j] = 1.0
                edge_feat[:, i, j, 0] = 1.0
                edge_feat[:, i, j, 2] = 0.85

    # 2. Overlay dynamic transit/commute edges from mmr_dynamic_edges.parquet (if present)
    dyn_path = Path(cfg["paths"]["dynamic_edges_parquet"])
    base_path = Path(cfg["paths"]["base_edges_parquet"])
    edge_path = dyn_path if dyn_path.exists() else (base_path if base_path.exists() else None)

    if edge_path is not None:
        edf = pd.read_parquet(edge_path)
        src_col = next((c for c in ("src_h3", "source", "u", "h3_src") if c in edf.columns), None)
        dst_col = next((c for c in ("dst_h3", "target", "v", "h3_dst") if c in edf.columns), None)
        q_col = "quarter" if "quarter" in edf.columns else None

        # Detect weight / travel-time / edge-type columns
        tt_col = next((c for c in edf.columns if "travel_time" in c.lower() or "commute" in c.lower()), None)
        wt_col = next((c for c in edf.columns if "weight" in c.lower() or "strength" in c.lower()), None)
        type_col = next((c for c in edf.columns if "type" in c.lower() or "infra" in c.lower()), None)

        if src_col and dst_col:
            edf = edf[edf[src_col].isin(h2i) & edf[dst_col].isin(h2i)].copy()
            src_idx = edf[src_col].map(h2i).to_numpy(dtype=np.int64)
            dst_idx = edf[dst_col].map(h2i).to_numpy(dtype=np.int64)

            if tt_col is not None:
                tt = pd.to_numeric(edf[tt_col], errors="coerce").fillna(30.0).to_numpy(dtype=np.float32)
                prox = np.exp(-np.clip(tt, 1.0, 120.0) / 35.0)
            elif wt_col is not None:
                w = pd.to_numeric(edf[wt_col], errors="coerce").fillna(0.5).to_numpy(dtype=np.float32)
                prox = np.clip(w / (np.percentile(w, 95) + 1e-6), 0.1, 1.0)
            else:
                prox = np.full(len(edf), 0.75, dtype=np.float32)

            if type_col is not None:
                t_str = edf[type_col].astype(str).str.lower()
                is_infra = (~t_str.str.contains("spatial|ring|base|h3")).to_numpy(dtype=np.float32)
            else:
                is_infra = np.ones(len(edf), dtype=np.float32)

            if q_col is not None:
                valid_q = edf[q_col].isin(q2i).to_numpy()
                qi = edf.loc[valid_q, q_col].map(q2i).to_numpy(dtype=np.int64)
                si, di = src_idx[valid_q], dst_idx[valid_q]
                pi, ii = prox[valid_q], is_infra[valid_q]
                adj_mask[qi, si, di] = 1.0
                adj_mask[qi, di, si] = 1.0
                edge_feat[qi, si, di, 1] = np.maximum(edge_feat[qi, si, di, 1], ii)
                edge_feat[qi, di, si, 1] = np.maximum(edge_feat[qi, di, si, 1], ii)
                edge_feat[qi, si, di, 2] = np.maximum(edge_feat[qi, si, di, 2], pi)
                edge_feat[qi, di, si, 2] = np.maximum(edge_feat[qi, di, si, 2], pi)
            else:
                adj_mask[:, src_idx, dst_idx] = 1.0
                adj_mask[:, dst_idx, src_idx] = 1.0
                edge_feat[:, src_idx, dst_idx, 1] = np.maximum(edge_feat[:, src_idx, dst_idx, 1], is_infra)
                edge_feat[:, dst_idx, src_idx, 1] = np.maximum(edge_feat[:, dst_idx, src_idx, 1], is_infra)
                edge_feat[:, src_idx, dst_idx, 2] = np.maximum(edge_feat[:, src_idx, dst_idx, 2], prox)
                edge_feat[:, dst_idx, src_idx, 2] = np.maximum(edge_feat[:, dst_idx, src_idx, 2], prox)

    return adj_mask, edge_feat


class DenseEdgeGATv2Layer(nn.Module):
    """Edge-conditioned GATv2 layer over dense N x N graph (exact, zero PyG wheel dependency)."""

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 3, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        assert out_dim % heads == 0
        self.heads = heads
        self.head_dim = out_dim // heads

        self.W_l = nn.Linear(in_dim, out_dim, bias=False)
        self.W_r = nn.Linear(in_dim, out_dim, bias=False)
        self.W_v = nn.Linear(in_dim, out_dim, bias=False)
        self.W_e = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn)

        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, adj_mask: torch.Tensor, edge_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h: (N, D), adj_mask: (N, N), edge_feat: (N, N, E)
        N = h.size(0)
        hl = self.W_l(h).view(N, self.heads, self.head_dim)
        hr = self.W_r(h).view(N, self.heads, self.head_dim)
        hv = self.W_v(h).view(N, self.heads, self.head_dim)
        he = self.W_e(edge_feat).view(N, N, self.heads, self.head_dim)

        # GATv2 dynamic attention: LeakyReLU(W_l h_i + W_r h_j + W_e e_ij)
        pair = F.leaky_relu(hl.unsqueeze(1) + hr.unsqueeze(0) + he, negative_slope=0.2)
        logits = (pair * self.attn.view(1, 1, self.heads, self.head_dim)).sum(dim=-1)  # (N, N, H)

        mask = (adj_mask > 0.5).unsqueeze(-1)  # (N, N, 1)
        logits = logits.masked_fill(~mask, -1e9)
        alpha = torch.softmax(logits, dim=1)  # softmax over neighbors j
        alpha_drop = self.drop(alpha)

        # Aggregate neighbor values: (N, H, head_dim)
        agg = torch.einsum("ijh,jhd->ihd", alpha_drop, hv).reshape(N, -1)
        out = self.norm(self.res_proj(h) + self.drop(self.out_proj(agg)))
        return F.elu(out), alpha.mean(dim=-1)


class SpatiotemporalAVMGAT(nn.Module):
    """
    Hybrid Spatiotemporal GATv2 for Fundamental Fair-Value AVM:
      1. Causal Temporal GRU over trailing W quarters of physical features (captures urbanization trajectory)
      2. 2-Layer Edge-Conditioned GATv2 over dynamic H3 + transit graph (captures spatial & commute spillovers)
      3. Linear Physical Skip Head + Non-Crossing Multi-Quantile Output Head (q10, q50, q90)
    """

    def __init__(self, in_dim: int, hidden_dim: int = 32, edge_dim: int = 3, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.input_drop = nn.Dropout(0.15)
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.gat1 = DenseEdgeGATv2Layer(hidden_dim, hidden_dim, edge_dim=edge_dim, heads=heads, dropout=dropout)
        self.gat2 = DenseEdgeGATv2Layer(hidden_dim, hidden_dim, edge_dim=edge_dim, heads=heads, dropout=dropout)

        # Linear skip directly from current-quarter standardized physical features (stabilizes extrapolation)
        self.linear_skip = nn.Linear(in_dim, 1)
        # Residual & quantile spread heads from spatiotemporal graph representation
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),  # [q50_res, raw_d_low, raw_d_high]
        )

    def forward(
        self, x_seq: torch.Tensor, adj_mask: torch.Tensor, edge_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x_seq: (N, W, F)
        x_curr = x_seq[:, -1, :]
        _, h_last = self.gru(self.input_drop(x_seq))
        h = h_last.squeeze(0)  # (N, hidden_dim)

        h, _ = self.gat1(h, adj_mask, edge_feat)
        h, attn_w = self.gat2(h, adj_mask, edge_feat)

        out = self.head(h)
        q50 = self.linear_skip(x_curr).squeeze(-1) + out[:, 0]
        # Positive softplus offsets guarantee non-crossing quantiles by construction
        d_low = F.softplus(out[:, 1]) + 0.03
        d_high = F.softplus(out[:, 2]) + 0.03
        q10 = q50 - d_low
        q90 = q50 + d_high
        return torch.stack([q10, q50, q90], dim=-1), attn_w


def multi_quantile_loss(preds: torch.Tensor, target: torch.Tensor, alphas=(0.10, 0.50, 0.90)) -> torch.Tensor:
    losses = []
    for k, a in enumerate(alphas):
        err = target - preds[:, k]
        losses.append(torch.maximum(a * err, (a - 1.0) * err).mean())
    return sum(losses) / len(losses)


def _panel_row_mask(panel: pd.DataFrame, fit_rows: pd.DataFrame) -> pd.Series:
    """Select panel rows matching the (quarter, h3_id) keys of the training rows only."""
    keys = pd.MultiIndex.from_frame(panel[["quarter", "h3_id"]])
    fit_keys = pd.MultiIndex.from_frame(fit_rows[["quarter", "h3_id"]])
    return pd.Series(keys.isin(fit_keys), index=panel.index)


def prepare_spatiotemporal_features(
    panel: pd.DataFrame,
    hex_ids: list[str],
    quarters: list[str],
    base_feats: list[str],
    sat_emb_cols: list[str],
    fit_rows: pd.DataFrame,
    n_pca: int = 6,
) -> np.ndarray:
    """
    Build strictly leak-free standardized feature tensor X of shape (T, N, F).
    Imputer, StandardScaler, and Satellite PCA are fitted ONLY on the given training rows
    (never validation hexes or future quarters), then applied to the full panel tensor.
    """
    df = panel.copy()
    tr_mask = _panel_row_mask(panel, fit_rows)
    assert tr_mask.any(), "No training rows matched panel (quarter, h3_id) keys."

    # Fit Satellite PCA strictly on training rows
    if sat_emb_cols:
        imp_s = SimpleImputer(strategy="median")
        scl_s = StandardScaler()
        pca = PCA(n_components=min(n_pca, len(sat_emb_cols)), random_state=42)
        imp_s.fit(df.loc[tr_mask, sat_emb_cols])
        scl_s.fit(imp_s.transform(df.loc[tr_mask, sat_emb_cols]))
        pca.fit(scl_s.transform(imp_s.transform(df.loc[tr_mask, sat_emb_cols])))

        Z_all = pca.transform(scl_s.transform(imp_s.transform(df[sat_emb_cols])))
        pca_cols = [f"sat_pca_{i:02d}" for i in range(Z_all.shape[1])]
        for i, c in enumerate(pca_cols):
            df[c] = Z_all[:, i]
    else:
        pca_cols = []

    feats = base_feats + pca_cols
    imp_f = SimpleImputer(strategy="median")
    scl_f = StandardScaler()

    imp_f.fit(df.loc[tr_mask, feats])
    scl_f.fit(imp_f.transform(df.loc[tr_mask, feats]))
    X_flat = np.clip(scl_f.transform(imp_f.transform(df[feats])), -6.0, 6.0).astype(np.float32)

    df_idx = df[["quarter", "h3_id"]].copy()
    q2i = {q: i for i, q in enumerate(quarters)}
    h2i = {h: i for i, h in enumerate(hex_ids)}

    X_tensor = np.zeros((len(quarters), len(hex_ids), len(feats)), dtype=np.float32)
    qi = df_idx["quarter"].map(q2i).to_numpy()
    hi = df_idx["h3_id"].map(h2i).to_numpy()
    X_tensor[qi, hi, :] = X_flat
    return X_tensor


def get_seq_window(X_tensor: np.ndarray, t_idx: int, window: int = 4) -> np.ndarray:
    """Return causal sequence (N, W, F) ending at quarter t_idx (left-padded if near start)."""
    start = max(0, t_idx - window + 1)
    seq = X_tensor[start : t_idx + 1]  # (L, N, F)
    if seq.shape[0] < window:
        pad = np.repeat(seq[:1], window - seq.shape[0], axis=0)
        seq = np.concatenate([pad, seq], axis=0)
    return np.transpose(seq, (1, 0, 2))  # (N, W, F)


def train_single_gat_model(
    X_tensor: np.ndarray,
    adj_mask: np.ndarray,
    edge_feat: np.ndarray,
    train_targets: dict[int, tuple[np.ndarray, np.ndarray]],
    val_targets: dict[int, tuple[np.ndarray, np.ndarray]] | None,
    device: torch.device,
    window: int = 4,
    hidden_dim: int = 32,
    epochs: int = 220,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
) -> SpatiotemporalAVMGAT:
    set_seed(seed)
    in_dim = X_tensor.shape[-1]
    model = SpatiotemporalAVMGAT(in_dim=in_dim, hidden_dim=hidden_dim, edge_dim=edge_feat.shape[-1], heads=4, dropout=0.25).to(device)

    # Initialize linear skip bias to mean training log-price for fast, stable convergence
    all_y = np.concatenate([y for _, y in train_targets.values()])
    y_mean = float(np.mean(all_y))
    with torch.no_grad():
        model.linear_skip.bias.fill_(y_mean)

    # Pre-stage tensors for labeled training/validation quarters on device
    staged = {}
    all_q_indices = set(train_targets.keys()) | (set(val_targets.keys()) if val_targets else set())
    for qi in all_q_indices:
        staged[qi] = (
            torch.tensor(get_seq_window(X_tensor, qi, window), dtype=torch.float32, device=device),
            torch.tensor(adj_mask[qi], dtype=torch.float32, device=device),
            torch.tensor(edge_feat[qi], dtype=torch.float32, device=device),
        )

    tr_tensors = {
        qi: (torch.tensor(idx, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.float32, device=device))
        for qi, (idx, y) in train_targets.items()
    }
    val_tensors = (
        {
            qi: (torch.tensor(idx, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.float32, device=device))
            for qi, (idx, y) in val_targets.items()
        }
        if val_targets
        else None
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_loss = float("inf")
    best_state = None
    patience = 35
    bad_epochs = 0

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        total_loss = 0.0
        total_n = 0

        for qi, (node_idx, y_vec) in tr_tensors.items():
            x_seq, a_m, e_f = staged[qi]
            preds, _ = model(x_seq, a_m, e_f)
            loss_q = multi_quantile_loss(preds[node_idx], y_vec)
            # Small Huber anchor on q50 stabilizes early gradients
            loss_q = loss_q + 0.15 * F.smooth_l1_loss(preds[node_idx, 1], y_vec, beta=0.15)
            total_loss = total_loss + loss_q * len(node_idx)
            total_n += len(node_idx)

        loss = total_loss / max(total_n, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if val_tensors:
            model.eval()
            with torch.no_grad():
                v_loss, v_n = 0.0, 0
                for qi, (node_idx, y_vec) in val_tensors.items():
                    x_seq, a_m, e_f = staged[qi]
                    preds, _ = model(x_seq, a_m, e_f)
                    v_loss += multi_quantile_loss(preds[node_idx], y_vec).item() * len(node_idx)
                    v_n += len(node_idx)
                v_loss /= max(v_n, 1)

            if v_loss < best_loss - 1e-4:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_quarter(
    model: SpatiotemporalAVMGAT,
    X_tensor: np.ndarray,
    adj_mask: np.ndarray,
    edge_feat: np.ndarray,
    q_idx: int,
    device: torch.device,
    window: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        x_seq = torch.tensor(get_seq_window(X_tensor, q_idx, window), dtype=torch.float32, device=device)
        a_m = torch.tensor(adj_mask[q_idx], dtype=torch.float32, device=device)
        e_f = torch.tensor(edge_feat[q_idx], dtype=torch.float32, device=device)
        preds, attn = model(x_seq, a_m, e_f)
    return preds.cpu().numpy(), attn.cpu().numpy()


def fit_predict_gat_fold(
    panel: pd.DataFrame,
    avm_df: pd.DataFrame,
    hex_ids: list[str],
    quarters: list[str],
    adj_mask: np.ndarray,
    edge_feat: np.ndarray,
    train_quarters: list[str],
    test_quarter: str,
    base_feats: list[str],
    sat_emb_cols: list[str],
    device: torch.device,
    n_seeds: int = 5,
    window: int = 4,
    alpha: float = 0.20,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """
    Leak-free ST-GATv2 fold:
      1. Fit Scaler + Sat PCA strictly on train_quarters
      2. Run 5-fold hex-grouped CV inside train_quarters to compute CQR offset q_hat AND get out-of-hex early stopping
      3. Ensemble n_seeds models trained on train_quarters (with 15% hex-grouped validation split for early stopping)
      4. Predict test_quarter + apply CQR offset q_hat
    """
    h2i = {h: i for i, h in enumerate(hex_ids)}
    q2i = {q: i for i, q in enumerate(quarters)}

    tr_obs = avm_df[avm_df["quarter"].isin(train_quarters)].copy()
    te_obs = avm_df[avm_df["quarter"] == test_quarter].copy()

    def build_target_dict(sub_df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for q, grp in sub_df.groupby("quarter"):
            out[q2i[q]] = (
                grp["h3_id"].map(h2i).to_numpy(dtype=np.int64),
                grp["log_price"].to_numpy(dtype=float),
            )
        return out

    # 1. Hex-grouped 5-fold CV inside tr_obs for unbiased CQR calibration
    gkf = GroupKFold(n_splits=5)
    cal_y, cal_q10, cal_q90 = [], [], []
    for fold_i, (s_tr, s_val) in enumerate(gkf.split(tr_obs, groups=tr_obs["h3_id"])):
        sub_tr = tr_obs.iloc[s_tr]
        sub_val = tr_obs.iloc[s_val]
        X_fold = prepare_spatiotemporal_features(
            panel, hex_ids, quarters, base_feats, sat_emb_cols, fit_rows=sub_tr, n_pca=6
        )
        tr_dict = build_target_dict(sub_tr)
        val_dict = build_target_dict(sub_val)

        m = train_single_gat_model(
            X_fold, adj_mask, edge_feat, tr_dict, val_dict, device=device, window=window, seed=100 + fold_i
        )
        for qi, (n_idx, y_vec) in val_dict.items():
            p_all, _ = predict_quarter(m, X_fold, adj_mask, edge_feat, qi, device=device, window=window)
            cal_y.append(y_vec)
            cal_q10.append(p_all[n_idx, 0])
            cal_q90.append(p_all[n_idx, 2])

    q_hat = fit_conformal_cqr(np.concatenate(cal_y), np.concatenate(cal_q10), np.concatenate(cal_q90), alpha=alpha)

    # 2. Multi-seed ensemble using rotating 5-fold hex-grouped validation splits (covers 100% of training hexes)
    te_qi = q2i[test_quarter]
    seed_preds = []
    seed_attns = []
    splits = list(gkf.split(tr_obs, groups=tr_obs["h3_id"]))

    for s_i in range(n_seeds):
        s_tr, s_val = splits[s_i % len(splits)]
        sub_tr = tr_obs.iloc[s_tr]
        X_seed = prepare_spatiotemporal_features(
            panel, hex_ids, quarters, base_feats, sat_emb_cols, fit_rows=sub_tr, n_pca=6
        )
        tr_dict = build_target_dict(sub_tr)
        val_dict = build_target_dict(tr_obs.iloc[s_val])
        m = train_single_gat_model(
            X_seed, adj_mask, edge_feat, tr_dict, val_dict, device=device, window=window, seed=42 + s_i * 17
        )
        p_te, attn_te = predict_quarter(m, X_seed, adj_mask, edge_feat, te_qi, device=device, window=window)
        seed_preds.append(p_te)
        seed_attns.append(attn_te)

    ens_pred = np.mean(seed_preds, axis=0)  # (N, 3)
    ens_attn = np.mean(seed_attns, axis=0)  # (N, N)

    te_node_idx = te_obs["h3_id"].map(h2i).to_numpy(dtype=np.int64)
    raw_q10, raw_q50, raw_q90 = enforce_non_crossing(
        ens_pred[te_node_idx, 0], ens_pred[te_node_idx, 1], ens_pred[te_node_idx, 2]
    )
    c10, c50, c90 = apply_conformal_cqr(raw_q10, raw_q50, raw_q90, q_hat)

    out = te_obs[["h3_id", "corridor", "quarter", "obs_price_sqft", "observed_tier"]].copy()
    out["y_true"] = te_obs["log_price"].to_numpy(dtype=float)
    out["q10"], out["q50"], out["q90"] = c10, c50, c90
    out["cqr_qhat"] = round(q_hat, 4)
    out["fair_price_sqft"] = np.exp(c50)
    return out, ens_attn, q_hat


def run_st_gnn(args):
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    panel, avm_df = build_avm_dataset(cfg)
    groups = get_physical_feature_groups(panel)
    pure_base = groups["demo_rera"] + groups["infra"] + groups["sat_summary"]

    hex_ids = sorted(panel["h3_id"].unique().tolist())
    quarters = sorted(panel["quarter"].unique().tolist())
    print(f"=== URBAN ALPHA Phase 4: SPATIOTEMPORAL GATv2 AVM (device={device}) ===")
    print(f"Graph: N={len(hex_ids)} H3 hexes x T={len(quarters)} quarters | Features={len(pure_base)} + 6 Sat-PCA")

    adj_mask, edge_feat = build_dynamic_graph_tensors(cfg, hex_ids, quarters)
    avg_deg = float(adj_mask[-1].sum(axis=1).mean())
    print(f"Dynamic graph avg degree (incl. self-loop + transit edges at 2026Q4): {avg_deg:.2f}")

    folds = [
        ("wf_2024_makaan", ["2021Q2", "2022Q3"], "2024Q2"),
        ("wf_2026_squareyards", ["2021Q2", "2022Q3", "2024Q2"], "2026Q3"),
    ]

    oof_parts = []
    fold_metrics = []
    attn_2026 = None

    for fname, tr_qs, te_q in folds:
        out, attn_mat, q_hat = fit_predict_gat_fold(
            panel=panel,
            avm_df=avm_df,
            hex_ids=hex_ids,
            quarters=quarters,
            adj_mask=adj_mask,
            edge_feat=edge_feat,
            train_quarters=tr_qs,
            test_quarter=te_q,
            base_feats=pure_base,
            sat_emb_cols=groups["sat_emb_raw"],
            device=device,
            n_seeds=args.seeds,
            window=args.window,
        )
        out["model"] = "G1_st_gatv2_pure_phys"
        out["fold"] = fname
        oof_parts.append(out)
        if te_q == "2026Q3":
            attn_2026 = attn_mat

        fm = evaluate_avm_predictions(out)
        fm["model"] = "G1_st_gatv2_pure_phys"
        fm["fold"] = fname
        fm["cqr_qhat"] = round(q_hat, 4)
        fold_metrics.append(fm)

    gat_oof = pd.concat(oof_parts, ignore_index=True)
    gat_overall = evaluate_avm_predictions(gat_oof)
    gat_overall["model"] = "G1_st_gatv2_pure_phys"

    # Head-to-head comparison + Equal-weight Ensemble with Phase 2 CatBoost Pure Physical
    tab_oof_path = ROOT / "artifacts" / "predictions" / "avm_tabular_oof.parquet"
    comp_rows = [gat_overall]
    f26_rows = [m for m in fold_metrics if m["fold"] == "wf_2026_squareyards"]
    by_fold_rows = [dict(m) for m in fold_metrics]
    ens_oof = None

    if tab_oof_path.exists():
        tab_oof = pd.read_parquet(tab_oof_path)
        for ref_model in ("A1_ridge_pure_phys_pca", "A2_lgbm_pure_phys_pca", "A4_catboost_pure_phys_pca"):
            sub = tab_oof[tab_oof["model"] == ref_model]
            if not sub.empty:
                m_all = evaluate_avm_predictions(sub)
                m_all["model"] = ref_model
                comp_rows.append(m_all)
                sub26 = sub[sub["fold"] == "wf_2026_squareyards"]
                if not sub26.empty:
                    m26 = evaluate_avm_predictions(sub26)
                    m26["model"] = ref_model
                    m26["fold"] = "wf_2026_squareyards"
                    m26["cqr_qhat"] = float(sub26["cqr_qhat"].iloc[0])
                    f26_rows.append(m26)

        cb_sub = tab_oof[tab_oof["model"] == "A4_catboost_pure_phys_pca"][
            ["h3_id", "quarter", "fold", "q10", "q50", "q90"]
        ].rename(columns={"q10": "cb_q10", "q50": "cb_q50", "q90": "cb_q90"})
        ens_oof = gat_oof.merge(cb_sub, on=["h3_id", "quarter", "fold"], how="inner")
        if not ens_oof.empty:
            e10, e50, e90 = enforce_non_crossing(
                0.5 * ens_oof["q10"].to_numpy() + 0.5 * ens_oof["cb_q10"].to_numpy(),
                0.5 * ens_oof["q50"].to_numpy() + 0.5 * ens_oof["cb_q50"].to_numpy(),
                0.5 * ens_oof["q90"].to_numpy() + 0.5 * ens_oof["cb_q90"].to_numpy(),
            )
            ens_oof["q10"], ens_oof["q50"], ens_oof["q90"] = e10, e50, e90
            ens_oof["model"] = "E3_ensemble_gatv2_catboost"
            ens_m = evaluate_avm_predictions(ens_oof)
            ens_m["model"] = "E3_ensemble_gatv2_catboost"
            comp_rows.append(ens_m)

            e26 = evaluate_avm_predictions(ens_oof[ens_oof["fold"] == "wf_2026_squareyards"])
            e26["model"] = "E3_ensemble_gatv2_catboost"
            e26["fold"] = "wf_2026_squareyards"
            e26["cqr_qhat"] = np.nan
            f26_rows.append(e26)

            for fold_name in ("wf_2024_makaan", "wf_2026_squareyards"):
                sub_fold = ens_oof[ens_oof["fold"] == fold_name]
                if not sub_fold.empty:
                    em = evaluate_avm_predictions(sub_fold)
                    em["model"] = "E3_ensemble_gatv2_catboost"
                    em["fold"] = fold_name
                    em["cqr_qhat"] = np.nan
                    by_fold_rows.append(em)

    comp_df = pd.DataFrame(comp_rows)
    f26_df = pd.DataFrame(f26_rows)
    by_fold_df = pd.DataFrame(by_fold_rows)

    cols = ["model", "spearman_all", "within_corr_rho", "r2_log", "mdape_pct", "hit_15_pct", "log_mae", "pinball_mean", "coverage_80", "width_log"]
    print("\n=== HEAD-TO-HEAD POOLED OOS (2024Q2 Makaan + 2026Q3 Square Yards) ===")
    print(comp_df[cols].to_string(index=False))

    print("\n=== HEAD-TO-HEAD 2026Q3 SQUARE YARDS OOS FOLD ===")
    print(f26_df[["model", "spearman_all", "within_corr_rho", "r2_log", "mdape_pct", "hit_15_pct", "coverage_80"]].to_string(index=False))

    # Log to MLflow & save artifacts
    artifacts_dir = (ROOT / "artifacts").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{(artifacts_dir / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("urban_alpha_phase4_st_gatv2")
    with mlflow.start_run(run_name="G1_st_gatv2_pure_phys"):
        mlflow.log_params({"seeds": args.seeds, "window": args.window, "device": str(device)})
        mlflow.log_metrics({k: v for k, v in gat_overall.items() if isinstance(v, (int, float)) and np.isfinite(v)})

    bench_dir = ROOT / "artifacts" / "benchmarks"
    pred_dir = ROOT / "artifacts" / "predictions"
    bench_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    comp_df.to_csv(bench_dir / "phase4_gatv2_comparison.csv", index=False)
    by_fold_cols = [
        "n_obs", "log_mae", "log_rmse", "r2_log", "mdape_pct", "hit_15_pct",
        "spearman_all", "within_corr_rho", "pinball_mean", "coverage_80", "width_log",
        "model", "fold", "cqr_qhat",
    ]
    by_fold_df[[c for c in by_fold_cols if c in by_fold_df.columns]].to_csv(
        bench_dir / "phase4_gatv2_by_fold.csv", index=False
    )
    gat_oof.to_parquet(pred_dir / "avm_gatv2_oof.parquet", index=False)
    if ens_oof is not None and not ens_oof.empty:
        ens_oof.to_parquet(pred_dir / "avm_ensemble_oof.parquet", index=False)

    # Export top-3 neighbor attention weights per hex at 2026Q3 for spatial explainability
    if attn_2026 is not None:
        attn_rows = []
        for i, h_src in enumerate(hex_ids):
            row_w = attn_2026[i].copy()
            row_w[i] = -1.0  # exclude self to inspect strongest neighbor spillovers
            top_nb = np.argsort(row_w)[::-1][:3]
            for rank, j in enumerate(top_nb, start=1):
                if row_w[j] > 0.0:
                    attn_rows.append({
                        "h3_id": h_src,
                        "neighbor_rank": rank,
                        "neighbor_h3": hex_ids[j],
                        "attention_weight": round(float(row_w[j]), 4),
                    })
        pd.DataFrame(attn_rows).to_parquet(pred_dir / "gatv2_attention_2026q3.parquet", index=False)

    print(f"\nSaved Phase 4 comparison -> {bench_dir / 'phase4_gatv2_comparison.csv'}")
    print(f"Saved Phase 4 by-fold OOS metrics -> {bench_dir / 'phase4_gatv2_by_fold.csv'}")
    print(f"Saved GATv2 OOF & attention weights -> {pred_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Urban Alpha Phase 4 Spatiotemporal GATv2 AVM.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of ensemble seeds per fold")
    parser.add_argument("--window", type=int, default=4, help="Causal temporal GRU lookback window in quarters")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()
    run_st_gnn(args)