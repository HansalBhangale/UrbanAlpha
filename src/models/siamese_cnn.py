import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_quarter(q_str: str) -> tuple[int, int]:
    return int(q_str[:4]), int(q_str[-1])


def build_yoy_pairs(index_df: pd.DataFrame) -> pd.DataFrame:
    """Pair each (h3_id, year Qq) with (h3_id, year-1 Qq) to remove seasonal phenology."""
    df = index_df.copy()
    df["year"] = df["quarter"].str[:4].astype(int)
    df["q_num"] = df["quarter"].str[-1].astype(int)
    df["prev_quarter"] = (df["year"] - 1).astype(str) + "Q" + df["q_num"].astype(str)

    prev = df[["h3_id", "quarter", "patch_path", "valid_pixel_ratio", "ndvi_mean", "ndbi_mean"]].rename(
        columns={
            "quarter": "prev_quarter",
            "patch_path": "prev_patch_path",
            "valid_pixel_ratio": "prev_valid_ratio",
            "ndvi_mean": "prev_ndvi_mean",
            "ndbi_mean": "prev_ndbi_mean",
        }
    )

    pairs = df.merge(prev, on=["h3_id", "prev_quarter"], how="inner")
    pairs = pairs.sort_values(["year", "q_num", "h3_id"]).reset_index(drop=True)
    return pairs


def compute_spatial_targets(
    raw_prev: np.ndarray,
    raw_curr: np.ndarray,
    grid_size: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute masked 4x4 spatial targets and global targets directly from 6-band patches:
      channel 0: delta_ndbi (built-up expansion)
      channel 1: delta_ndvi (vegetation loss/gain)
      channel 2: ndbi_curr  (current built-up density)
    Band order: 0:B2, 1:B3, 2:B4(Red), 3:B8(NIR), 4:B11(SWIR1), 5:B12(SWIR2)
    """
    eps = 1e-6
    valid_prev = np.all(raw_prev >= 0.0, axis=0)
    valid_curr = np.all(raw_curr >= 0.0, axis=0)
    valid_both = valid_prev & valid_curr

    def indices(arr):
        red, nir, swir1 = arr[2], arr[3], arr[4]
        ndvi = np.clip((nir - red) / (nir + red + eps), -1.0, 1.0)
        ndbi = np.clip((swir1 - nir) / (swir1 + nir + eps), -1.0, 1.0)
        return ndvi, ndbi

    ndvi_p, ndbi_p = indices(raw_prev)
    ndvi_c, ndbi_c = indices(raw_curr)

    delta_ndbi = ndbi_c - ndbi_p
    delta_ndvi = ndvi_c - ndvi_p

    h, w = valid_both.shape
    bh, bw = h // grid_size, w // grid_size

    mask_blocks = valid_both.reshape(grid_size, bh, grid_size, bw)
    counts = mask_blocks.sum(axis=(1, 3)).astype(np.float32)  # (4, 4)
    block_valid = (counts >= 20).astype(np.float32)           # Require >=20 clear pixels per 32x32 cell
    safe_counts = np.maximum(counts, 1.0)

    def pool_masked(field):
        blocks = (field * valid_both).reshape(grid_size, bh, grid_size, bw)
        return (blocks.sum(axis=(1, 3)) / safe_counts).astype(np.float32)

    spatial_targets = np.stack(
        [pool_masked(delta_ndbi), pool_masked(delta_ndvi), pool_masked(ndbi_c)],
        axis=0,
    )  # (3, 4, 4)

    total_valid = float(valid_both.sum())
    if total_valid >= 100:
        global_targets = np.array(
            [
                float((delta_ndbi * valid_both).sum() / total_valid),
                float((delta_ndvi * valid_both).sum() / total_valid),
                float((ndbi_c * valid_both).sum() / total_valid),
            ],
            dtype=np.float32,
        )
    else:
        global_targets = np.zeros(3, dtype=np.float32)

    return spatial_targets, block_valid, global_targets


def preprocess_patch(raw: np.ndarray) -> np.ndarray:
    """Scale reflectance [0, 0.5] -> [0, 1], zero out cloud gaps, append 7th valid-mask channel."""
    valid = np.all(raw >= 0.0, axis=0, keepdims=True).astype(np.float32)
    scaled = np.clip(raw, 0.0, 0.5) / 0.5
    scaled = np.where(valid > 0.5, scaled, 0.0).astype(np.float32)
    return np.concatenate([scaled, valid], axis=0)  # (7, H, W)


class BiTemporalSatelliteDataset(Dataset):
    def __init__(self, pairs_df: pd.DataFrame, augment: bool = False):
        self.df = pairs_df.reset_index(drop=True)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        raw_prev = np.load(row["prev_patch_path"]).astype(np.float32)
        raw_curr = np.load(row["patch_path"]).astype(np.float32)

        # Apply identical geometric transforms to both timestamps BEFORE computing spatial targets
        if self.augment:
            k = np.random.randint(0, 4)
            if k > 0:
                raw_prev = np.rot90(raw_prev, k=k, axes=(1, 2)).copy()
                raw_curr = np.rot90(raw_curr, k=k, axes=(1, 2)).copy()
            if np.random.rand() < 0.5:
                raw_prev = np.flip(raw_prev, axis=1).copy()
                raw_curr = np.flip(raw_curr, axis=1).copy()
            if np.random.rand() < 0.5:
                raw_prev = np.flip(raw_prev, axis=2).copy()
                raw_curr = np.flip(raw_curr, axis=2).copy()

        spatial_tgt, block_mask, global_tgt = compute_spatial_targets(raw_prev, raw_curr, grid_size=4)
        x_prev = preprocess_patch(raw_prev)
        x_curr = preprocess_patch(raw_curr)

        return {
            "x_prev": torch.from_numpy(x_prev),
            "x_curr": torch.from_numpy(x_curr),
            "spatial_tgt": torch.from_numpy(spatial_tgt),
            "block_mask": torch.from_numpy(block_mask),
            "global_tgt": torch.from_numpy(global_tgt),
            "h3_id": row["h3_id"],
            "quarter": row["quarter"],
        }


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class SharedSpatialBackbone(nn.Module):
    """Maps (B, 7, 128, 128) -> (B, 256, 4, 4) preserving 4x4 spatial quadrants."""
    def __init__(self, in_channels: int = 7):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 64x64
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResBlock(32, 64, stride=2), ResBlock(64, 64))       # 32x32
        self.stage2 = nn.Sequential(ResBlock(64, 128, stride=2), ResBlock(128, 128))    # 16x16
        self.stage3 = nn.Sequential(ResBlock(128, 192, stride=2), ResBlock(192, 192))   # 8x8
        self.stage4 = nn.Sequential(ResBlock(192, 256, stride=2), ResBlock(256, 256))   # 4x4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.stage4(x)


class SiameseUrbanChangeCNN(nn.Module):
    def __init__(self, in_channels: int = 7, emb_dim: int = 32):
        super().__init__()
        self.backbone = SharedSpatialBackbone(in_channels=in_channels)

        # Fuse [f_curr, f_prev, f_curr - f_prev, |f_curr - f_prev|] -> 1024 channels
        self.change_fusion = nn.Sequential(
            nn.Conv2d(256 * 4, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.10),
        )

        # Dense 4x4 auxiliary head (forces spatial localization of construction)
        self.spatial_head = nn.Conv2d(128, 3, kernel_size=1)

        # Compact 32-dim embedding for CatBoost (E2) & Spatiotemporal GNN (E3/E4)
        self.emb_proj = nn.Sequential(
            nn.Linear(128 * 2, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(96, emb_dim),
            nn.LayerNorm(emb_dim),
        )

        # Global auxiliary head directly on top of the 32-dim embedding
        self.global_head = nn.Linear(emb_dim, 3)

    def forward(self, x_prev: torch.Tensor, x_curr: torch.Tensor) -> dict[str, torch.Tensor]:
        f_prev = self.backbone(x_prev)
        f_curr = self.backbone(x_curr)
        diff = f_curr - f_prev
        fused = self.change_fusion(torch.cat([f_curr, f_prev, diff, diff.abs()], dim=1))

        spatial_pred = self.spatial_head(fused)  # (B, 3, 4, 4)

        avg_pool = fused.mean(dim=(2, 3))
        max_pool = fused.amax(dim=(2, 3))
        emb = self.emb_proj(torch.cat([avg_pool, max_pool], dim=1))  # (B, emb_dim)
        global_pred = self.global_head(emb)                          # (B, 3)

        return {
            "emb": emb,
            "spatial_pred": spatial_pred,
            "global_pred": global_pred,
        }


def compute_loss(out: dict, batch: dict, device: torch.device) -> tuple[torch.Tensor, float]:
    spatial_tgt = batch["spatial_tgt"].to(device)
    block_mask = batch["block_mask"].to(device).unsqueeze(1)  # (B, 1, 4, 4)
    global_tgt = batch["global_tgt"].to(device)

    raw_spatial = F.smooth_l1_loss(out["spatial_pred"], spatial_tgt, beta=0.05, reduction="none")
    denom = (block_mask.sum() * 3.0).clamp_min(1.0)
    loss_spatial = (raw_spatial * block_mask).sum() / denom

    loss_global = F.smooth_l1_loss(out["global_pred"], global_tgt, beta=0.05)
    total_loss = loss_spatial + 1.5 * loss_global

    # Track interpretable MAE on global delta_ndbi (index 0)
    with torch.no_grad():
        mae_dndbi = float((out["global_pred"][:, 0] - global_tgt[:, 0]).abs().mean().item())
    return total_loss, mae_dndbi


def train_and_extract(args):
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Running SiameseUrbanChangeCNN on {device} (AMP={use_amp})")

    index_df = pd.read_parquet(cfg["paths"]["satellite_index_parquet"])
    pairs_df = build_yoy_pairs(index_df)
    print(f"Total YoY pairs available (2020-2026): {len(pairs_df)}")

    # Filter clean cloud-free pairs for Stage-1 training
    clean_mask = (pairs_df["valid_pixel_ratio"] >= args.min_valid_ratio) & (
        pairs_df["prev_valid_ratio"] >= args.min_valid_ratio
    )
    train_df = pairs_df[clean_mask & (pairs_df["year"] <= args.train_end_year)].copy()
    val_df = pairs_df[clean_mask & (pairs_df["year"] == args.train_end_year + 1)].copy()

    # Fallback if train_end_year is set to the final available year
    if len(val_df) == 0:
        val_hexes = set(train_df["h3_id"].unique()[::5])  # 20% spatial holdout
        val_df = train_df[train_df["h3_id"].isin(val_hexes)].copy()
        train_df = train_df[~train_df["h3_id"].isin(val_hexes)].copy()

    print(f"Train pairs (<= {args.train_end_year}): {len(train_df)} | Val pairs: {len(val_df)}")

    train_loader = DataLoader(
        BiTemporalSatelliteDataset(train_df, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=True,
    )
    val_loader = DataLoader(
        BiTemporalSatelliteDataset(val_df, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    model = SiameseUrbanChangeCNN(in_channels=7, emb_dim=args.emb_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(cfg["paths"]["cnn_checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"siamese_cnn_until_{args.train_end_year}.pt"

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_mae = 0.0, 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs} [train]", leave=False):
            x_prev = batch["x_prev"].to(device, non_blocking=True)
            x_curr = batch["x_curr"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x_prev, x_curr)
                loss, mae = compute_loss(out, batch, device)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item()
            tr_mae += mae

        scheduler.step()
        tr_loss /= max(1, len(train_loader))
        tr_mae /= max(1, len(train_loader))

        # Validation
        model.eval()
        va_loss, va_mae = 0.0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                x_prev = batch["x_prev"].to(device, non_blocking=True)
                x_curr = batch["x_curr"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(x_prev, x_curr)
                    loss, mae = compute_loss(out, batch, device)
                va_loss += loss.item()
                va_mae += mae

        va_loss /= max(1, len(val_loader))
        va_mae /= max(1, len(val_loader))
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} (dNDBI_MAE={tr_mae:.4f}) | "
            f"val_loss={va_loss:.4f} (dNDBI_MAE={va_mae:.4f})"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "emb_dim": args.emb_dim,
                    "train_end_year": args.train_end_year,
                    "best_val_loss": best_val_loss,
                },
                ckpt_path,
            )

    print(f"Saved best checkpoint (val_loss={best_val_loss:.4f}) -> {ckpt_path}")

    # Extract embeddings across ALL YoY pairs using best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_loader = DataLoader(
        BiTemporalSatelliteDataset(pairs_df, augment=False),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    emb_rows = []
    with torch.no_grad():
        for batch in tqdm(all_loader, desc="Extracting embeddings"):
            x_prev = batch["x_prev"].to(device, non_blocking=True)
            x_curr = batch["x_curr"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x_prev, x_curr)
            embs = out["emb"].cpu().numpy()
            preds = out["global_pred"].cpu().numpy()

            for i in range(len(batch["h3_id"])):
                rec = {
                    "h3_id": batch["h3_id"][i],
                    "quarter": batch["quarter"][i],
                    "cnn_pred_delta_ndbi": round(float(preds[i, 0]), 5),
                    "cnn_pred_delta_ndvi": round(float(preds[i, 1]), 5),
                    "cnn_pred_ndbi": round(float(preds[i, 2]), 5),
                }
                for d in range(embs.shape[1]):
                    rec[f"sat_emb_{d:02d}"] = float(embs[i, d])
                emb_rows.append(rec)

    emb_df = pd.DataFrame(emb_rows)
    # Attach quality metadata so downstream models know if either quarter was monsoon-clouded
    emb_df = emb_df.merge(
        pairs_df[["h3_id", "quarter", "valid_pixel_ratio", "prev_valid_ratio", "ndbi_mean", "ndvi_mean"]],
        on=["h3_id", "quarter"],
        how="left",
    )
    emb_df["sat_pair_clean"] = (
        (emb_df["valid_pixel_ratio"] >= args.min_valid_ratio)
        & (emb_df["prev_valid_ratio"] >= args.min_valid_ratio)
    )

    out_path = Path(cfg["paths"]["sat_embeddings_parquet"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emb_df.to_parquet(out_path, index=False)
    print(f"Saved {len(emb_df)} satellite embeddings ({args.emb_dim}-dim) -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Stage-1 Siamese Urban-Change CNN & extract embeddings.")
    parser.add_argument("--train-end-year", type=int, default=2023, help="Strict temporal cutoff for leak-free training")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-valid-ratio", type=float, default=0.70)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    train_and_extract(args)