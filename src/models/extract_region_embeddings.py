"""Zero-leakage GPU inference of MMR-trained SiameseUrbanChangeCNN across Maharashtra expansion regions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config.regions import REPO_ROOT
from src.models.siamese_cnn import (
    BiTemporalSatelliteDataset,
    SiameseUrbanChangeCNN,
    build_yoy_pairs,
    load_config,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
EXPANSION_REGIONS = ("pmr", "nagpur", "nashik", "sambhajinagar")


def extract_for_region(
    region_id: str,
    model: SiameseUrbanChangeCNN,
    device: torch.device,
    use_amp: bool,
    batch_size: int,
    num_workers: int,
    min_valid_ratio: float,
) -> pd.DataFrame:
    idx_path = PROCESSED_DIR / f"{region_id}_s2_indices.parquet"
    if not idx_path.exists():
        raise FileNotFoundError(f"Missing {idx_path}. Run gee_region_export --region {region_id} --layers s2 first.")

    index_df = pd.read_parquet(idx_path).copy()
    if "valid_pixel_ratio" not in index_df.columns and "valid_pixel_frac" in index_df.columns:
        index_df = index_df.rename(columns={"valid_pixel_frac": "valid_pixel_ratio"})

    # Ensure patch_path resolves cleanly even if generated from another cwd
    index_df["patch_path"] = index_df["patch_path"].map(
        lambda p: str(Path(p) if Path(p).is_absolute() else (REPO_ROOT / p))
    )

    pairs_df = build_yoy_pairs(index_df)
    if pairs_df.empty:
        raise RuntimeError(f"[{region_id}] build_yoy_pairs returned 0 rows from {idx_path.name}")

    loader = DataLoader(
        BiTemporalSatelliteDataset(pairs_df, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )

    emb_rows: list[dict] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"[{region_id}] CNN embeddings"):
            x_prev = batch["x_prev"].to(device, non_blocking=True)
            x_curr = batch["x_curr"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x_prev, x_curr)
            embs = out["emb"].float().cpu().numpy()
            preds = out["global_pred"].float().cpu().numpy()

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
    emb_df = emb_df.merge(
        pairs_df[["h3_id", "quarter", "valid_pixel_ratio", "prev_valid_ratio", "ndbi_mean", "ndvi_mean"]],
        on=["h3_id", "quarter"],
        how="left",
    )
    emb_df["sat_pair_clean"] = (
        (emb_df["valid_pixel_ratio"] >= min_valid_ratio)
        & (emb_df["prev_valid_ratio"] >= min_valid_ratio)
    )
    emb_df["region_id"] = region_id

    out_path = PROCESSED_DIR / f"{region_id}_sat_embeddings.parquet"
    emb_df.to_parquet(out_path, index=False)
    clean_pct = 100.0 * float(emb_df["sat_pair_clean"].mean())
    print(
        f"[{region_id}] Saved {out_path.name} ({emb_df.shape}) | "
        f"clean_pairs={clean_pct:.1f}% | quarters={emb_df['quarter'].min()}..{emb_df['quarter'].max()}",
        flush=True,
    )
    return emb_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Stage-1 Siamese CNN embeddings for expansion regions.")
    parser.add_argument("--region", default="all", choices=[*EXPANSION_REGIONS, "all"])
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path (default: siamese_cnn_until_2023.pt)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--min-valid-ratio", type=float, default=0.70)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config()
    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else (REPO_ROOT / cfg["paths"]["cnn_checkpoint_dir"] / "siamese_cnn_until_2023.pt")
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Loading {ckpt_path.name} on {device} (AMP={use_amp})", flush=True)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    emb_dim = int(ckpt.get("emb_dim", args.emb_dim)) if isinstance(ckpt, dict) else args.emb_dim

    model = SiameseUrbanChangeCNN(in_channels=7, emb_dim=emb_dim).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    targets = EXPANSION_REGIONS if args.region == "all" else (args.region,)
    for rid in targets:
        extract_for_region(
            region_id=rid,
            model=model,
            device=device,
            use_amp=use_amp,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            min_valid_ratio=args.min_valid_ratio,
        )


if __name__ == "__main__":
    main()