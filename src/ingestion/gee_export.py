import io
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml
import ee
import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential


QUARTER_DATES = {
    1: ("01-01", "04-01"),
    2: ("04-01", "07-01"),
    3: ("07-01", "10-01"),
    4: ("10-01", "01-01"),  # Handled with year + 1
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def init_gee(project_id: str) -> None:
    ee.Initialize(
        project=project_id,
        opt_url="https://earthengine-highvolume.googleapis.com",
    )


def get_quarter_range(year: int, quarter: int) -> tuple[str, str]:
    start_md, end_md = QUARTER_DATES[quarter]
    end_year = year + 1 if quarter == 4 else year
    return f"{year}-{start_md}", f"{end_year}-{end_md}"


def build_quarterly_composite(
    year: int,
    quarter: int,
    mmr_bounds: ee.Geometry,
    cfg: dict,
) -> ee.Image:
    start_date, end_date = get_quarter_range(year, quarter)
    bands = cfg["satellite"]["bands"]
    cs_thresh = (
        cfg["satellite"]["monsoon_cs_threshold"]
        if quarter == 3
        else cfg["satellite"]["cs_threshold"]
    )

    s2 = (
        ee.ImageCollection(cfg["satellite"]["collection"])
        .filterBounds(mmr_bounds)
        .filterDate(start_date, end_date)
    )
    cs_plus = (
        ee.ImageCollection(cfg["satellite"]["cloud_score_collection"])
        .filterBounds(mmr_bounds)
        .filterDate(start_date, end_date)
    )

    def apply_cloud_mask(img):
        mask = img.select("cs_cdf").gte(cs_thresh)
        return (
            img.select(bands)
            .updateMask(mask)
            .toFloat()
            .divide(10000.0)
        )

    linked = s2.linkCollection(cs_plus, ["cs_cdf"]).map(apply_cloud_mask)
    # Unmask residual monsoon gaps with -1.0 sentinel value (cleaned in NumPy)
    return linked.median().unmask(-1.0)


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=20))
def fetch_patch_array(
    composite: ee.Image,
    utm_x: float,
    utm_y: float,
    cfg: dict,
) -> np.ndarray:
    """Download a (C, H, W) float32 NumPy patch centered on (utm_x, utm_y)."""
    bands = cfg["satellite"]["bands"]
    size = cfg["satellite"]["patch_size_px"]
    scale = cfg["satellite"]["pixel_scale_m"]
    half_span = (size * scale) / 2.0

    request = {
        "expression": composite,
        "fileFormat": "NUMPY_NDARRAY",
        "bandIds": bands,
        "grid": {
            "dimensions": {"width": size, "height": size},
            "affineTransform": {
                "scaleX": scale,
                "shearX": 0,
                "translateX": utm_x - half_span,
                "shearY": 0,
                "scaleY": -scale,
                "translateY": utm_y + half_span,
            },
            "crsCode": cfg["spatial"]["crs_metric"],
        },
    }

    raw = ee.data.computePixels(request)
    structured = np.load(io.BytesIO(raw)) if isinstance(raw, (bytes, bytearray)) else raw

    # Stack structured bands into standard PyTorch shape: (C, H, W)
    patch = np.stack([structured[b].astype(np.float32) for b in bands], axis=0)
    return patch


def compute_patch_stats(patch: np.ndarray) -> dict:
    """Compute valid pixel ratio, NDBI, and NDVI for auxiliary CNN pretraining."""
    valid_mask = np.all(patch >= 0.0, axis=0)
    valid_ratio = float(valid_mask.mean())

    if valid_ratio < 0.05:
        return {"valid_pixel_ratio": valid_ratio, "ndvi_mean": np.nan, "ndbi_mean": np.nan}

    # Band order: 0:B2, 1:B3, 2:B4(Red), 3:B8(NIR), 4:B11(SWIR1), 5:B12(SWIR2)
    red = patch[2][valid_mask]
    nir = patch[3][valid_mask]
    swir1 = patch[4][valid_mask]

    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)
    ndbi = (swir1 - nir) / (swir1 + nir + eps)

    return {
        "valid_pixel_ratio": round(valid_ratio, 4),
        "ndvi_mean": round(float(np.clip(ndvi, -1, 1).mean()), 5),
        "ndbi_mean": round(float(np.clip(ndbi, -1, 1).mean()), 5),
    }


def process_single_cell(row, composite, quarter_label: str, out_dir: Path, cfg: dict) -> dict:
    h3_id = row.h3_id
    out_path = out_dir / f"{h3_id}.npy"

    if out_path.exists():
        patch = np.load(out_path)
    else:
        patch = fetch_patch_array(composite, row.utm_x, row.utm_y, cfg)
        # Replace -1.0 cloud sentinel with NaN before saving, or 0-clipped float32
        patch = np.where(patch < 0.0, -1.0, np.clip(patch, 0.0, 1.0)).astype(np.float32)
        np.save(out_path, patch)

    stats = compute_patch_stats(patch)
    return {
        "h3_id": h3_id,
        "quarter": quarter_label,
        "patch_path": str(out_path),
        **stats,
    }


def run_export(years: list[int], quarters: list[int], limit_cells: int | None = None):
    cfg = load_config()
    init_gee(cfg["project"]["gee_project_id"])

    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    if limit_cells:
        hex_gdf = hex_gdf.head(limit_cells)

    minx, miny, maxx, maxy = hex_gdf.total_bounds
    mmr_bounds = ee.Geometry.Rectangle([minx - 0.05, miny - 0.05, maxx + 0.05, maxy + 0.05])

    records = []
    raw_root = Path(cfg["paths"]["raw_satellite_dir"])

    for year in years:
        for q in quarters:
            quarter_label = f"{year}Q{q}"
            q_dir = raw_root / quarter_label
            q_dir.mkdir(parents=True, exist_ok=True)

            composite = build_quarterly_composite(year, q, mmr_bounds, cfg)
            rows = list(hex_gdf.itertuples(index=False))

            with ThreadPoolExecutor(max_workers=cfg["satellite"]["max_workers"]) as pool:
                futures = [
                    pool.submit(process_single_cell, row, composite, quarter_label, q_dir, cfg)
                    for row in rows
                ]
                for fut in tqdm(as_completed(futures), total=len(futures), desc=quarter_label):
                    try:
                        records.append(fut.result())
                    except Exception as e:
                        print(f"[WARN] Failed patch in {quarter_label}: {e}")

    index_df = pd.DataFrame(records).sort_values(["h3_id", "quarter"]).reset_index(drop=True)
    out_index = Path(cfg["paths"]["satellite_index_parquet"])
    out_index.parent.mkdir(parents=True, exist_ok=True)

    # Merge with existing index if running incrementally
    if out_index.exists():
        existing = pd.read_parquet(out_index)
        index_df = (
            pd.concat([existing, index_df], ignore_index=True)
            .drop_duplicates(subset=["h3_id", "quarter"], keep="last")
            .sort_values(["h3_id", "quarter"])
            .reset_index(drop=True)
        )

    index_df.to_parquet(out_index, index=False)
    print(f"Updated satellite index: {len(index_df)} patches -> {out_index}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export MMR Sentinel-2 patches via GEE computePixels.")
    parser.add_argument("--years", nargs="+", type=int, default=[2024], help="Years to export")
    parser.add_argument("--quarters", nargs="+", type=int, default=[1, 4], help="Quarters (1-4)")
    parser.add_argument("--smoke-test", action="store_true", help="Only export 5 hexes to verify pipeline")
    args = parser.parse_args()

    run_export(
        years=args.years,
        quarters=args.quarters,
        limit_cells=5 if args.smoke_test else None,
    )