from pathlib import Path
import yaml
import ee
import h3
import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm


QUARTER_DATES = {
    1: ("01-01", "04-01"),
    2: ("04-01", "07-01"),
    3: ("07-01", "10-01"),
    4: ("10-01", "01-01"),
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def init_gee(project_id: str) -> None:
    ee.Initialize(
        project=project_id,
        opt_url="https://earthengine-highvolume.googleapis.com",
    )


def gdf_to_ee_fc(hex_gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    features = []
    for row in hex_gdf.itertuples(index=False):
        coords = list(row.geometry.exterior.coords)
        geom = ee.Geometry.Polygon(coords)
        features.append(ee.Feature(geom, {"h3_id": row.h3_id}))
    return ee.FeatureCollection(features)


def fetch_static_demographics_and_risk(hex_gdf: gpd.GeoDataFrame, hex_fc: ee.FeatureCollection) -> pd.DataFrame:
    print("Fetching WorldPop 100m population totals...")
    worldpop = (
        ee.ImageCollection("WorldPop/GP/100m/pop")
        .filter(ee.Filter.eq("country", "IND"))
        .sort("year", False)
        .first()
        .select("population")
        .unmask(0)
    )
    pop_res = worldpop.reduceRegions(
        collection=hex_fc,
        reducer=ee.Reducer.sum(),
        scale=100,
        tileScale=4,
    ).getInfo()

    pop_map = {
        f["properties"]["h3_id"]: float(f["properties"].get("sum") or 0.0)
        for f in pop_res["features"]
    }

    print("Fetching SRTM elevation & JRC Global Surface Water flood-risk proxies...")
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation").unmask(0)
    low_lying = srtm.lte(8).toFloat().rename("low_lying_frac")
    jrc_water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("max_extent")
        .unmask(0)
        .toFloat()
        .rename("water_extent_frac")
    )

    terrain_img = ee.Image.cat([
        srtm.toFloat().rename("elev_mean_m"),
        low_lying,
        jrc_water,
    ])
    terrain_res = terrain_img.reduceRegions(
        collection=hex_fc,
        reducer=ee.Reducer.mean(),
        scale=30,
        tileScale=4,
    ).getInfo()

    rows = []
    for f in terrain_res["features"]:
        props = f["properties"]
        hid = props["h3_id"]
        area_km2 = float(h3.cell_area(hid, unit="km^2"))
        pop_total = pop_map.get(hid, 0.0)
        elev = float(props.get("elev_mean_m") or 0.0)
        low_frac = float(props.get("low_lying_frac") or 0.0)
        water_frac = float(props.get("water_extent_frac") or 0.0)

        # Composite flood exposure index in [0, 1]
        flood_risk = float(np.clip(0.55 * low_frac + 0.45 * water_frac, 0.0, 1.0))

        rows.append({
            "h3_id": hid,
            "area_km2": round(area_km2, 4),
            "pop_total": round(pop_total, 1),
            "pop_density_per_km2": round(pop_total / max(area_km2, 1e-6), 1),
            "elev_mean_m": round(elev, 2),
            "low_lying_frac": round(low_frac, 4),
            "water_extent_frac": round(water_frac, 4),
            "flood_risk_index": round(flood_risk, 4),
        })

    return pd.DataFrame(rows).sort_values("h3_id").reset_index(drop=True)


def fetch_quarterly_viirs(
    hex_gdf: gpd.GeoDataFrame,
    hex_fc: ee.FeatureCollection,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    viirs_col = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG").select("avg_rad")
    quarters = [(y, q) for y in range(start_year, end_year + 1) for q in range(1, 5)]
    hex_ids = sorted(hex_gdf["h3_id"].tolist())

    records = []
    for y, q in tqdm(quarters, desc="Fetching quarterly VIIRS NTL"):
        q_label = f"{y}Q{q}"
        start_md, end_md = QUARTER_DATES[q]
        end_y = y + 1 if q == 4 else y
        sub = viirs_col.filterDate(f"{y}-{start_md}", f"{end_y}-{end_md}")

        count = sub.size().getInfo()
        if count == 0:
            # Handle trailing quarters not yet published in VIIRS catalog (forward-filled below)
            for hid in hex_ids:
                records.append({"h3_id": hid, "quarter": q_label, "viirs_rad_mean": np.nan, "viirs_available": False})
            continue

        q_img = sub.mean().clamp(0, 300)
        res = q_img.reduceRegions(
            collection=hex_fc,
            reducer=ee.Reducer.mean(),
            scale=500,
            tileScale=4,
        ).getInfo()

        for f in res["features"]:
            val = f["properties"].get("mean")
            records.append({
                "h3_id": f["properties"]["h3_id"],
                "quarter": q_label,
                "viirs_rad_mean": round(float(val), 4) if val is not None else np.nan,
                "viirs_available": True,
            })

    df = pd.DataFrame(records).sort_values(["h3_id", "quarter"]).reset_index(drop=True)
    # Forward-fill any unpublished trailing quarter (e.g., 2026Q4) per hex
    df["viirs_rad_mean"] = df.groupby("h3_id")["viirs_rad_mean"].ffill().bfill()
    df["viirs_rad_yoy_growth"] = (
        df.groupby("h3_id")["viirs_rad_mean"]
        .transform(lambda s: (s - s.shift(4)) / (s.shift(4).abs() + 1.0))
        .round(5)
    )
    return df


def main():
    cfg = load_config()
    init_gee(cfg["project"]["gee_project_id"])

    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    hex_fc = gdf_to_ee_fc(hex_gdf)

    static_df = fetch_static_demographics_and_risk(hex_gdf, hex_fc)
    static_out = Path(cfg["paths"]["hex_static_risk_parquet"])
    static_out.parent.mkdir(parents=True, exist_ok=True)
    static_df.to_parquet(static_out, index=False)
    print(f"Saved static demographics & flood risk ({len(static_df)} hexes) -> {static_out}")

    viirs_df = fetch_quarterly_viirs(
        hex_gdf,
        hex_fc,
        cfg["temporal"]["start_year"],
        cfg["temporal"]["end_year"],
    )
    viirs_out = Path(cfg["paths"]["hex_viirs_quarterly_parquet"])
    viirs_df.to_parquet(viirs_out, index=False)
    print(f"Saved quarterly VIIRS NTL ({len(viirs_df)} rows) -> {viirs_out}")

    print("\nFlood risk & population summary by corridor:")
    merged = static_df.merge(hex_gdf[["h3_id", "corridor"]], on="h3_id")
    print(
        merged.groupby("corridor")[["pop_density_per_km2", "elev_mean_m", "flood_risk_index"]]
        .mean()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()