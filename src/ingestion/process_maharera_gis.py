import re
import json
import warnings
import argparse
from pathlib import Path

import yaml
import h3
import requests
import pandas as pd
import geopandas as gpd
from bs4 import BeautifulSoup
from urllib3.exceptions import InsecureRequestWarning


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def map_gis_to_mmr_hexes(cfg: dict) -> pd.DataFrame:
    res = cfg["spatial"]["h3_resolution"]
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    valid_hex_map = hex_gdf.set_index("h3_id")["corridor"].to_dict()

    json_path = Path("data/raw/market/maharera_all_mh.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(data)

    # Clean coordinates & pre-filter to rough MMR bounding box before H3 lookup
    df["lat"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"]).copy()
    df = df[(df["lat"].between(18.85, 19.60)) & (df["lon"].between(72.70, 73.30))].copy()

    df["h3_id"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(df["lat"], df["lon"])]
    df = df[df["h3_id"].isin(valid_hex_map)].copy()
    df["corridor"] = df["h3_id"].map(valid_hex_map)

    # Clean key text fields
    df["project_id"] = df["CertificateNo"].astype(str).str.strip().str.upper()
    df["id_prefix"] = df["project_id"].str[:4]
    df["locality_clean"] = df["locality"].fillna("").astype(str).str.strip()
    df["village_clean"] = df["project_Village"].fillna("").astype(str).str.strip()
    df["district_clean"] = df["project_District"].fillna("").astype(str).str.strip()
    df["pincode_clean"] = df["pincode"].fillna("").astype(str).str.strip()

    df = df.drop_duplicates(subset=["project_id"], keep="first").reset_index(drop=True)

    out_path = Path("data/raw/market/maharera_mmr_gis.parquet")
    df.to_parquet(out_path, index=False)

    print(f"=== Spatial Join: MahaRERA GIS -> 209 MMR H3 Hexes ===")
    print(f"Projects inside MMR grid: {len(df):,} | Active hexes covered: {df['h3_id'].nunique()} / {len(hex_gdf)}")
    print("\nProjects by corridor:")
    print(df.groupby("corridor").agg(projects=("project_id", "count"), active_hexes=("h3_id", "nunique")).to_string())
    print("\nID prefixes found inside grid:")
    print(df["id_prefix"].value_counts().head(8).to_string())

    # Save top locality names per hex (crucial lookup for real price-trend matching next)
    hex_localities = (
        df[df["locality_clean"].str.len() > 2]
        .groupby(["h3_id", "corridor", "locality_clean"], as_index=False)["project_id"]
        .count()
        .rename(columns={"project_id": "proj_count"})
        .sort_values(["h3_id", "proj_count"], ascending=[True, False])
    )
    loc_out = Path("data/processed/hex_locality_lookup.parquet")
    hex_localities.to_parquet(loc_out, index=False)
    print(f"\nSaved hex-to-locality lookup ({len(hex_localities):,} pairs) -> {loc_out}")
    return df


def probe_date_sources() -> None:
    """3-second probe checking pagination depth and detail-page fields (with verify=False for NIC SSL)."""
    warnings.simplefilter("ignore", InsecureRequestWarning)
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})

    print("\n=== Probe 1: Search pagination & exact date/extension fields (Thane, page=10) ===")
    r1 = s.get(
        "https://www.maharera.maharashtra.gov.in/projects-search-result",
        params={"project_state": 27, "project_district": 517, "page": 10},
        timeout=25,
    )
    ids = list(dict.fromkeys(re.findall(r"\b(?:P\d{11}|P[RM]\d{10,15})\b", r1.text)))
    soup1 = BeautifulSoup(r1.text, "lxml")
    pager_nums = sorted(set(map(int, re.findall(r"page=(\d+)", r1.text))))
    print(f"HTTP {r1.status_code} | IDs on page 10: {len(ids)} ({ids[:3]}) | pager links visible: {pager_nums[:10]}")

    # Check if Extension Certificate & Last Modified appear cleanly
    ext_hits = len(re.findall(r"Extension Certificate", r1.text, re.I))
    ext_na = len(re.findall(r"Extension Certificate\s*</[^>]+>\s*<[^>]+>\s*N/A", r1.text, re.I))
    print(f"Extension labels on page: {ext_hits} | N/A count: {ext_na}")

    print("\n=== Probe 2: Detail page (maharerait.maharashtra.gov.in/public/project/view/3, verify=False) ===")
    try:
        r2 = s.get("https://maharerait.maharashtra.gov.in/public/project/view/3", timeout=25, verify=False)
        txt = " ".join(BeautifulSoup(r2.text, "lxml").get_text(" ").split())
        print(f"HTTP {r2.status_code} | len={len(r2.text)} chars")
        for kw in ["Registration", "Proposed", "Revised", "Completion", "Apartment", "Booked", "Sanctioned", "Plot"]:
            idx = txt.lower().find(kw.lower())
            if idx != -1:
                print(f"  [{kw}]: {txt[max(0, idx - 15):idx + 100]}")
    except Exception as e:
        print(f"Detail page probe failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map bulk MahaRERA GIS JSON onto MMR H3 hexes and probe date endpoints.")
    parser.add_argument("--probe-dates", action="store_true", help="Also probe search pagination & detail page dates")
    args = parser.parse_args()

    cfg = load_config()
    map_gis_to_mmr_hexes(cfg)
    if args.probe_dates:
        probe_date_sources()