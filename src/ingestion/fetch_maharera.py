import json
import argparse
from pathlib import Path

import requests


MAP_URL = "https://www.maharera.maharashtra.gov.in/map-projects-search-result"
DUMP_PATH = Path("data/raw/market/maharera_map_dump.html")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
}


def download_map_dump(force: bool = False) -> str:
    DUMP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DUMP_PATH.exists() and not force:
        print(f"Using cached dump -> {DUMP_PATH} ({DUMP_PATH.stat().st_size / 1e6:.2f} MB)")
        return DUMP_PATH.read_text(encoding="utf-8", errors="ignore")

    print(f"Downloading MahaRERA GIS dataset from {MAP_URL} ...")
    resp = requests.get(MAP_URL, params={"project_state": 27}, headers=HEADERS, timeout=90)
    resp.raise_for_status()
    DUMP_PATH.write_text(resp.text, encoding="utf-8")
    print(f"Saved {len(resp.text) / 1e6:.2f} MB -> {DUMP_PATH}")
    return resp.text


def extract_json_array(html: str) -> list[dict] | None:
    """Locate the JSON array containing 'CertificateNo' and parse via raw_decode."""
    needle = '"CertificateNo"'
    idx = html.find(needle)
    if idx == -1:
        needle = "CertificateNo"
        idx = html.find(needle)
        if idx == -1:
            return None

    # Walk backward from CertificateNo to locate the opening '[' of the project array
    search_start = max(0, idx - 500)
    decoder = json.JSONDecoder()

    pos = html.rfind("[", search_start, idx)
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(html, pos)
            if isinstance(obj, list) and len(obj) > 100 and isinstance(obj[0], dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = html.rfind("[", search_start, pos)

    return None


def inspect_map_dump(force: bool = False) -> None:
    html = download_map_dump(force=force)
    data = extract_json_array(html)

    if data is None:
        idx = html.find("CertificateNo")
        print("Could not auto-parse JSON array. Raw snippet around 'CertificateNo':")
        print(html[max(0, idx - 250) : idx + 650])
        return

    print(f"\nParsed {len(data):,} Maharashtra MahaRERA projects.")
    print("Keys:", list(data[0].keys()))

    # Save clean JSON cache for fast re-runs
    json_out = Path("data/raw/market/maharera_all_mh.json")
    json_out.write_text(json.dumps(data), encoding="utf-8")
    print(f"Saved parsed JSON -> {json_out}")

    # Inspect MMR subset (Thane=P517, Raigad=P520, Palghar=P990 + newer PR/PM IDs by bounding box)
    mmr_prefix = [
        d for d in data
        if str(d.get("CertificateNo", "")).upper().startswith(("P517", "P520", "P990"))
    ]
    print(f"MMR legacy prefix (P517/P520/P990) count: {len(mmr_prefix):,}")

    sample = mmr_prefix[0] if mmr_prefix else data[0]
    print("\nSample MMR record:")
    print(json.dumps(sample, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch and inspect bulk MahaRERA GIS map dump.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached HTML exists")
    args = parser.parse_args()

    inspect_map_dump(force=args.force)