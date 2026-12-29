import re
import warnings
from pathlib import Path

import requests
import pandas as pd
from bs4 import BeautifulSoup
from urllib3.exceptions import InsecureRequestWarning


warnings.simplefilter("ignore", InsecureRequestWarning)


def inspect_hex_localities() -> None:
    loc_path = Path("data/processed/hex_locality_lookup.parquet")
    df = pd.read_parquet(loc_path)

    print("=== TOP LOCALITIES PER CORRIDOR (from your real MahaRERA GIS join) ===")
    for corr, grp in df.groupby("corridor"):
        top = grp.groupby("locality_clean")["proj_count"].sum().sort_values(ascending=False).head(8)
        summary = ", ".join(f"{k} ({v})" for k, v in top.items())
        print(f"  {corr:16s} ({grp['h3_id'].nunique():2d} hexes): {summary}")


def probe_nhb_residex() -> None:
    s = requests.Session()
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    })

    urls = [
        "https://residex.nhbonline.org.in/",
        "https://residex.nhbonline.org.in/Dashboard/HousingPriceIndex",
        "https://residex.nhbonline.org.in/Dashboard/CityWisePrices",
    ]
    print("\n=== PROBING NHB RESIDEX ENDPOINTS ===")
    for url in urls:
        try:
            r = s.get(url, timeout=20, verify=False)
            soup = BeautifulSoup(r.text, "lxml")
            title = soup.title.get_text(strip=True) if soup.title else "No title"
            links = [a["href"] for a in soup.select("a[href]") if any(k in a["href"].lower() for k in ("xlsx", "xls", "csv", "pdf", "price", "index", "city", "download"))]
            api_hits = sorted(set(re.findall(r"['\"](/(?:Dashboard|Home|Api|Data|Residex)[^'\"\s]+)['\"]", r.text, re.I)))
            print(f"\nURL: {url}\n  HTTP {r.status_code} | len={len(r.text):,} | title='{title}'")
            print(f"  Download/data links ({len(links)}): {links[:8]}")
            print(f"  Embedded API/route paths ({len(api_hits)}): {api_hits[:12]}")
        except Exception as e:
            print(f"\nURL: {url} -> FAILED: {e}")


if __name__ == "__main__":
    inspect_hex_localities()
    probe_nhb_residex()