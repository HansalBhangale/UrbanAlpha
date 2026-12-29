import re
import warnings
import requests
from bs4 import BeautifulSoup
from urllib3.exceptions import InsecureRequestWarning

warnings.simplefilter("ignore", InsecureRequestWarning)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def run():
    s = requests.Session()
    s.headers.update(HEADERS)

    # 1. Print full TeraProperty Table #1 (all MMR cities in NHB RESIDEX) and check its MMR subpages
    r = s.get("https://teraproperty.in/market/mumbai", timeout=20)
    soup = BeautifulSoup(r.text, "lxml")
    tables = soup.find_all("table")

    print("=== TERAPROPERTY TABLE #1 (ALL MMR CITIES) ===")
    for tr in tables[1].find_all("tr"):
        print(" ", [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])])

    print("\n=== TERAPROPERTY TABLE #2 (RBI HPI RANGE) ===")
    t2_rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])] for tr in tables[2].find_all("tr")]
    print("  Header:", t2_rows[0])
    print("  First 2:", t2_rows[1:3])
    print("  Last 2 :", t2_rows[-2:])

    print("\n=== TERAPROPERTY MMR SUBPAGES ===")
    for path in ["/mumbai/thane", "/mumbai/navi-mumbai", "/mumbai/mira-road-to-palghar", "/mumbai/kalyan-dombivli"]:
        u = "https://teraproperty.in" + path
        rr = s.get(u, timeout=15)
        sp = BeautifulSoup(rr.text, "lxml")
        tbls = sp.find_all("table")
        title = sp.title.get_text(strip=True)[:70] if sp.title else ""
        print(f"  HTTP {rr.status_code} | tables={len(tbls)} | {path:28s} | {title}")
        for idx, tb in enumerate(tbls[:2]):
            hdr = [c.get_text(" ", strip=True) for c in tb.find_all("tr")[0].find_all(["th", "td"])]
            print(f"    Table #{idx} ({len(tb.find_all('tr'))} rows): {hdr}")

    # 2. Check Square Yards slugs for Mira-Bhayandar, Vasai-Virar, and multi-year trend endpoints
    print("\n=== SQUAREYARDS SLUG & HISTORY CHECK ===")
    slugs = [
        "/property-rates/mira-road-east-thane",
        "/property-rates/bhayandar-east-thane",
        "/property-rates/vasai-west-palghar",
        "/property-rates/virar-west-palghar",
        "/property-rates-in-vasai-virar",
        "/property-rates/vasai-virar",
        "/property-rates-in-palghar",
        "/property-rates/nallasopara-west-palghar",
        "/property-rates/vasai-mumbai",
        "/property-rates/virar-mumbai",
        "/property-rates/mira-road-mumbai",
    ]
    for sl in slugs:
        rr = s.get("https://www.squareyards.com" + sl, timeout=15)
        sp = BeautifulSoup(rr.text, "lxml")
        t = sp.title.get_text(strip=True)[:65] if sp.title else ""
        print(f"  HTTP {rr.status_code} | {sl:42s} | {t}")

    # Check if Square Yards Thane page mentions 3Y/5Y trends or AJAX APIs for historical quarters
    r_sy = s.get("https://www.squareyards.com/property-rates-in-thane", timeout=20)
    api_hits = sorted(set(re.findall(r"https?://[^'\"\s]*(?:api|trend|price|rate)[^'\"\s]*", r_sy.text, re.I)))
    yr_hits = sorted(set(re.findall(r"(?:2019|2020|2021|2022|2023|2024)", r_sy.text)))
    print("\nSquareYards Thane years mentioned:", yr_hits)
    print("SquareYards API-like URLs (first 8):", [u for u in api_hits if "squareyards" in u.lower()][:8])


if __name__ == "__main__":
    run()