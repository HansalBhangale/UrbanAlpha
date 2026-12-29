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


def dump_tables(soup: BeautifulSoup, label: str, max_tables: int = 12) -> None:
    tables = soup.find_all("table")
    print(f"\n--- {label}: {len(tables)} tables ---")
    for i, tbl in enumerate(tables[:max_tables]):
        rows = []
        for tr in tbl.find_all("tr")[:4]:
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        total_rows = len(tbl.find_all("tr"))
        print(f"  Table #{i} ({total_rows} rows):")
        for r in rows[:3]:
            print(f"    {r}")


def inspect_all():
    s = requests.Session()
    s.headers.update(HEADERS)

    # 1. Inspect Square Yards Thane tables & embedded script arrays (e.g. quarterly chart data / 3Y-5Y history)
    r_sy = s.get("https://www.squareyards.com/property-rates-in-thane", timeout=20)
    soup_sy = BeautifulSoup(r_sy.text, "lxml")
    dump_tables(soup_sy, "SquareYards Thane")

    # Look for chart/trend data embedded inside <script> tags
    print("\n--- SquareYards Thane: Script snippets with quarterly/chart numbers ---")
    for idx, sc in enumerate(soup_sy.find_all("script")):
        txt = sc.get_text()
        if any(k in txt for k in ("Dec 2025", "Sep 2026", "Mar 2026", "avgPrice", "priceTrend", "chartData")):
            snippet = " ".join(txt.split())
            print(f"  Script #{idx} (len={len(txt)}): {snippet[:450]}")

    # 2. Check city/corridor URL availability on Square Yards for all 7 MMR corridors
    print("\n--- SquareYards MMR Corridor URL Check ---")
    corridor_urls = [
        "https://www.squareyards.com/property-rates-in-thane",
        "https://www.squareyards.com/property-rates-in-navi-mumbai",
        "https://www.squareyards.com/property-rates/panvel",
        "https://www.squareyards.com/property-rates-in-panvel",
        "https://www.squareyards.com/property-rates/kalyan",
        "https://www.squareyards.com/property-rates/dombivli",
        "https://www.squareyards.com/property-rates/bhiwandi",
        "https://www.squareyards.com/property-rates/mira-road",
        "https://www.squareyards.com/property-rates/mira-bhayandar",
        "https://www.squareyards.com/property-rates/vasai",
        "https://www.squareyards.com/property-rates/virar",
        "https://www.squareyards.com/property-rates/ulwe-navi-mumbai",
        "https://www.squareyards.com/property-rates/kharghar-navi-mumbai",
    ]
    for u in corridor_urls:
        try:
            resp = s.get(u, timeout=15)
            sp = BeautifulSoup(resp.text, "lxml")
            t = sp.title.get_text(strip=True)[:65] if sp.title else ""
            sub_cnt = len(set(re.findall(r'href="(https://www\.squareyards\.com/property-rates/[^"]+)"', resp.text)))
            print(f"  HTTP {resp.status_code} | subs={sub_cnt:2d} | {u.split('squareyards.com')[1]:38s} | {t}")
        except Exception as e:
            print(f"  ERR  | {u} -> {e}")

    # 3. Inspect TeraProperty tables & Highcharts quarterly series (2020-2026)
    r_tp = s.get("https://teraproperty.in/market/mumbai", timeout=20)
    soup_tp = BeautifulSoup(r_tp.text, "lxml")
    dump_tables(soup_tp, "TeraProperty Mumbai/MMR")

    print("\n--- TeraProperty: Highcharts / series snippets ---")
    for idx, sc in enumerate(soup_tp.find_all("script")):
        txt = sc.get_text()
        if any(k in txt.lower() for k in ("highcharts", "series", "residex", "thane", "kalyan")):
            snippet = " ".join(txt.split())
            print(f"  Script #{idx} (len={len(txt)}): {snippet[:600]}")


if __name__ == "__main__":
    inspect_all()