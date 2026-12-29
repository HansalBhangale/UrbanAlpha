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
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TARGETS = [
    ("SquareYards Thane", "https://www.squareyards.com/property-rates-in-thane"),
    ("SquareYards NaviMumbai", "https://www.squareyards.com/property-rates-in-navi-mumbai"),
    ("SquareYards Dombivli", "https://www.squareyards.com/property-rates/dombivli"),
    ("Housing Panvel", "https://housing.com/price-trends/property-rates-for-buy-in-panvel_navi_mumbai-P1pg5lq0lo2pacfpr"),
    ("TeraProperty RBI/NHB", "https://teraproperty.in/market/mumbai"),
]


def probe():
    s = requests.Session()
    s.headers.update(HEADERS)

    for label, url in TARGETS:
        print(f"\n=== {label} ===")
        try:
            r = s.get(url, timeout=20)
            soup = BeautifulSoup(r.text, "lxml")
            title = soup.title.get_text(strip=True)[:80] if soup.title else "No title"
            print(f"HTTP {r.status_code} | len={len(r.text):,} | title='{title}'")

            if r.status_code != 200:
                continue

            # Check for embedded chart / JSON state / HTML tables
            has_next = bool(soup.find("script", id="__NEXT_DATA__"))
            has_init_state = "__INITIAL_STATE__" in r.text
            has_highcharts = "Highcharts" in r.text or "series" in r.text
            tables = soup.find_all("table")
            quarters_found = sorted(set(re.findall(r"(?:Jan|Mar|Jun|Sep|Dec|Q[1-4])\s*20(?:19|20|21|22|23|24|25|26)", r.text)))
            rs_rates = re.findall(r"₹\s*[\d,]+\s*/\s*Sq\.?\s*Ft", r.text, re.I)

            print(
                f"  __NEXT_DATA__={has_next} | __INITIAL_STATE__={has_init_state} | "
                f"Highcharts/series={has_highcharts} | <table> count={len(tables)}"
            )
            print(f"  Quarter labels found ({len(quarters_found)}): {quarters_found[:10]}")
            print(f"  ₹/Sq.Ft mentions ({len(rs_rates)}): {rs_rates[:6]}")

            # Check locality-rate links on Square Yards / Housing
            if "squareyards" in url:
                loc_links = sorted(set(re.findall(r'href="(https://www\.squareyards\.com/property-rates/[^"]+)"', r.text)))
                print(f"  Sub-locality rate URLs ({len(loc_links)}): {loc_links[:6]}")
        except Exception as e:
            print(f"  FAILED: {e}")


if __name__ == "__main__":
    probe()