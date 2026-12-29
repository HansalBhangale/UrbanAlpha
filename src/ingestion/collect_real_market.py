import re
import time
import warnings
import argparse
from pathlib import Path

import requests
import pandas as pd
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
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

CORRIDOR_SEEDS = {
    "thane": [
        "https://www.squareyards.com/property-rates-in-thane",
    ],
    "navi_mumbai": [
        "https://www.squareyards.com/property-rates-in-navi-mumbai",
        "https://www.squareyards.com/property-rates/kharghar-navi-mumbai",
        "https://www.squareyards.com/property-rates/ulwe-navi-mumbai",
    ],
    "panvel": [
        "https://www.squareyards.com/property-rates/panvel",
    ],
    "kalyan_dombivli": [
        "https://www.squareyards.com/property-rates/kalyan",
        "https://www.squareyards.com/property-rates/dombivli",
    ],
    "bhiwandi": [
        "https://www.squareyards.com/property-rates/bhiwandi",
    ],
    "mira_bhayandar": [
        "https://www.squareyards.com/property-rates/mira-bhayandar",
        "https://www.squareyards.com/property-rates/mira-road-east-thane",
        "https://www.squareyards.com/property-rates/bhayandar-east-thane",
    ],
    "vasai_virar": [
        "https://www.squareyards.com/property-rates/vasai-virar-palghar",
        "https://www.squareyards.com/property-rates/virar-palghar",
        "https://www.squareyards.com/property-rates/vasai-west-palghar",
        "https://www.squareyards.com/property-rates/nalasopara-west-palghar",
    ],
}

MONTH_TO_Q = {
    "jan": "Q1", "feb": "Q1", "mar": "Q1",
    "apr": "Q2", "may": "Q2", "jun": "Q2",
    "jul": "Q3", "aug": "Q3", "sep": "Q3", "sept": "Q3",
    "oct": "Q4", "nov": "Q4", "dec": "Q4",
}


def make_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(total=3, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers.update(HEADERS)
    return s


def parse_num(text: str) -> float | None:
    if not text:
        return None
    cleaned = re.sub(r"[^\d.\-]", "", str(text).replace("−", "-"))
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def label_to_quarter(label: str) -> str | None:
    m = re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\s*(\d{4})\b", str(label), re.I)
    if not m:
        return None
    q = MONTH_TO_Q.get(m.group(1).lower())
    return f"{m.group(2)}{q}" if q else None


def scrape_teraproperty_indices(sess: requests.Session) -> None:
    """Extract official quarterly RBI HPI & NHB RESIDEX tables from TeraProperty."""
    out_dir = Path("data/raw/market")
    out_dir.mkdir(parents=True, exist_ok=True)

    r = sess.get("https://teraproperty.in/market/mumbai", timeout=25)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")
    tables = soup.find_all("table")

    nhb_rows = []
    rbi_rows = []
    city_summary_rows = []

    for tbl in tables:
        trs = tbl.find_all("tr")
        if len(trs) < 2:
            continue
        headers = [c.get_text(" ", strip=True) for c in trs[0].find_all(["th", "td"])]
        h_join = " ".join(headers).lower()

        if "values used by banks" in h_join:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 2:
                    q = label_to_quarter(cells[0])
                    if q:
                        nhb_rows.append({
                            "quarter": q,
                            "city": "Mumbai",
                            "nhb_bank_index": parse_num(cells[1]),
                            "nhb_uc_index": parse_num(cells[2]) if len(cells) > 2 else None,
                        })

        elif "mumbai" in h_join and "thane" in h_join:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 3:
                    q = label_to_quarter(cells[0])
                    if q:
                        rbi_rows.append({
                            "quarter": q,
                            "rbi_mumbai": parse_num(cells[1]),
                            "rbi_thane": parse_num(cells[2]),
                            "rbi_all_india": parse_num(cells[3]) if len(cells) > 3 else None,
                        })

        elif "city" in h_join and "sept 2025" in h_join:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 4:
                    city_summary_rows.append({
                        "city": cells[0],
                        "nhb_sep2025": parse_num(cells[1]),
                        "yoy_note": cells[2],
                        "since_jun2020_pct": parse_num(cells[3]),
                        "uc_sep2024": parse_num(cells[5]) if len(cells) > 5 else None,
                    })

    rbi_df = pd.DataFrame(rbi_rows).sort_values("quarter").reset_index(drop=True)
    nhb_df = pd.DataFrame(nhb_rows).sort_values("quarter").reset_index(drop=True)
    city_df = pd.DataFrame(city_summary_rows)

    rbi_df.to_csv(out_dir / "rbi_hpi_quarterly.csv", index=False)
    nhb_df.to_csv(out_dir / "nhb_mumbai_quarterly.csv", index=False)
    city_df.to_csv(out_dir / "nhb_mmr_city_summary.csv", index=False)

    print(f"=== Official Indices Saved ===")
    print(f"  RBI HPI (Mumbai/Thane): {len(rbi_df)} quarters ({rbi_df['quarter'].min()} -> {rbi_df['quarter'].max()})")
    print(f"  NHB Mumbai Quarterly  : {len(nhb_df)} quarters ({nhb_df['quarter'].min()} -> {nhb_df['quarter'].max()})")
    print(f"  NHB MMR City Summary  : {len(city_df)} cities -> {city_df['city'].tolist()}")


def parse_squareyards_page(html: str, url: str, corridor: str) -> tuple[dict, list[dict], list[dict], list[str]]:
    """Parse hero metrics, quarterly table, comparison tables, and sub-locality links from a Square Yards page."""
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    page_text = " ".join(soup.get_text(" ", strip=True).split())

    # Locality name from slug
    slug = url.rstrip("/").split("/")[-1]
    slug = re.sub(r"^property-rates-in-", "", slug)

    # Extract hero KPIs
    ask_m = re.search(r"Asking\s*Sale\s*Price\s*₹\s*([\d,]+)\s*/\s*Sq\.?\s*Ft", page_text, re.I)
    if not ask_m:
        ask_m = re.search(r"₹\s*([\d,]+)\s*/\s*sq\.?\s*ft", title, re.I)
    rent_m = re.search(r"Average\s*Rental\s*₹\s*([\d,]+)\s*/\s*Sq\.?\s*Ft", page_text, re.I)
    yield_m = re.search(r"Rental\s*Yield\s*[+\-]?\s*([\d.]+)\s*%", page_text, re.I)
    govt_m = re.search(r"(?:Govt|Government)\s*Registration\s*(?:Rate|Price)\s*₹\s*([\d,]+)", page_text, re.I)
    chg_m = re.search(r"([+\-]\s*[\d.]+)\s*%", title)

    summary = {
        "corridor": corridor,
        "slug": slug,
        "url": url,
        "asking_rate_sqft": parse_num(ask_m.group(1)) if ask_m else None,
        "govt_reg_rate_sqft": parse_num(govt_m.group(1)) if govt_m else None,
        "rent_sqft": parse_num(rent_m.group(1)) if rent_m else None,
        "rental_yield_pct": parse_num(yield_m.group(1)) if yield_m else None,
        "headline_change_pct": parse_num(chg_m.group(1)) if chg_m else None,
    }

    quarterly_rows = []
    comp_rows = []

    for tbl in soup.find_all("table"):
        trs = tbl.find_all("tr")
        if len(trs) < 2:
            continue
        headers = [c.get_text(" ", strip=True) for c in trs[0].find_all(["th", "td"])]
        h0 = headers[0].lower() if headers else ""
        h_join = " ".join(headers).lower()

        # Table type A: Quarterly rate history (Quarter | City Rate / Locality Rate)
        if "quarter" in h0 and len(headers) >= 2:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 2:
                    q = label_to_quarter(cells[0])
                    val = parse_num(cells[1])
                    if q and val and val > 1000:
                        quarterly_rows.append({
                            "corridor": corridor,
                            "slug": slug,
                            "quarter": q,
                            "price_per_sqft": val,
                        })

        # Table type B: Locality / Micro Market Price or Rent comparison tables
        elif any(k in h0 for k in ("location", "micro market", "micromarket", "locality")) and "rate" in h_join:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 2:
                    val = parse_num(cells[1])
                    chg = parse_num(cells[2]) if len(cells) >= 3 else None
                    if not val:
                        continue
                    metric_type = "rent_sqft" if val < 500 else "sale_sqft"
                    comp_rows.append({
                        "corridor": corridor,
                        "source_slug": slug,
                        "locality_name": cells[0].strip(),
                        "metric_type": metric_type,
                        "rate_sqft": val,
                        "change_pct": chg,
                    })

    # Collect sub-locality URLs linked from this corridor seed
    sub_urls = sorted(set(re.findall(r'href="(https://www\.squareyards\.com/property-rates/[a-z0-9\-]+)"', html)))
    return summary, quarterly_rows, comp_rows, sub_urls


def scrape_squareyards_mmr(sess: requests.Session, max_subs_per_corridor: int = 18, delay: float = 0.7) -> None:
    out_dir = Path("data/raw/market/squareyards")
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    quarterlies = []
    comparisons = []
    visited = set()

    print("\n=== Scraping Square Yards Across All 7 MMR Corridors ===")
    for corridor, seed_urls in CORRIDOR_SEEDS.items():
        discovered_subs = []

        for url in seed_urls:
            if url in visited:
                continue
            visited.add(url)
            try:
                r = sess.get(url, timeout=20)
                if r.status_code != 200:
                    print(f"  [{corridor}] SKIP HTTP {r.status_code}: {url}")
                    continue
                summ, q_rows, c_rows, subs = parse_squareyards_page(r.text, url, corridor)
                summaries.append(summ)
                quarterlies.extend(q_rows)
                comparisons.extend(c_rows)
                discovered_subs.extend(subs)
                print(
                    f"  [{corridor:15s}] SEED {summ['slug']:28s} | "
                    f"₹{summ['asking_rate_sqft'] or 0:,.0f}/sqft | rent=₹{summ['rent_sqft'] or 0:.0f} | "
                    f"q_pts={len(q_rows)} | comps={len(c_rows)}"
                )
                time.sleep(delay)
            except Exception as e:
                print(f"  [{corridor}] ERR {url}: {e}")

        # Crawl discovered sub-localities for richer quarterly history & micro-market coverage
        # Keep only MMR-relevant slugs (exclude Pune/Mumbai-South unrelated footer links)
        mmr_hints = (
            "thane", "navi-mumbai", "panvel", "kalyan", "dombivli", "bhiwandi",
            "mira", "bhayandar", "vasai", "virar", "nalasopara", "palghar",
            "kharghar", "ulwe", "nerul", "vashi", "ghansoli", "airoli", "kamothe",
            "taloja", "kalamboli", "belapur", "kopar", "sanpada", "seawoods",
            "balkum", "kolshet", "ghodbunder", "majiwada", "kasarvadavali", "naupada",
            "badlapur", "ambernath", "palava", "shilphata", "naigaon", "bolinj",
        )
        filtered_subs = [
            u for u in dict.fromkeys(discovered_subs)
            if u not in visited and any(h in u.lower() for h in mmr_hints)
        ][:max_subs_per_corridor]

        for u in filtered_subs:
            visited.add(u)
            try:
                r = sess.get(u, timeout=20)
                if r.status_code != 200:
                    continue
                summ, q_rows, c_rows, _ = parse_squareyards_page(r.text, u, corridor)
                summaries.append(summ)
                quarterlies.extend(q_rows)
                comparisons.extend(c_rows)
                time.sleep(delay)
            except Exception:
                continue

        print(f"  [{corridor:15s}] Completed seed + {len(filtered_subs)} sub-localities.")

    summ_df = pd.DataFrame(summaries).drop_duplicates(subset=["url"])
    q_df = pd.DataFrame(quarterlies).drop_duplicates(subset=["slug", "quarter"])
    comp_df = pd.DataFrame(comparisons)

    summ_df.to_parquet(out_dir / "sy_locality_summaries.parquet", index=False)
    q_df.to_parquet(out_dir / "sy_quarterly_rates.parquet", index=False)
    comp_df.to_parquet(out_dir / "sy_comparison_tables.parquet", index=False)

    print(f"\n=== Square Yards Collection Complete ===")
    print(f"  Locality pages parsed : {len(summ_df)} (with asking price: {summ_df['asking_rate_sqft'].notna().sum()}, rent: {summ_df['rent_sqft'].notna().sum()})")
    print(f"  Quarterly rate points : {len(q_df)} across {q_df['slug'].nunique() if not q_df.empty else 0} slugs")
    print(f"  Comparison table rows : {len(comp_df)} ({comp_df['locality_name'].nunique() if not comp_df.empty else 0} unique locality names)")
    print("\nMedian Asking Rate & Rent by Corridor (Square Yards 2026):")
    print(
        summ_df.groupby("corridor")[["asking_rate_sqft", "rent_sqft", "rental_yield_pct"]]
        .median()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect official RBI/NHB indices and Square Yards MMR locality rates.")
    parser.add_argument("--max-subs", type=int, default=18, help="Max sub-locality pages to crawl per corridor")
    parser.add_argument("--delay", type=float, default=0.7, help="Seconds between Square Yards requests")
    args = parser.parse_args()

    session = make_session()
    scrape_teraproperty_indices(session)
    scrape_squareyards_mmr(session, max_subs_per_corridor=args.max_subs, delay=args.delay)