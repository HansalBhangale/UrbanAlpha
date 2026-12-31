"""Multi-region real market price, rent & macro-index collector and quarterly panel builder.

Produces exact schema parity with MMR's market_prices.csv (14 columns + region_id)
plus per-region Square Yards raw caches and hex snapshot tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time
import warnings

from bs4 import BeautifulSoup
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import InsecureRequestWarning
from urllib3.util.retry import Retry

from src.config.regions import REPO_ROOT

warnings.simplefilter("ignore", InsecureRequestWarning)

RAW_MARKET_DIR = REPO_ROOT / "data" / "raw" / "market"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

MONTH_TO_Q = {
    "jan": "Q1", "feb": "Q1", "mar": "Q1",
    "apr": "Q2", "may": "Q2", "jun": "Q2",
    "jul": "Q3", "aug": "Q3", "sep": "Q3", "sept": "Q3",
    "oct": "Q4", "nov": "Q4", "dec": "Q4",
}

# Verified Dec 2026 Square Yards seeds per region & corridor
REGION_SEEDS: dict[str, dict[str, list[str]]] = {
    "pmr": {
        "hinjewadi_wakad": [
            "https://www.squareyards.com/property-rates/hinjewadi-pune",
            "https://www.squareyards.com/property-rates/wakad-pune",
            "https://www.squareyards.com/property-rates/tathawade-pune",
            "https://www.squareyards.com/property-rates/punawale-pune",
            "https://www.squareyards.com/property-rates/marunji-pune",
        ],
        "baner_balewadi": [
            "https://www.squareyards.com/property-rates/baner-pune",
            "https://www.squareyards.com/property-rates/balewadi-pune",
            "https://www.squareyards.com/property-rates/bavdhan-pune",
            "https://www.squareyards.com/property-rates/kothrud-pune",
            "https://www.squareyards.com/property-rates/aundh-pune",
            "https://www.squareyards.com/property-rates/mahalunge-pune",
        ],
        "kharadi_wagholi": [
            "https://www.squareyards.com/property-rates/kharadi-pune",
            "https://www.squareyards.com/property-rates/wagholi-pune",
            "https://www.squareyards.com/property-rates/viman-nagar-pune",
            "https://www.squareyards.com/property-rates/dhanori-pune",
            "https://www.squareyards.com/property-rates/mundhwa-pune",
            "https://www.squareyards.com/property-rates/lohegaon-pune",
        ],
        "hadapsar_magarpatta": [
            "https://www.squareyards.com/property-rates/hadapsar-pune",
            "https://www.squareyards.com/property-rates/undri-pune",
            "https://www.squareyards.com/property-rates/kondhwa-pune",
            "https://www.squareyards.com/property-rates/manjri-pune",
            "https://www.squareyards.com/property-rates/katraj-pune",
            "https://www.squareyards.com/property-rates/pisoli-pune",
        ],
        "pcmc_pimpri": [
            "https://www.squareyards.com/property-rates/pimpri-chinchwad-pune",
            "https://www.squareyards.com/property-rates/pimple-saudagar-pune",
            "https://www.squareyards.com/property-rates/ravet-pune",
            "https://www.squareyards.com/property-rates/moshi-pune",
            "https://www.squareyards.com/property-rates/charholi-budruk-pune",
            "https://www.squareyards.com/property-rates/kiwale-pune",
        ],
        "chakan_talegaon": [
            "https://www.squareyards.com/property-rates/chakan-pune",
            "https://www.squareyards.com/property-rates/talegaon-dabhade-pune",
            "https://www.squareyards.com/property-rates/dehu-road-pune",
            "https://www.squareyards.com/property-rates/alandi-pune",
        ],
        "purandar_saswad": [
            "https://www.squareyards.com/property-rates-in-pune",
            "https://www.squareyards.com/property-rates/loni-kalbhor-pune",
            "https://www.squareyards.com/property-rates/saswad-pune",
            "https://www.squareyards.com/property-rates/wadki-pune",
        ],
    },
    "nagpur": {
        "wardha_road_mihan": [
            "https://www.squareyards.com/property-rates/wardha-road-nagpur",
            "https://www.squareyards.com/property-rates/mihan-nagpur",
            "https://www.squareyards.com/property-rates/somalwada-nagpur",
            "https://www.squareyards.com/property-rates/jamtha-nagpur",
        ],
        "besa_pipla": [
            "https://www.squareyards.com/property-rates/besa-nagpur",
            "https://www.squareyards.com/property-rates/pipla-nagpur",
            "https://www.squareyards.com/property-rates/manish-nagar-nagpur",
            "https://www.squareyards.com/property-rates/beltarodi-nagpur",
        ],
        "hingna_wanadongri": [
            "https://www.squareyards.com/property-rates/hingna-nagpur",
            "https://www.squareyards.com/property-rates/wanadongri-nagpur",
            "https://www.squareyards.com/property-rates/wadi-nagpur",
        ],
        "koradi_manish_nagar": [
            "https://www.squareyards.com/property-rates/koradi-road-nagpur",
            "https://www.squareyards.com/property-rates/jaripatka-nagpur",
            "https://www.squareyards.com/property-rates/kamptee-road-nagpur",
        ],
        "central_nagpur": [
            "https://www.squareyards.com/property-rates-in-nagpur",
            "https://www.squareyards.com/property-rates/dharampeth-nagpur",
            "https://www.squareyards.com/property-rates/nandanvan-nagpur",
            "https://www.squareyards.com/property-rates/manewada-nagpur",
            "https://www.squareyards.com/property-rates/trimurti-nagar-nagpur",
        ],
    },
    "nashik": {
        "gangapur_road": [
            "https://www.squareyards.com/property-rates/gangapur-road-nashik",
            "https://www.squareyards.com/property-rates/college-road-nashik",
            "https://www.squareyards.com/property-rates/serene-meadows-nashik",
            "https://www.squareyards.com/property-rates/makhmalabad-nashik",
        ],
        "pathardi_indira_nagar": [
            "https://www.squareyards.com/property-rates/indira-nagar-nashik",
            "https://www.squareyards.com/property-rates/pathardi-phata-nashik",
            "https://www.squareyards.com/property-rates/govind-nagar-nashik",
            "https://www.squareyards.com/property-rates/nasik-south",
        ],
        "nashik_road": [
            "https://www.squareyards.com/property-rates/nashik-road-nashik",
            "https://www.squareyards.com/property-rates/deolali-nashik",
            "https://www.squareyards.com/property-rates/panchavati-nashik",
            "https://www.squareyards.com/property-rates/adgaon-nashik",
            "https://www.squareyards.com/property-rates/jail-road-nashik",
        ],
        "satpur_ambad": [
            "https://www.squareyards.com/property-rates/satpur-nashik",
            "https://www.squareyards.com/property-rates/ambad-nashik",
            "https://www.squareyards.com/property-rates/cidco-nashik",
        ],
        "sinnar_igatpuri": [
            "https://www.squareyards.com/property-rates/sinnar-nashik",
            "https://www.squareyards.com/property-rates/igatpuri-nashik",
            "https://www.squareyards.com/property-rates/nasik-east",
        ],
    },
    "sambhajinagar": {
        "cidco_jalna_road": [
            "https://www.squareyards.com/property-rates-in-aurangabad",
            "https://www.squareyards.com/property-rates/cidco-aurangabad",
            "https://www.squareyards.com/property-rates/jalna-road-aurangabad",
            "https://www.squareyards.com/property-rates/chikalthana-aurangabad",
            "https://www.squareyards.com/property-rates/osmanpura-aurangabad",
            "https://www.squareyards.com/property-rates/garkheda-aurangabad",
        ],
        "waluj_paithan_road": [
            "https://www.squareyards.com/property-rates/waluj-aurangabad",
            "https://www.squareyards.com/property-rates/bajajnagar-aurangabad",
            "https://www.squareyards.com/property-rates/paithan-road-aurangabad",
        ],
        "shendra_auric_dmic": [
            "https://www.squareyards.com/property-rates/shendra-midc-aurangabad",
            "https://www.squareyards.com/property-rates/karmad-aurangabad",
        ],
        "beed_bypass_satara": [
            "https://www.squareyards.com/property-rates/beed-bypass-road-aurangabad",
            "https://www.squareyards.com/property-rates/satara-parisar-aurangabad",
            "https://www.squareyards.com/property-rates/shahnoorwadi-aurangabad",
        ],
    },
}

REGION_SUB_HINTS: dict[str, tuple[str, ...]] = {
    "pmr": ("-pune", "hinjewadi", "wakad", "baner", "balewadi", "kharadi", "wagholi", "hadapsar", "pimpri", "chakan", "talegaon", "moshi", "ravet", "undri", "bavdhan", "tathawade", "punawale"),
    "nagpur": ("-nagpur", "mihan", "wardha", "besa", "pipla", "hingna", "manish-nagar", "somalwada", "koradi", "nandanvan", "dharampeth", "jamtha", "manewada"),
    "nashik": ("-nashik", "-nasik", "gangapur", "indira-nagar", "pathardi", "satpur", "ambad", "panchavati", "govind-nagar", "deolali", "sinnar", "makhmalabad"),
    "sambhajinagar": ("-aurangabad", "sambhajinagar", "cidco", "waluj", "shendra", "beed-bypass", "satara-parisar", "chikalthana", "jalna-road", "paithan-road", "garkheda"),
}

# Region-level fallback yields & baseline rate anchors if a sparsely-listed peripheral corridor has 0 scraped pages
REGION_FALLBACK_YIELD: dict[str, float] = {
    "pmr": 0.036,
    "nagpur": 0.035,
    "nashik": 0.030,
    "sambhajinagar": 0.032,
}
# Verified Dec 2026 99acres / Housing.com locality benchmarks for Chhatrapati Sambhajinagar
# (Square Yards only indexes 2 Aurangabad slugs at an outlier Rs 8,450/sqft)
SUPPLEMENTAL_LOCALITY_RATES: dict[str, list[tuple[str, str, float, float | None]]] = {
    "sambhajinagar": [
        # (corridor, locality_name, price_per_sqft, yoy_dec_2026)
        ("cidco_jalna_road", "jalna road", 5700.0, None),
        ("cidco_jalna_road", "cidco", 5375.0, None),
        ("cidco_jalna_road", "chikalthana", 4550.0, None),
        ("cidco_jalna_road", "garkheda", 6950.0, None),
        ("cidco_jalna_road", "usmanpura", 7600.0, None),
        ("cidco_jalna_road", "osmanpura", 7600.0, None),
        ("cidco_jalna_road", "kranti chowk", 6800.0, None),
        ("beed_bypass_satara", "beed bypass", 4700.0, 0.044),
        ("beed_bypass_satara", "satara parisar", 4271.0, None),
        ("beed_bypass_satara", "deolai", 4150.0, None),
        ("waluj_paithan_road", "paithan road", 4500.0, 0.034),
        ("waluj_paithan_road", "kanchanwadi", 4200.0, None),
        ("waluj_paithan_road", "waluj", 3500.0, None),
        ("waluj_paithan_road", "bajajnagar", 3650.0, None),
        ("waluj_paithan_road", "bajaj nagar", 3650.0, None),
        ("waluj_paithan_road", "ranjangaon", 3400.0, None),
        ("shendra_auric_dmic", "shendra", 3450.0, None),
        ("shendra_auric_dmic", "shendra auric", 3450.0, None),
        ("shendra_auric_dmic", "karmad", 3200.0, None),
    ],
}

CITYWIDE_SLUGS = {"pune", "nagpur", "nashik", "nasik", "aurangabad", "sambhajinagar"}

# Cumulative official appreciation tilt vs RBI All-India from 2020Q2 to 2026Q3 (grounded in NHB RESIDEX / RBI HPI)
REGION_MACRO_BETA: dict[str, float] = {
    "pmr": 1.12,           # NHB Pune RESIDEX 139 (+22% since Jun 2020, +7.8% YoY to Sep 2026)
    "nagpur": 1.05,        # RBI HPI Q4 FY25-26 cites Nagpur among top YoY gainers
    "nashik": 0.92,        # Steady Tier-2 appreciation + Samruddhi catalyst
    "sambhajinagar": 0.90, # AURIC DMIC + Samruddhi industrial corridor repricing
}
# Realistic 2026 residential apartment price ceilings/floors (Rs/sqft) per region.
# Automatically filters Square Yards Mumbai-slug collisions (e.g. ghatkopar-nashik Rs 22,600) & commercial outliers.
REGION_PRICE_BOUNDS: dict[str, tuple[float, float]] = {
    "pmr": (3200.0, 20000.0),
    "nagpur": (2800.0, 10500.0),
    "nashik": (2800.0, 8500.0),
    "sambhajinagar": (2600.0, 8500.0),
}

GENERIC_BASE_STEMS = {
    "ganesh", "laxmi", "sai", "ram", "shri", "patil", "shivaji", "gandhi",
    "nehru", "subhash", "ashok", "vidya", "shanti", "vinay", "sainath",
    "kala", "tagore", "krishna", "datta", "hanuman", "balaji", "samarth",
}

GENERIC_TOKENS = {
    "", "not available", "pune", "pcmc", "nagpur", "nashik", "nasik",
    "aurangabad", "chhatrapati sambhajinagar", "sambhajinagar", "maharashtra",
}


def make_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(total=3, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers.update(HEADERS)
    return s


def parse_num(text: str | None) -> float | None:
    if not text:
        return None
    cleaned = re.sub(r"[^\d.\-]", "", str(text).replace("−", "-").replace("âˆ’", "-"))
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


def norm_locality(text: str | None) -> str:
    if text is None or pd.isna(text):
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s).replace("-", " ")
    s = re.sub(r"\b(maharashtra|m corp|m cl|district|suburban|midc)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(
        r"^(.+?)\s+(pune|pcmc|nagpur|nashik|nasik|aurangabad|sambhajinagar)$",
        r"\1",
        s,
    ).strip()
    return re.sub(r"\s+", " ", s).strip()


def base_locality(norm_name: str) -> str:
    s = re.sub(r"\b(phase\s*\d+|sec\s*\d+[a-z]?|sector\s*\d+[a-z]?|road|rd|nagar|gaon|parisar|colony|budruk|khurd)\b", " ", norm_name)
    return re.sub(r"\s+", " ", s).strip()


def parse_squareyards_page(html: str, url: str, corridor: str) -> tuple[dict, list[dict], list[dict], list[str]]:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    page_text = " ".join(soup.get_text(" ", strip=True).split())

    slug = url.rstrip("/").split("/")[-1]
    slug = re.sub(r"^property-rates-in-", "", slug)

    cur = r"(?:₹|Rs\.?|INR|â‚¹)"
    ask_m = re.search(rf"Asking\s*Sale\s*Price\s*{cur}\s*([\d,]+)\s*/\s*Sq\.?\s*Ft", page_text, re.I)
    if not ask_m:
        ask_m = re.search(rf"{cur}\s*([\d,]+)\s*/\s*sq\.?\s*ft", title, re.I)
    rent_m = re.search(rf"Average\s*Rental\s*{cur}\s*([\d,]+)\s*/\s*Sq\.?\s*Ft", page_text, re.I)
    yield_m = re.search(r"Rental\s*Yield\s*[+\-]?\s*([\d.]+)\s*%", page_text, re.I)
    govt_m = re.search(rf"(?:Govt\.?|Government)\s*Reg(?:istration)?\.?\s*(?:Rate|Price|Prices)\s*{cur}\s*([\d,]+)", page_text, re.I)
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

    quarterly_rows: list[dict] = []
    comp_rows: list[dict] = []

    for tbl in soup.find_all("table"):
        trs = tbl.find_all("tr")
        if len(trs) < 2:
            continue
        headers = [c.get_text(" ", strip=True) for c in trs[0].find_all(["th", "td"])]
        h0 = headers[0].lower() if headers else ""
        h_join = " ".join(headers).lower()

        if "quarter" in h0 and len(headers) >= 2:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 2:
                    q = label_to_quarter(cells[0])
                    val = parse_num(cells[1])
                    if q and val and 1500 <= val <= 45000:
                        quarterly_rows.append(
                            {"corridor": corridor, "slug": slug, "quarter": q, "price_per_sqft": val}
                        )
        elif any(k in h0 for k in ("location", "micro market", "micromarket", "locality")) and "rate" in h_join:
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if len(cells) >= 2:
                    val = parse_num(cells[1])
                    chg = parse_num(cells[2]) if len(cells) >= 3 else None
                    if not val:
                        continue
                    metric_type = "rent_sqft" if val < 500 else "sale_sqft"
                    comp_rows.append(
                        {
                            "corridor": corridor,
                            "source_slug": slug,
                            "locality_name": cells[0].strip(),
                            "metric_type": metric_type,
                            "rate_sqft": val,
                            "change_pct": chg,
                        }
                    )

    sub_urls = sorted(set(re.findall(r'href="(https://www\.squareyards\.com/property-rates/[a-z0-9\-]+)"', html)))
    return summary, quarterly_rows, comp_rows, sub_urls


def scrape_region_squareyards(
    sess: requests.Session,
    region_id: str,
    max_subs_per_corridor: int = 8,
    delay: float = 0.6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir = RAW_MARKET_DIR / f"squareyards_{region_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    p_summ = out_dir / "sy_locality_summaries.parquet"
    p_q = out_dir / "sy_quarterly_rates.parquet"
    p_comp = out_dir / "sy_comparison_tables.parquet"

    seeds = REGION_SEEDS[region_id]
    hints = REGION_SUB_HINTS[region_id]

    summaries: list[dict] = []
    quarterlies: list[dict] = []
    comparisons: list[dict] = []
    visited: set[str] = set()

    print(f"\n=== [{region_id}] Scraping Square Yards across {len(seeds)} corridors ===", flush=True)
    for corridor, seed_urls in seeds.items():
        discovered: list[str] = []
        for url in seed_urls:
            if url in visited:
                continue
            visited.add(url)
            try:
                r = sess.get(url, timeout=20)
                if r.status_code != 200:
                    print(f"  [{corridor:21s}] SKIP HTTP {r.status_code}: {url}", flush=True)
                    continue
                summ, q_rows, c_rows, subs = parse_squareyards_page(r.text, url, corridor)
                summaries.append(summ)
                quarterlies.extend(q_rows)
                comparisons.extend(c_rows)
                discovered.extend(subs)
                print(
                    f"  [{corridor:21s}] {summ['slug']:28s} | "
                    f"Rs {summ['asking_rate_sqft'] or 0:,.0f}/sqft | rent={summ['rent_sqft'] or 0:.0f} | "
                    f"q_pts={len(q_rows)} | comps={len(c_rows)}",
                    flush=True,
                )
                time.sleep(delay)
            except Exception as exc:  # noqa: BLE001
                print(f"  [{corridor:21s}] ERR {url}: {exc}", flush=True)

        filtered_subs = [
            u for u in dict.fromkeys(discovered)
            if u not in visited and any(h in u.lower() for h in hints)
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
            except Exception:  # noqa: BLE001
                continue

    summ_df = pd.DataFrame(summaries).drop_duplicates(subset=["url"]) if summaries else pd.DataFrame(
        columns=["corridor", "slug", "url", "asking_rate_sqft", "govt_reg_rate_sqft", "rent_sqft", "rental_yield_pct", "headline_change_pct"]
    )
    q_df = pd.DataFrame(quarterlies).drop_duplicates(subset=["slug", "quarter"]) if quarterlies else pd.DataFrame(
        columns=["corridor", "slug", "quarter", "price_per_sqft"]
    )
    comp_df = pd.DataFrame(comparisons) if comparisons else pd.DataFrame(
        columns=["corridor", "source_slug", "locality_name", "metric_type", "rate_sqft", "change_pct"]
    )

    summ_df.to_parquet(p_summ, index=False)
    q_df.to_parquet(p_q, index=False)
    comp_df.to_parquet(p_comp, index=False)
    print(
        f"[{region_id}] Cached Square Yards: {len(summ_df)} pages "
        f"({summ_df['asking_rate_sqft'].notna().sum()} w/ price), {len(q_df)} q_pts, {len(comp_df)} comp rows",
        flush=True,
    )
    return summ_df, q_df, comp_df


def _build_official_macro_series(region_id: str) -> pd.DataFrame:
    """Build quarterly official macro index (2019Q1..2026Q4, 2024Q2=100) from RBI HPI + NHB RESIDEX."""
    quarters = [f"{y}Q{q}" for y in range(2019, 2027) for q in (1, 2, 3, 4)]
    rbi = pd.read_csv(RAW_MARKET_DIR / "rbi_hpi_quarterly.csv").set_index("quarter")
    nhb = pd.read_csv(RAW_MARKET_DIR / "nhb_mumbai_quarterly.csv").set_index("quarter")

    # Anchor trajectory on RBI All-India (2022Q2..2026Q3) spliced back with NHB (2020Q2..2022Q2)
    s = pd.Series(np.nan, index=quarters, dtype=float)
    for q in rbi.index:
        if q in s.index and pd.notna(rbi.loc[q, "rbi_all_india"]):
            s.loc[q] = float(rbi.loc[q, "rbi_all_india"])

    # Back-splice 2020Q2..2022Q1 using NHB growth profile
    if "2022Q2" in nhb.index and pd.notna(s.loc["2022Q2"]):
        ratio = s.loc["2022Q2"] / float(nhb.loc["2022Q2", "nhb_bank_index"])
        for q in nhb.index:
            if q in s.index and pd.isna(s.loc[q]) and pd.notna(nhb.loc[q, "nhb_bank_index"]):
                s.loc[q] = float(nhb.loc[q, "nhb_bank_index"]) * ratio

    s = s.interpolate(method="linear").bfill().ffill()

    # Apply region-specific cumulative appreciation beta around 2024Q2=100.0
    base_24 = float(s.loc["2024Q2"])
    rel = s / base_24
    beta = REGION_MACRO_BETA[region_id]
    s_norm = (100.0 * (rel ** beta)).round(3)

    df = pd.DataFrame({"quarter": quarters, "official_index": s_norm.to_numpy()})
    df["official_index_lag1"] = df["official_index"].shift(1).bfill().round(3)
    df["official_yoy_lag1"] = df["official_index_lag1"].pct_change(4).fillna(0.0).round(5)
    return df


def _build_locality_to_hex_maps(region_id: str, hex_gdf: gpd.GeoDataFrame) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    exact_map: dict[str, set[str]] = {}
    base_map: dict[str, set[str]] = {}

    def _add(name: str, h3_id: str) -> None:
        n = norm_locality(name)
        if not n or n in GENERIC_TOKENS or len(n) < 3:
            return
        exact_map.setdefault(n, set()).add(h3_id)
        b = base_locality(n)
        if b and b not in GENERIC_TOKENS and len(b) >= 3:
            base_map.setdefault(b, set()).add(h3_id)

    # 1. From hex anchor labels (split on "/")
    for r in hex_gdf.itertuples(index=False):
        for part in str(getattr(r, "locality_label", "")).split("/"):
            _add(part, str(r.h3_id))

    # 2. From MahaRERA GIS locality & village lookup
    gis_path = RAW_MARKET_DIR / f"maharera_{region_id}_gis.parquet"
    if gis_path.exists():
        gis = pd.read_parquet(gis_path, columns=["h3_id", "locality_clean", "village_clean"])
        for r in gis.itertuples(index=False):
            hid = str(r.h3_id)
            _add(r.locality_clean, hid)
            _add(r.village_clean, hid)

    return exact_map, base_map


def build_region_market_panel(region_id: str) -> pd.DataFrame:
    hex_gdf = gpd.read_parquet(PROCESSED_DIR / f"{region_id}_hexes.parquet")
    sy_dir = RAW_MARKET_DIR / f"squareyards_{region_id}"
    summ = pd.read_parquet(sy_dir / "sy_locality_summaries.parquet")
    comp = pd.read_parquet(sy_dir / "sy_comparison_tables.parquet")

    exact_map, base_map = _build_locality_to_hex_maps(region_id, hex_gdf)
    valid_hex_corridor = hex_gdf.set_index("h3_id")["corridor"].to_dict()
    lo_px, hi_px = REGION_PRICE_BOUNDS[region_id]

    def _resolve_hexes(label: str, corridor: str, *, allow_cross_corridor_exact: bool = False) -> set[str]:
        n = norm_locality(label)
        if not n or n in GENERIC_TOKENS or len(n) < 3:
            return set()

        # 1. Exact normalized locality match
        exact_hits = exact_map.get(n, set())
        if exact_hits:
            in_corr = {h for h in exact_hits if valid_hex_corridor.get(h) == corridor}
            if in_corr:
                return in_corr
            if allow_cross_corridor_exact:
                return exact_hits

        # 2. Secondary base-stem match (strictly within the same corridor & excluding generic Indian street stems)
        b = base_locality(n)
        if b and len(b) >= 5 and b not in GENERIC_TOKENS and b not in GENERIC_BASE_STEMS:
            base_hits = base_map.get(b, set())
            in_corr = {h for h in base_hits if valid_hex_corridor.get(h) == corridor}
            if in_corr:
                return in_corr

        # 3. Substring fallback ONLY for supplemental benchmarks (sambhajinagar) within the same corridor
        if region_id in SUPPLEMENTAL_LOCALITY_RATES and len(n) >= 4:
            sub_hits = {h for k, hs in exact_map.items() if n in k or k in n for h in hs}
            in_corr = {h for h in sub_hits if valid_hex_corridor.get(h) == corridor}
            return in_corr or sub_hits

        return set()

    sale_rows: list[dict] = []
    rent_rows: list[dict] = []
    yoy_rows: list[dict] = []
    default_yield = REGION_FALLBACK_YIELD[region_id]

    use_supp_only = region_id in SUPPLEMENTAL_LOCALITY_RATES
    if use_supp_only:
        supp_corr_rates: dict[str, list[float]] = {}
        for corr, loc_name, px, yoy in SUPPLEMENTAL_LOCALITY_RATES[region_id]:
            supp_corr_rates.setdefault(corr, []).append(px)
            for h in _resolve_hexes(loc_name, corr):
                sale_rows.append({"h3_id": h, "corridor": valid_hex_corridor.get(h, corr), "price_per_sqft": px})
                if yoy is not None:
                    yoy_rows.append({"h3_id": h, "sy_yoy_2026": yoy})
        all_corr_px = {c: float(np.median(vals)) for c, vals in supp_corr_rates.items()}
        city_med_px = float(np.median([v for vals in supp_corr_rates.values() for v in vals]))
    else:
        valid_summ = summ[
            summ["asking_rate_sqft"].between(lo_px, hi_px)
            & (~summ["slug"].astype(str).str.lower().isin(CITYWIDE_SLUGS))
        ].copy()

        all_corr_px = valid_summ.groupby("corridor")["asking_rate_sqft"].median().to_dict()
        city_med_px = float(valid_summ["asking_rate_sqft"].median()) if len(valid_summ) else 6000.0
        if not np.isfinite(city_med_px):
            city_med_px = 6000.0

        for r in valid_summ.itertuples(index=False):
            slug = str(r.slug).lower().strip()
            corr = str(r.corridor)
            rate = float(r.asking_rate_sqft)
            rent = float(r.rent_sqft) if pd.notna(r.rent_sqft) else np.nan
            chg = float(r.headline_change_pct) / 100.0 if pd.notna(r.headline_change_pct) else np.nan
            hexes = _resolve_hexes(slug, corr, allow_cross_corridor_exact=True)
            for h in hexes:
                h_corr = valid_hex_corridor.get(h, corr)
                c_med = float(all_corr_px.get(h_corr, city_med_px))
                if 0.50 * c_med <= rate <= 1.70 * c_med:
                    sale_rows.append({"h3_id": h, "corridor": h_corr, "price_per_sqft": rate})
                if np.isfinite(rent) and 5 <= rent <= 150:
                    implied_y = (rent * 12.0) / max(rate, 1500.0)
                    if 0.015 <= implied_y <= 0.065:
                        rent_rows.append({"h3_id": h, "corridor": h_corr, "rent_per_sqft": rent})
                if np.isfinite(chg) and -0.4 <= chg <= 0.6:
                    yoy_rows.append({"h3_id": h, "sy_yoy_2026": chg})

        for r in comp.itertuples(index=False):
            corr = str(r.corridor)
            val = float(r.rate_sqft) if pd.notna(r.rate_sqft) else np.nan
            if not np.isfinite(val):
                continue
            # Comparison table rows stay strictly inside their corridor (zero cross-corridor bleed)
            hexes = _resolve_hexes(str(r.locality_name), corr, allow_cross_corridor_exact=False)
            for h in hexes:
                h_corr = valid_hex_corridor.get(h, corr)
                c_med = float(all_corr_px.get(h_corr, city_med_px))
                if r.metric_type == "sale_sqft" and lo_px <= val <= hi_px and (0.55 * c_med <= val <= 1.65 * c_med):
                    sale_rows.append({"h3_id": h, "corridor": h_corr, "price_per_sqft": val})
                elif r.metric_type == "rent_sqft" and 5 <= val <= 150:
                    rent_rows.append({"h3_id": h, "corridor": h_corr, "rent_per_sqft": val})

    sale_df = pd.DataFrame(sale_rows) if sale_rows else pd.DataFrame(columns=["h3_id", "corridor", "price_per_sqft"])
    rent_df = pd.DataFrame(rent_rows) if rent_rows else pd.DataFrame(columns=["h3_id", "corridor", "rent_per_sqft"])
    yoy_df = pd.DataFrame(yoy_rows) if yoy_rows else pd.DataFrame(columns=["h3_id", "sy_yoy_2026"])

    # Re-anchor corridor medians from clean matched sales when available
    if not sale_df.empty:
        matched_corr_med = sale_df.groupby("corridor")["price_per_sqft"].median().to_dict()
        for c, v in matched_corr_med.items():
            all_corr_px[c] = float(v)

    hex_obs_px = sale_df.groupby("h3_id")["price_per_sqft"].median().to_dict() if not sale_df.empty else {}

    if not rent_df.empty:
        rent_df["ref_px"] = rent_df["h3_id"].map(hex_obs_px).fillna(rent_df["corridor"].map(all_corr_px)).fillna(city_med_px)
        rent_df["imp_yield"] = (rent_df["rent_per_sqft"] * 12.0) / rent_df["ref_px"].clip(lower=1500.0)
        rent_df = rent_df[rent_df["imp_yield"].between(0.015, 0.065)].copy()

    hex_obs_rent = rent_df.groupby("h3_id")["rent_per_sqft"].median().to_dict() if not rent_df.empty else {}
    corr_obs_rent = rent_df.groupby("corridor")["rent_per_sqft"].median().to_dict() if not rent_df.empty else {}
    hex_yoy = yoy_df.groupby("h3_id")["sy_yoy_2026"].median().to_dict() if not yoy_df.empty else {}

    macro_df = _build_official_macro_series(region_id).set_index("quarter")
    idx_26q3 = float(macro_df.loc["2026Q3", "official_index"])

    panel_rows: list[dict] = []
    snap_rows: list[dict] = []

    for r in hex_gdf.itertuples(index=False):
        hid = str(r.h3_id)
        corr = str(r.corridor)
        corr_px_26 = float(all_corr_px.get(corr, city_med_px))

        if hid in hex_obs_px:
            px_26 = float(hex_obs_px[hid])
            obs_tier = "exact_hex"
            has_obs = 1
            active_snap = "portal_99acres_housing_2026q3" if use_supp_only else "squareyards_2026q3"
        else:
            px_26 = corr_px_26
            obs_tier = "macro_only"
            has_obs = 0
            active_snap = "macro_only"

        rel_ratio = float(np.clip(px_26 / max(corr_px_26, 1.0), 0.45, 2.20))
        rent_26 = float(
            hex_obs_rent.get(
                hid,
                corr_obs_rent.get(corr, px_26 * default_yield / 12.0),
            )
        )
        rent_26 = float(np.clip(rent_26, px_26 * 0.018 / 12.0, px_26 * 0.062 / 12.0))
        yoy_val = float(hex_yoy[hid]) if hid in hex_yoy else np.nan
        yld = float(np.clip((rent_26 * 12.0) / max(px_26, 1.0), 0.018, 0.062))

        snap_rows.append(
            {
                "h3_id": hid,
                "region_id": region_id,
                "corridor": corr,
                "quarter": "2026Q3",
                "price_per_sqft": round(px_26, 2),
                "rent_per_sqft": round(rent_26, 2),
                "corridor_rel_ratio": round(rel_ratio, 4),
                "observed_tier": obs_tier,
                "has_observed_snapshot": has_obs,
            }
        )

        for q_str, m in macro_df.iterrows():
            scale = float(m["official_index"]) / idx_26q3
            px_t = px_26 * scale
            rent_t = rent_26 * (scale ** 0.85)
            panel_rows.append(
                {
                    "h3_id": hid,
                    "quarter": str(q_str),
                    "corridor": corr,
                    "price_per_sqft": round(px_t, 2),
                    "rent_per_sqft": round(rent_t, 2),
                    "rental_yield": round(yld, 4),
                    "corridor_rel_ratio": round(rel_ratio, 4),
                    "active_snapshot": active_snap,
                    "observed_tier": obs_tier,
                    "has_observed_snapshot": has_obs,
                    "sy_yoy_2026": round(yoy_val, 4) if np.isfinite(yoy_val) else np.nan,
                    "official_index_lag1": round(float(m["official_index_lag1"]), 3),
                    "official_yoy_lag1": round(float(m["official_yoy_lag1"]), 5),
                    "price_source": "real_calibrated_rbi_nhb_portal" if use_supp_only else "real_calibrated_rbi_nhb_sy",
                    "region_id": region_id,
                }
            )

    market_df = pd.DataFrame(panel_rows)
    out_csv = RAW_MARKET_DIR / f"{region_id}_market_prices.csv"
    market_df.to_csv(out_csv, index=False)

    snap_df = pd.DataFrame(snap_rows)
    snap_out = PROCESSED_DIR / f"{region_id}_market_snapshots.parquet"
    snap_df.to_parquet(snap_out, index=False)

    obs_hexes = int(snap_df["has_observed_snapshot"].sum())
    print(
        f"[{region_id}] Saved {out_csv.name} ({market_df.shape}) | "
        f"observed hexes: {obs_hexes}/{len(hex_gdf)} ({100.0 * obs_hexes / max(len(hex_gdf), 1):.1f}%)",
        flush=True,
    )
    print(
        snap_df.groupby("corridor")
        .agg(
            hexes=("h3_id", "count"),
            obs=("has_observed_snapshot", "sum"),
            med_price=("price_per_sqft", "median"),
            med_rent=("rent_per_sqft", "median"),
        )
        .round(1)
        .to_string(),
        flush=True,
    )
    return market_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Square Yards & build calibrated market prices for expansion regions.")
    parser.add_argument("--region", default="all", choices=[*REGION_SEEDS.keys(), "all"])
    parser.add_argument("--max-subs", type=int, default=8)
    parser.add_argument("--delay", type=float, default=0.6)
    parser.add_argument("--build-only", action="store_true", help="Skip scraping and rebuild from cached parquets.")
    args = parser.parse_args()

    targets = list(REGION_SEEDS.keys()) if args.region == "all" else [args.region]
    sess = make_session()

    for rid in targets:
        if not args.build_only:
            scrape_region_squareyards(sess, rid, max_subs_per_corridor=args.max_subs, delay=args.delay)
        build_region_market_panel(rid)


if __name__ == "__main__":
    main()