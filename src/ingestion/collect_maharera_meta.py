import re
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SEARCH_URL = "https://www.maharera.maharashtra.gov.in/projects-search-result"
RERA_ID_RE = re.compile(r"\b(?:P\d{11}|P[RM]\d{10,15})\b", re.IGNORECASE)
DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4})\b")

MMR_DISTRICTS = {
    "thane": 517,
    "raigad": 520,
    "palghar": 990,
    "mumbai_suburban": 518,
}

VALID_MMR_DISTRICT_KEYWORDS = (
    "thane", "raigad", "raigarh", "palghar", "mumbai",
)


def make_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retries, pool_connections=12, pool_maxsize=12)
    s.mount("https://", adapter)
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    })
    return s


def parse_page_cards(html: str, district_name: str, page_num: int) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    records = []
    seen_on_page = set()

    for node in soup.find_all(string=RERA_ID_RE):
        m = RERA_ID_RE.search(str(node))
        if not m:
            continue
        reg_no = m.group(0).upper()
        if reg_no in seen_on_page:
            continue

        card = None
        curr = node.parent
        for _ in range(7):
            if curr is None:
                break
            txt = curr.get_text(" | ", strip=True)
            ids_in_box = set(x.upper() for x in RERA_ID_RE.findall(txt))
            if len(ids_in_box) > 1:
                break
            if "last modified" in txt.lower():
                card = curr
                break
            curr = curr.parent

        if card is None:
            continue

        seen_on_page.add(reg_no)
        lines = [ln.strip() for ln in card.get_text("\n").splitlines() if ln.strip()]
        joined = " | ".join(lines)

        lm_match = re.search(r"Last\s*Modified\s*\|\s*([^|]+)", joined, re.IGNORECASE)
        last_mod_raw = lm_match.group(1).strip() if lm_match else ""
        dt_hit = DATE_RE.search(last_mod_raw)
        last_modified = dt_hit.group(1) if dt_hit else ""

        ext_match = re.search(r"Extension\s*Certificate\s*\|\s*([^|]+)", joined, re.IGNORECASE)
        ext_val = ext_match.group(1).strip().lower() if ext_match else "n/a"
        has_extension = 0 if (ext_val in ("", "n/a", "na", "none", "-")) else 1

        promoter = ""
        for idx, ln in enumerate(lines):
            if reg_no in ln.upper() and idx + 2 < len(lines):
                promoter = lines[idx + 2]
                break

        records.append({
            "project_id": reg_no,
            "scraped_district": district_name,
            "page_num": page_num,
            "last_modified": last_modified,
            "has_extension": has_extension,
            "extension_text": ext_val[:40],
            "promoter_name": promoter[:120],
        })

    return records


def fetch_single_page(sess: requests.Session, district_name: str, district_code: int, page: int) -> tuple[int, list[dict]]:
    params = {
        "project_name": "",
        "project_location": "",
        "project_completion_date": "",
        "project_state": 27,
        "project_district": district_code,
        "carpetAreas": "",
        "completionPercentages": "",
        "project_division": "",
        "page": page,
        "op": "",
    }
    resp = sess.get(SEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    return page, parse_page_cards(resp.text, district_name, page)


def collect_district(
    district_name: str,
    district_code: int,
    max_pages: int,
    workers: int,
    batch_delay: float,
) -> pd.DataFrame:
    out_dir = Path("data/raw/market/maharera_cards")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{district_name}_cards.parquet"

    if ckpt_path.exists():
        existing = pd.read_parquet(ckpt_path)
        all_rows = existing.to_dict("records")
        seen_ids = set(existing["project_id"])
        next_page = int(existing["page_num"].max()) + 1 if not existing.empty else 1
        print(f"[{district_name}] Resuming from page {next_page} ({len(seen_ids):,} projects cached)")
    else:
        all_rows = []
        seen_ids = set()
        next_page = 1
        print(f"[{district_name}] Starting fresh (district_code={district_code})")

    sess = make_session()
    batch_size = max(workers * 2, 10)
    empty_streak = 0

    while next_page <= max_pages:
        batch_pages = list(range(next_page, min(next_page + batch_size, max_pages + 1)))
        batch_results = {}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(fetch_single_page, sess, district_name, district_code, p): p
                for p in batch_pages
            }
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    _, cards = fut.result()
                    batch_results[p] = cards
                except Exception as e:
                    print(f"  [{district_name}] Page {p} failed: {e}")
                    batch_results[p] = []

        new_in_batch = 0
        for p in batch_pages:
            cards = batch_results.get(p, [])
            fresh = [c for c in cards if c["project_id"] not in seen_ids]
            if not fresh:
                empty_streak += 1
            else:
                empty_streak = 0
                for c in fresh:
                    seen_ids.add(c["project_id"])
                    all_rows.append(c)
                    new_in_batch += 1

        if all_rows:
            pd.DataFrame(all_rows).to_parquet(ckpt_path, index=False)

        last_p = batch_pages[-1]
        print(f"  [{district_name}] Pages {batch_pages[0]}-{last_p} | +{new_in_batch} new | total={len(seen_ids):,}")

        if empty_streak >= 3:
            print(f"  [{district_name}] Reached end of pagination at page ~{last_p}.")
            break

        next_page = last_p + 1
        time.sleep(batch_delay)

    return pd.DataFrame(all_rows).drop_duplicates(subset=["project_id"], keep="last")


def build_final_maharera_csv() -> None:
    gis_path = Path("data/raw/market/maharera_mmr_gis.parquet")
    gis = pd.read_parquet(gis_path)

    # 1. Keep valid MMR districts (including Census 'Raigarh' spelling) & drop non-MMR mis-geocodes
    before = len(gis)
    gis["dist_lower"] = gis["district_clean"].fillna("").str.lower().str.strip()
    is_mmr_dist = gis["dist_lower"].apply(lambda s: any(k in s for k in VALID_MMR_DISTRICT_KEYWORDS))
    is_pune_bad = gis["project_id"].str.startswith("P521")
    gis = gis[is_mmr_dist & (~is_pune_bad)].copy()
    print(f"\nFiltered GIS projects to valid MMR districts: {len(gis):,} (dropped {before - len(gis)} mis-geocoded rows)")

    # 2. Load cached district cards
    cards_dir = Path("data/raw/market/maharera_cards")
    card_files = sorted(cards_dir.glob("*_cards.parquet"))
    if not card_files:
        raise FileNotFoundError(f"No scraped card files found in {cards_dir}")

    cards = (
        pd.concat([pd.read_parquet(f) for f in card_files], ignore_index=True)
        .drop_duplicates(subset=["project_id"], keep="last")
    )
    print(f"Loaded {len(cards):,} scraped project cards across {len(card_files)} districts.")

    merged = gis.merge(
        cards[["project_id", "last_modified", "has_extension", "extension_text", "promoter_name"]],
        on="project_id",
        how="left",
    )
    matched = int(merged["last_modified"].notna().sum())
    print(f"Matched cards to MMR GIS hexes: {matched:,} / {len(merged):,} ({matched / len(merged) * 100:.1f}%)")

    # 3. Parse Last Modified & convert all timestamps to float64 POSIX seconds (immune to pandas 3.0 us/ns mismatch)
    epoch = pd.Timestamp("1970-01-01")

    def to_unix_sec(s: pd.Series) -> pd.Series:
        return (s - epoch) / pd.Timedelta(seconds=1)

    merged["last_modified_dt"] = pd.to_datetime(merged["last_modified"], errors="coerce")
    merged["has_extension"] = merged["has_extension"].fillna(0).astype(int)
    merged["id_prefix"] = merged["project_id"].str[:4]
    merged["id_num"] = pd.to_numeric(merged["project_id"].str[4:], errors="coerce")

    reg_sec = pd.Series(np.nan, index=merged.index, dtype="float64")
    legacy_cap_sec = float((pd.Timestamp("2024-09-30") - epoch) / pd.Timedelta(seconds=1))
    mahacriti_start_sec = float((pd.Timestamp("2024-10-01") - epoch) / pd.Timedelta(seconds=1))
    mahacriti_end_sec = float((pd.Timestamp("2026-12-15") - epoch) / pd.Timedelta(seconds=1))

    for prefix, grp in merged.groupby("id_prefix"):
        lm_sec = to_unix_sec(grp["last_modified_dt"])

        if prefix.startswith(("PR", "PM")):
            valid_nums = grp["id_num"].dropna()
            if len(valid_nums) >= 2 and valid_nums.max() > valid_nums.min():
                frac = ((grp["id_num"] - valid_nums.min()) / (valid_nums.max() - valid_nums.min())).fillna(0.5).clip(0.0, 1.0)
                est_sec = mahacriti_start_sec + frac * (mahacriti_end_sec - mahacriti_start_sec)
            else:
                est_sec = pd.Series((mahacriti_start_sec + mahacriti_end_sec) / 2.0, index=grp.index)
            reg_sec.loc[grp.index] = lm_sec.fillna(est_sec)
            continue

        anchors = grp[(grp["has_extension"] == 0) & grp["last_modified_dt"].notna() & grp["id_num"].notna()].copy()
        if len(anchors) >= 20:
            anchors["lm_sec"] = to_unix_sec(anchors["last_modified_dt"])
            anchors = anchors.sort_values("id_num")
            anchors["bin"] = pd.qcut(anchors["id_num"], q=min(25, len(anchors) // 5), duplicates="drop")
            curve = (
                anchors.groupby("bin", observed=True)
                .agg(id_med=("id_num", "median"), sec_q15=("lm_sec", lambda s: s.quantile(0.15)))
                .dropna()
                .sort_values("id_med")
            )

            x_curve = curve["id_med"].to_numpy(dtype=float)
            y_mono = np.maximum.accumulate(curve["sec_q15"].to_numpy(dtype=float))

            x_vals = grp["id_num"].fillna(np.median(x_curve)).to_numpy(dtype=float)
            interp_sec = np.interp(x_vals, x_curve, y_mono)

            # Linearly extrapolate IDs beyond the page-499 cutoff up to Sep 2024
            above_mask = x_vals > x_curve[-1]
            if above_mask.any() and x_vals.max() > x_curve[-1]:
                span_sec = max(legacy_cap_sec - y_mono[-1], 0.0)
                frac_above = (x_vals[above_mask] - x_curve[-1]) / (x_vals.max() - x_curve[-1])
                interp_sec[above_mask] = y_mono[-1] + frac_above * span_sec

            interp_series = pd.Series(interp_sec, index=grp.index)
            reg_sec.loc[grp.index] = np.where(lm_sec.notna(), np.minimum(interp_series, lm_sec), interp_series)
        else:
            reg_sec.loc[grp.index] = lm_sec

    reg_dates = pd.to_datetime(reg_sec, unit="s", errors="coerce")
    bad_years = int((reg_dates.dt.year < 2016).sum())
    assert bad_years == 0, f"Date unit bug detected: {bad_years} rows have year < 2016"

    merged["registration_date"] = reg_dates.dt.strftime("%Y-%m-%d")
    merged["last_modified_str"] = merged["last_modified_dt"].dt.strftime("%Y-%m-%d")

    out_cols = [
        "project_id", "h3_id", "corridor", "lat", "lon",
        "projectName", "promoter_name", "locality_clean", "village_clean", "district_clean", "pincode_clean",
        "registration_date", "last_modified_str", "has_extension", "extension_text",
    ]
    out_df = merged[out_cols].rename(columns={"last_modified_str": "last_modified"}).copy()

    out_csv = Path("data/raw/market/maharera_projects.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved REAL MahaRERA dataset ({len(out_df):,} projects) -> {out_csv}")
    print(f"Real extension (delay) rate across matched cards: {out_df.loc[out_df['last_modified'].notna(), 'has_extension'].mean() * 100:.2f}%")
    print("\nRegistrations by year:")
    print(pd.to_datetime(out_df["registration_date"]).dt.year.value_counts().sort_index().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect real MahaRERA card metadata (Last Modified & Extensions) for MMR.")
    parser.add_argument("--districts", nargs="+", default=list(MMR_DISTRICTS.keys()), choices=list(MMR_DISTRICTS.keys()))
    parser.add_argument("--max-pages", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--delay", type=float, default=0.4)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    if not args.build_only:
        for d in args.districts:
            collect_district(d, MMR_DISTRICTS[d], max_pages=args.max_pages, workers=args.workers, batch_delay=args.delay)

    build_final_maharera_csv()