from pathlib import Path
import pandas as pd


def main():
    kaggle_dir = Path("data/raw/market/kaggle")
    files = sorted([p for p in kaggle_dir.rglob("*") if p.suffix.lower() in (".csv", ".parquet", ".xlsx")])

    print(f"=== KAGGLE FILES FOUND IN {kaggle_dir} ({len(files)}) ===")
    for f in files:
        print(f"\n--- {f.relative_to(kaggle_dir)} ({f.stat().st_size / 1e6:.2f} MB) ---")
        try:
            df = pd.read_csv(f, nrows=5) if f.suffix.lower() == ".csv" else (
                pd.read_parquet(f).head(5) if f.suffix.lower() == ".parquet" else pd.read_excel(f, nrows=5)
            )
            full_rows = sum(1 for _ in open(f, "rb")) - 1 if f.suffix.lower() == ".csv" else len(df)
            print(f"Approx rows: {full_rows:,} | Columns ({len(df.columns)}): {list(df.columns)}")
            print(df.head(3).to_string(index=False))
        except Exception as e:
            print(f"  Read failed: {e}")

    print("\n=== CHECKING BHIWANDI IN SQUAREYARDS CACHE ===")
    sy = pd.read_parquet("data/raw/market/squareyards/sy_locality_summaries.parquet")
    comp = pd.read_parquet("data/raw/market/squareyards/sy_comparison_tables.parquet")
    print("Bhiwandi rows in summaries:")
    print(sy[sy["slug"].str.contains("bhiwandi", case=False, na=False)][["corridor", "slug", "asking_rate_sqft", "rent_sqft"]].to_string(index=False))
    print("Bhiwandi rows in comparison tables:", len(comp[comp["locality_name"].str.contains("bhiwandi", case=False, na=False)]))


if __name__ == "__main__":
    main()