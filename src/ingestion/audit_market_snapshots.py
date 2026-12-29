import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def main():
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    rera = pd.read_csv("data/raw/market/maharera_projects.csv", usecols=["h3_id", "locality_clean", "village_clean"])

    # Attach most common MahaRERA locality label per hex for human-readable spot checks
    rera["loc"] = rera["locality_clean"].fillna("").str.strip()
    rera.loc[rera["loc"].str.lower().isin(["", "not available"]), "loc"] = rera["village_clean"].fillna("").str.strip()
    top_loc = (
        rera[rera["loc"] != ""]
        .groupby(["h3_id", "loc"])
        .size()
        .reset_index(name="n")
        .sort_values(["h3_id", "n"], ascending=[True, False])
        .drop_duplicates("h3_id")
        .set_index("h3_id")["loc"]
        .to_dict()
    )

    piv_rel = snaps.pivot(index=["h3_id", "corridor"], columns="quarter", values="corridor_rel_ratio")
    piv_tier = snaps.pivot(index=["h3_id", "corridor"], columns="quarter", values="observed_tier")
    piv_px = snaps.pivot(index=["h3_id", "corridor"], columns="quarter", values="price_per_sqft")

    print("=== 1. CROSS-PORTAL SPEARMAN CORRELATION OF RELATIVE PRICE RATIOS ===")
    print("(Checking whether micro-market rankings agree across independent portals)")
    pairs = [("2021Q2", "2022Q3"), ("2021Q2", "2024Q2"), ("2022Q3", "2024Q2"), ("2024Q2", "2026Q3"), ("2022Q3", "2026Q3")]
    for q1, q2 in pairs:
        # Strict: exact_hex in both; Relaxed: exact_hex or ring1_neighbor in both
        m_exact = (piv_tier[q1] == "exact_hex") & (piv_tier[q2] == "exact_hex")
        m_obs = (piv_tier[q1] != "corridor_fallback") & (piv_tier[q2] != "corridor_fallback")

        r_ex = spearmanr(piv_rel.loc[m_exact, q1], piv_rel.loc[m_exact, q2]).statistic if m_exact.sum() >= 5 else np.nan
        r_ob = spearmanr(piv_rel.loc[m_obs, q1], piv_rel.loc[m_obs, q2]).statistic if m_obs.sum() >= 5 else np.nan
        print(f"  {q1} vs {q2}: exact_both={m_exact.sum():3d} (rho={r_ex:+.3f}) | exact+ring1={m_obs.sum():3d} (rho={r_ob:+.3f})")

    print("\n=== 2. WITHIN-CORRIDOR SPEARMAN (2024Q2 Makaan vs 2026Q3 SquareYards, exact+ring1) ===")
    for corr, grp in piv_rel.groupby(level="corridor"):
        t_grp = piv_tier.loc[grp.index]
        m = (t_grp["2024Q2"] != "corridor_fallback") & (t_grp["2026Q3"] != "corridor_fallback")
        if m.sum() >= 5:
            rho = spearmanr(grp.loc[m, "2024Q2"], grp.loc[m, "2026Q3"]).statistic
            rel_chg = (grp.loc[m, "2026Q3"] / grp.loc[m, "2024Q2"] - 1.0)
            print(
                f"  {corr:16s} | n={m.sum():2d} | rho={rho:+.3f} | "
                f"rel_ratio_chg p10={rel_chg.quantile(0.10):+.2%}, p50={rel_chg.median():+.2%}, p90={rel_chg.quantile(0.90):+.2%}"
            )
        else:
            print(f"  {corr:16s} | n={m.sum():2d} (too sparse)")

    print("\n=== 3. SANITY SPOT CHECK: TOP & BOTTOM 3 HEXES PER CORRIDOR (2024Q2 & 2026Q3) ===")
    for corr in ["thane", "navi_mumbai", "panvel", "kalyan_dombivli"]:
        sub = piv_px.xs(corr, level="corridor").copy()
        sub["locality"] = [top_loc.get(h, "Unknown")[:22] for h in sub.index]
        sub["t24"] = piv_tier.xs(corr, level="corridor")["2024Q2"]
        sub["t26"] = piv_tier.xs(corr, level="corridor")["2026Q3"]
        sub = sub[sub["t24"] == "exact_hex"].sort_values("2024Q2", ascending=False)
        print(f"\n  [{corr.upper()}] Top 3 vs Bottom 3 (sorted by 2024Q2 Makaan GPS):")
        show = pd.concat([sub.head(3), sub.tail(3)])
        print(show[["locality", "2022Q3", "2024Q2", "2026Q3", "t26"]].round(0).to_string())


if __name__ == "__main__":
    main()