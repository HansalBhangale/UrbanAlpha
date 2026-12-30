"""Read-only artifact, release and doc parity guard (audit P2 item 13)."""
import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PRED = ART / "predictions"
BENCH = ART / "benchmarks"
README = (ROOT / "README.md").read_text(encoding="utf-8")
FACTS = (ROOT / "frontend" / "src" / "data" / "facts.ts").read_text(encoding="utf-8")


def _strict_json(path: Path) -> dict:
    def reject(val):
        raise ValueError(f"Non-finite JSON constant: {val}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def test_live_artifact_integrity_and_cross_conformal_release():
    live = pd.read_parquet(PRED / "urban_alpha_live_2026q3.parquet")
    assert len(live) == 209 and live["h3_id"].nunique() == 209
    nums = live.select_dtypes(include="number")
    assert not nums.isin([float("inf"), float("-inf")]).any().any(), "Infinite value in live artifact"
    assert ((live["fair_q10_sqft"] <= live["fair_q50_sqft"]) & (live["fair_q50_sqft"] <= live["fair_q90_sqft"])).all()

    summary = _strict_json(PRED / "live_export_summary.json")
    assert summary["n_obs"] == 128
    assert len(summary["cross_conformal_fold_qhats"]) == 5
    assert 0.75 <= summary["oos_cqr_cov80"] <= 0.88
    assert float(live["cqr_qhat"].iloc[0]) == summary["production_cqr_qhat"]
    assert math.isclose(summary["metrics"]["oos_cqr_cov80"], summary["oos_cqr_cov80"])

    release = _strict_json(ART / "active_release.json")
    assert all(release["gates_passed"].values())
    assert release["metrics"]["oos_cqr_cov80"] == summary["oos_cqr_cov80"]
    rel_dir = ROOT / release["snapshot_dir"]
    for name in release["files"]:
        src = next(p for p in (PRED / name, BENCH / name) if p.exists())
        assert (rel_dir / name).read_bytes() == src.read_bytes(), f"Release snapshot drift: {name}"


def test_explainability_reconciles_all_209_hexes():
    ex = _strict_json(PRED / "urban_alpha_explainability_2026q3.json")
    live = pd.read_parquet(PRED / "urban_alpha_live_2026q3.parquet").set_index("h3_id")
    assert len(ex["hexes"]) == 209
    assert set(ex["hexes"]) == set(live.index)
    assert len(ex["opening_projects_2026_2029"]) == 7

    for h3_id, payload in ex["hexes"].items():
        wf = payload["shap_waterfall"]
        assert len(wf["buckets"]) == 7
        recon = wf["base_mmr_sqft"] + sum(b["delta_sqft"] for b in wf["buckets"])
        assert recon == wf["fair_q50_sqft"], f"SHAP {h3_id}: {recon} != {wf['fair_q50_sqft']}"
        assert float(wf["fair_q50_sqft"]) == float(live.loc[h3_id, "fair_q50_sqft"])
        comps = payload["physical_comps"]
        assert len(comps) == 3 and all(c["h3_id"] != h3_id for c in comps)
        assert payload["auto_thesis"].strip()


def test_benchmark_csvs_match_readme_and_facts():
    summary = _strict_json(PRED / "live_export_summary.json")["metrics"]
    by_fold = pd.read_csv(BENCH / "phase4_gatv2_by_fold.csv")
    e3_26 = by_fold[(by_fold["model"] == "E3_ensemble_gatv2_catboost") & (by_fold["fold"] == "wf_2026_squareyards")].iloc[0]
    stage1 = pd.read_csv(BENCH / "boom_stage1_oos.csv")
    b4_8 = stage1[(stage1["model"] == "B4_catboost_full_boom") & (stage1["horizon"] == "8Q")].iloc[0]
    b4_12 = stage1[(stage1["model"] == "B4_catboost_full_boom") & (stage1["horizon"] == "12Q")].iloc[0]

    # README headline metrics trace directly to fresh artifacts/CSVs.
    for token in [
        f"{summary['r2_log']:.4f}",
        f"{summary['mdape_pct']:.2f}%",
        f"{summary['hit_15_pct']:.1f}%",
        f"{summary['spearman_all']:.4f}",
        f"{summary['oos_cqr_cov80'] * 100:.2f}%",
        f"{e3_26['r2_log']:.4f}",
        f"{e3_26['mdape_pct']:.2f}%",
        f"{e3_26['hit_15_pct']:.1f}%",
        f"{e3_26['spearman_all']:.4f}",
        f"{e3_26['within_corr_rho']:.4f}",
        f"{e3_26['coverage_80'] * 100:.2f}%",
        f"{b4_8['spearman_boom']:.4f}",
        f"{b4_8['roc_auc_top25']:.4f}",
        f"{b4_8['precision_at_20']:.1f}%",
        f"{b4_12['spearman_boom']:.4f}",
        f"{b4_12['roc_auc_top25']:.4f}",
        f"{b4_12['precision_at_20']:.1f}%",
    ]:
        assert token in README, f"README missing fresh metric {token}"

    # facts.ts spatial/temporal/backtest tabs trace to the same outputs.
    spatial_block = FACTS.split("spatial: {")[1].split("temporal: {")[0]
    temporal_block = FACTS.split("temporal: {")[1].split("backtest: {")[0]
    backtest_block = FACTS.split("backtest: {")[1].split("causal: {")[0]
    for token in [f"value: {summary['mdape_pct']:.2f}", f"value: {summary['r2_log']:.4f}", f"value: {summary['spearman_all']:.4f}", f"value: {summary['oos_cqr_cov80'] * 100:.2f}"]:
        assert token in spatial_block, f"facts.ts spatial missing {token}"
    for token in [f"value: {e3_26['mdape_pct']:.2f}", f"value: {e3_26['r2_log']:.4f}", f"value: {e3_26['spearman_all']:.4f}", f"value: {e3_26['coverage_80'] * 100:.2f}"]:
        assert token in temporal_block, f"facts.ts temporal missing {token}"
    assert f"value: {b4_8['precision_at_20']:.1f}" in backtest_block

    # Pooled and 2026-fold tables in README match CSVs row by row.
    pooled = README.split("#### Pooled OOS")[1].split("#### Strict Temporal OOS")[0]
    temporal = README.split("#### Strict Temporal OOS")[1].split("#### Leave-One-Corridor-Out")[0]
    comp = pd.read_csv(BENCH / "phase4_gatv2_comparison.csv").set_index("model")
    for model in ("G1_st_gatv2_pure_phys", "E3_ensemble_gatv2_catboost"):
        row = comp.loc[model]
        line = next(l for l in pooled.splitlines() if f"`{model}`" in l)
        for token in [f"{row['spearman_all']:.4f}", f"{row['within_corr_rho']:.4f}", f"{row['r2_log']:.4f}", f"{row['mdape_pct']:.2f}%", f"{row['hit_15_pct']:.1f}%", f"{row['coverage_80']:.4f}", f"{row['width_log']:.4f}"]:
            assert token in line, f"README pooled {model} missing {token}"
    for model in ("G1_st_gatv2_pure_phys", "E3_ensemble_gatv2_catboost"):
        row = by_fold[(by_fold["model"] == model) & (by_fold["fold"] == "wf_2026_squareyards")].iloc[0]
        line = next(l for l in temporal.splitlines() if f"`{model}`" in l)
        for token in [f"{row['spearman_all']:.4f}", f"{row['within_corr_rho']:.4f}", f"{row['r2_log']:.4f}", f"{row['mdape_pct']:.2f}%", f"{row['hit_15_pct']:.1f}%", f"{row['coverage_80']:.4f}"]:
            assert token in line, f"README temporal {model} missing {token}"

    # Dual-regime boom gate rows match README.
    boom = pd.read_csv(BENCH / "boom_v2_backtest.csv")
    bt_block = README.split("#### Mitigated Boom v2.2 Blind 4Y Backtest")[1].split("#### Live")[0]
    for mode in ("STRICT_ZERO_2026_OSM_OSRM", "FULL_WITH_OSM_OSRM"):
        row = boom[(boom["mode"] == mode) & (boom["subset"].str.contains("exact_both"))].iloc[0]
        line = next(l for l in bt_block.splitlines() if mode in l and "exact_both" in l)
        for token in [f"{row['spearman_all']:+.4f}", f"{row['within_corr_rho']:+.4f}", f"{row['partial_rho_logp22']:+.4f}", f"{row['bounce_corr_neg_logp22']:+.4f}", f"{abs(row['spread_pp']):.1f}pp", f"{row['top_q_beat_med_pct']:.0f}%"]:
            assert token in line, f"README boom {mode} missing {token}"


def test_corridors_and_tiers_match_live_artifact_and_docs():
    live = pd.read_parquet(PRED / "urban_alpha_live_2026q3.parquet")
    key_to_name = {
        "bhiwandi": "Bhiwandi",
        "kalyan_dombivli": "Kalyan–Dombivli",
        "mira_bhayandar": "Mira–Bhayandar",
        "thane": "Thane",
        "vasai_virar": "Vasai–Virar",
        "navi_mumbai": "Navi Mumbai",
        "panvel": "Panvel",
    }
    grp = live.groupby("corridor").agg(
        ask=("obs_price_sqft", "median"),
        fair=("fair_q50_sqft", "median"),
        rerate=("ooh_rerating_3y_pct", "median"),
        gain=("sched_commute_gain_min", "mean"),
    )
    corridor_section = README.split("#### Live `2026Q3 → 2029Q3` Corridor Summary")[1].split("</details>")[0]
    for key, name in key_to_name.items():
        row = grp.loc[key]
        m = re.search(
            rf"name: '{re.escape(name)}', ask: (\d+), fair: (\d+), rerate: ([\d.]+), commuteGain: ([\d.]+)",
            FACTS,
        )
        assert m, f"facts.ts corridor missing: {name}"
        ask, fair, rerate, gain = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
        assert abs(ask - row["ask"]) <= 0.51 and abs(fair - row["fair"]) <= 0.51
        assert abs(rerate - row["rerate"]) <= 0.011 and abs(gain - row["gain"]) <= 0.011
        table_row = next(l for l in corridor_section.splitlines() if l.startswith(f"| **{name}** |"))
        assert f"₹{ask:,}" in table_row and f"₹{fair:,}" in table_row
        assert f"{rerate:.2f}%" in table_row and f"{gain:.2f}" in table_row

    tier_counts = live["investment_tier"].value_counts()
    tier_doc = {
        "Unpriced frontier": "Unpriced Frontier Discovery",
        "High-risk caution": "High-Risk Caution (Flood / Delay)",
        "Fairly valued, hold": "Fairly Valued / Hold",
        "High-conviction boom and value": "High-Conviction Boom + Value",
        "Rich or overpriced": "Rich / Overpriced",
        "Undervalued": "Undervalued Fundamental",
    }
    for doc_name, live_name in tier_doc.items():
        m = re.search(rf"name: '{re.escape(doc_name)}', n: (\d+)", FACTS)
        assert m and int(m.group(1)) == int(tier_counts[live_name]), f"Tier drift: {doc_name}"


def test_design_docs_sync_tokens_and_checklist():
    root_design = (ROOT / "design.md").read_bytes()
    front_design = (ROOT / "frontend" / "design.md").read_bytes()
    assert root_design == front_design, "design.md and frontend/design.md diverge"
    text = root_design.decode("utf-8")
    for token in ("--ink-mute", "--jade-ink", "--jade-ink-deep", "--marigold-ink", "#0E1411", "#0A2723", "#131F17", "#34423A", "#55665B", "OpenFreeMap"):
        assert token in text, f"design.md missing {token}"
    for m in range(18, 27):
        assert f"| M{m} |" in text, f"design.md missing M{m}"
    assert "- [x] Interactive React + TypeScript" in README
    assert "10.163" in README and "6.08" not in README
