import sys
import json
import os
import shutil
import subprocess
import argparse
from datetime import datetime, timezone
from pathlib import Path
from urllib import request as urlrequest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "artifacts"
PRED_DIR = ART_DIR / "predictions"
BENCH_DIR = ART_DIR / "benchmarks"
RELEASES_DIR = ART_DIR / "releases"
MON_DIR = ART_DIR / "monitoring"
ACTIVE_RELEASE_PATH = ART_DIR / "active_release.json"
DRIFT_LOG_PATH = MON_DIR / "drift_log.csv"

PROMOTED_ARTIFACTS = [
    PRED_DIR / "urban_alpha_live_2026q3.parquet",
    PRED_DIR / "gatv2_attention_2026q3.parquet",
    PRED_DIR / "next_boom_v2_2026_2029.parquet",
    PRED_DIR / "urban_alpha_explainability_2026q3.json",
    PRED_DIR / "live_export_summary.json",
    PRED_DIR / "causal_uplift_2026q3.parquet",
    BENCH_DIR / "phase2_avm_tabular.csv",
    BENCH_DIR / "phase2_avm_tabular_by_fold.csv",
    BENCH_DIR / "phase4_gatv2_comparison.csv",
    BENCH_DIR / "phase4_gatv2_by_fold.csv",
    BENCH_DIR / "phase5_causal_uplift.csv",
    BENCH_DIR / "phase5_causal_cate_by_corridor.csv",
    BENCH_DIR / "boom_stage1_oos.csv",
    BENCH_DIR / "boom_v2_backtest.csv",
]


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n[STEP] {label}: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {label}")


def evaluate_gates() -> tuple[bool, dict]:
    live_df = pd.read_parquet(PRED_DIR / "urban_alpha_live_2026q3.parquet")
    obs = live_df.dropna(subset=["obs_price_sqft", "fair_q50_sqft"])

    live_mdape = float(np.median(np.abs(obs["fair_q50_sqft"] - obs["obs_price_sqft"]) / obs["obs_price_sqft"]) * 100.0)
    live_cov80 = float(((obs["obs_price_sqft"] >= obs["fair_q10_sqft"]) & (obs["obs_price_sqft"] <= obs["fair_q90_sqft"])).mean())

    bt_df = pd.read_csv(BENCH_DIR / "boom_v2_backtest.csv")
    strict_exact = bt_df[
        (bt_df["mode"] == "STRICT_ZERO_2026_OSM_OSRM") & (bt_df["subset"].str.contains("exact_both"))
    ]
    full_exact = bt_df[
        (bt_df["mode"] == "FULL_WITH_OSM_OSRM") & (bt_df["subset"].str.contains("exact_both"))
    ]
    assert len(strict_exact) == 1 and len(full_exact) == 1, "Expected one exact_both row per boom regime."
    boom_partial = float(strict_exact["partial_rho_logp22"].iloc[0])
    boom_bounce = float(strict_exact["bounce_corr_neg_logp22"].iloc[0])
    boom_full_partial = float(full_exact["partial_rho_logp22"].iloc[0])
    boom_full_bounce = float(full_exact["bounce_corr_neg_logp22"].iloc[0])

    summary_path = PRED_DIR / "live_export_summary.json"
    export_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    oos_cov80 = export_summary.get("oos_cqr_cov80")

    # Run contract test suite as a hard promotion gate
    test_res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_api.py", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    pytest_passed = test_res.returncode == 0

    checks = {
        "live_ooh_mdape_le_12_5": live_mdape <= 12.5,
        "live_cqr_cov80_in_band": 0.75 <= live_cov80 <= 0.88,
        "oos_cqr_cov80_in_band": oos_cov80 is not None and 0.75 <= float(oos_cov80) <= 0.88,
        "boom_zero_bounce_abs_lt_0_15": abs(boom_bounce) < 0.15 and abs(boom_full_bounce) < 0.15,
        "boom_partial_rho_gt_0_25": boom_partial > 0.25 and boom_full_partial > 0.25,
        "hex_count_eq_209": len(live_df) == 209,
        "pytest_contracts_pass": pytest_passed,
    }
    metrics = {
        "n_observed": int(len(obs)),
        "median_obs_sqft": round(float(obs["obs_price_sqft"].median()), 1),
        "median_fair_sqft": round(float(obs["fair_q50_sqft"].median()), 1),
        "live_ooh_mdape_pct": round(live_mdape, 2),
        "live_cqr_cov80": round(live_cov80, 4),
        "oos_cqr_cov80": round(float(oos_cov80), 4) if oos_cov80 is not None else None,
        "boom_partial_rho": round(boom_partial, 4),
        "boom_bounce_corr": round(boom_bounce, 4),
        "boom_full_partial_rho": round(boom_full_partial, 4),
        "boom_full_bounce_corr": round(boom_full_bounce, 4),
        "checks": checks,
    }
    if not pytest_passed:
        print(test_res.stdout)
        print(test_res.stderr)
    return all(checks.values()), metrics


def main():
    parser = argparse.ArgumentParser(description="Gated Continuous Retraining & Atomic Release Promoter for UrbanAlpha.")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training and audit/promote current artifacts")
    parser.add_argument("--quarter", default="2026Q3", help="Release quarter label")
    parser.add_argument("--reload-url", default=None, help="Optional FastAPI reload URL (e.g. http://127.0.0.1:8000/api/v1/admin/reload)")
    args = parser.parse_args()

    if not args.skip_train:
        py = sys.executable
        run_step([py, "src/ingestion/infra_events.py"], "Rebuild infrastructure graph")
        run_step([py, "src/ingestion/market_panel.py"], "Rebuild master panel")
        run_step([py, "src/models/tabular.py"], "Train Phase 2 tabular AVM")
        run_step([py, "src/models/st_gnn.py", "--seeds", "5", "--window", "4"], "Train Phase 4 ST-GATv2")
        run_step([py, "src/models/boom_engine_v2.py", "--seeds", "5"], "Run mitigated Boom Engine v2.2")
        run_step([py, "src/models/export_live_scores.py", "--seeds-per-fold", "2"], "Export unified 209-hex scores")
        run_step([py, "src/models/export_explainability.py"], "Export SHAP + LOPO explainability bundle")

    now_utc = datetime.now(timezone.utc)
    release_id = f"{args.quarter}_{now_utc.strftime('%Y%m%dT%H%M%SZ')}"
    passed, metrics = evaluate_gates()

    MON_DIR.mkdir(parents=True, exist_ok=True)
    log_row = {
        "timestamp_utc": now_utc.isoformat(),
        "release_id": release_id,
        "as_of_quarter": args.quarter,
        "n_observed": metrics["n_observed"],
        "median_obs_sqft": metrics["median_obs_sqft"],
        "median_fair_sqft": metrics["median_fair_sqft"],
        "live_ooh_mdape_pct": metrics["live_ooh_mdape_pct"],
        "live_cqr_cov80": metrics["live_cqr_cov80"],
        "oos_cqr_cov80": metrics["oos_cqr_cov80"],
        "boom_partial_rho": metrics["boom_partial_rho"],
        "boom_bounce_corr": metrics["boom_bounce_corr"],
        "promoted": passed,
    }
    if DRIFT_LOG_PATH.exists():
        pd.concat([pd.read_csv(DRIFT_LOG_PATH), pd.DataFrame([log_row])], ignore_index=True).to_csv(DRIFT_LOG_PATH, index=False)
    else:
        pd.DataFrame([log_row]).to_csv(DRIFT_LOG_PATH, index=False)

    print("\n=== PROMOTION GATE AUDIT ===")
    for k, v in metrics["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    if not passed:
        print("\nPromotion BLOCKED. Champion release remains active.")
        sys.exit(1)

    # Snapshot promoted artifacts for instant rollback
    rel_dir = RELEASES_DIR / release_id
    rel_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in PROMOTED_ARTIFACTS:
        if src.exists():
            shutil.copy2(src, rel_dir / src.name)
            copied.append(src.name)

    manifest = {
        "release_id": release_id,
        "promoted_at_utc": now_utc.isoformat(),
        "as_of_quarter": args.quarter,
        "metrics": {k: v for k, v in metrics.items() if k != "checks"},
        "gates_passed": metrics["checks"],
        "snapshot_dir": str(rel_dir.relative_to(ROOT)),
        "files": copied,
    }
    tmp_path = ACTIVE_RELEASE_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_path.replace(ACTIVE_RELEASE_PATH)
    print(f"\nPromoted release '{release_id}' -> {ACTIVE_RELEASE_PATH}")

    if args.reload_url:
        token = os.getenv("URBANALPHA_ADMIN_TOKEN", "").strip()
        if not token:
            raise RuntimeError("URBANALPHA_ADMIN_TOKEN must be set when using --reload-url.")
        req = urlrequest.Request(args.reload_url, method="POST", headers={"X-Admin-Token": token})
        with urlrequest.urlopen(req, timeout=15) as resp:
            print(f"Hot-reload response ({resp.status}): {resp.read().decode('utf-8')}")


if __name__ == "__main__":
    main()