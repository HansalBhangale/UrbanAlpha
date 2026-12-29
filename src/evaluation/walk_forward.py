from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalFold:
    fold_name: str
    train_max_q_idx: int
    test_q_indices: list[int]
    test_quarters: list[str]


def build_purged_walk_forward_folds(
    panel: pd.DataFrame,
    horizon_q: int = 8,
    test_years: tuple[int, ...] = (2024,),
    require_sat_emb: bool = True,
) -> list[TemporalFold]:
    """
    Create strictly leak-free walk-forward folds.
    Uses exact target realization quarter (`target_realized_q_idx_{horizon_q}q <= test_start_idx`)
    when available so irregular real snapshot gaps (e.g., 7Q 2022Q3->2024Q2) are purged accurately.
    """
    target_col = f"target_net_total_ret_{horizon_q}q"
    realized_col = f"target_realized_q_idx_{horizon_q}q"

    valid = panel[panel[target_col].notna()].copy()
    if require_sat_emb:
        valid = valid[valid["has_sat_emb"]].copy()

    cols = ["quarter_idx", "quarter", "year"]
    if realized_col in valid.columns and valid[realized_col].notna().any():
        cols.append(realized_col)
        q_lookup = valid[cols].groupby(["quarter_idx", "quarter", "year"], as_index=False)[realized_col].max()
    else:
        q_lookup = valid[cols].drop_duplicates()
        q_lookup[realized_col] = q_lookup["quarter_idx"] + horizon_q

    q_lookup = q_lookup.sort_values("quarter_idx")

    folds = []
    for test_year in test_years:
        test_rows = q_lookup[q_lookup["year"] == test_year]
        if test_rows.empty:
            continue

        test_start_idx = int(test_rows["quarter_idx"].min())
        train_rows = q_lookup[q_lookup[realized_col] <= test_start_idx]
        if len(train_rows) < 1:
            continue

        folds.append(
            TemporalFold(
                fold_name=f"wf_{test_year}",
                train_max_q_idx=int(train_rows["quarter_idx"].max()),
                test_q_indices=test_rows["quarter_idx"].tolist(),
                test_quarters=test_rows["quarter"].tolist(),
            )
        )

    return folds


def build_geographic_holdout_splits(
    panel: pd.DataFrame,
    holdout_corridors: tuple[str, ...] = ("panvel", "vasai_virar"),
    horizon_q: int = 8,
    test_year: int = 2024,
    require_sat_emb: bool = True,
) -> list[dict]:
    """
    Spatial + temporal holdout: train ONLY on non-holdout corridors realized on or before test_year,
    and evaluate ONLY on completely unseen corridors in test_year.
    """
    target_col = f"target_net_total_ret_{horizon_q}q"
    realized_col = f"target_realized_q_idx_{horizon_q}q"

    valid = panel[panel[target_col].notna()].copy()
    if require_sat_emb:
        valid = valid[valid["has_sat_emb"]].copy()

    test_q = sorted(valid.loc[valid["year"] == test_year, "quarter_idx"].unique().tolist())
    if not test_q:
        return []

    test_start_idx = min(test_q)
    if realized_col in valid.columns and valid[realized_col].notna().any():
        time_train_mask = valid[realized_col] <= test_start_idx
    else:
        time_train_mask = valid["quarter_idx"] <= (test_start_idx - horizon_q)

    splits = []
    for corr in holdout_corridors:
        train_mask = time_train_mask & (valid["corridor"] != corr)
        test_mask = (valid["quarter_idx"].isin(test_q)) & (valid["corridor"] == corr)
        if train_mask.sum() >= 30 and test_mask.sum() >= 8:
            splits.append({
                "holdout_corridor": corr,
                "train_df": valid[train_mask].copy(),
                "test_df": valid[test_mask].copy(),
            })
    return splits