"""Region-stratified Out-of-Hex cross-validation splitter."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def make_region_stratified_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "h3_id",
    region_col: str = "region_id",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic Out-of-Hex CV folds.

    - Single-region panel (e.g., MMR-only): returns exact GroupKFold(n_splits) splits
      preserving historical MMR fold assignments.
    - Multi-region panel (e.g., MMR + PMR + Nagpur): uses StratifiedGroupKFold so every
      fold has balanced regional representation with zero h3_id overlap between train/val.
    """
    if group_col not in df.columns:
        raise ValueError(f"Missing required group_col '{group_col}'")

    groups = df[group_col].astype(str).to_numpy()
    idx = np.arange(len(df))

    if region_col not in df.columns:
        return list(GroupKFold(n_splits=n_splits).split(idx, groups=groups))

    regions = df[region_col].astype(str).to_numpy()
    unique_regions = np.unique(regions)

    if len(unique_regions) <= 1:
        return list(GroupKFold(n_splits=n_splits).split(idx, groups=groups))

    # Ensure every region has at least n_splits distinct hexes before stratifying
    min_hexes = min(
        df.loc[df[region_col].astype(str) == r, group_col].nunique()
        for r in unique_regions
    )
    if min_hexes < n_splits:
        return list(GroupKFold(n_splits=n_splits).split(idx, groups=groups))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    return list(sgkf.split(idx, y=regions, groups=groups))


def iter_region_stratified_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "h3_id",
    region_col: str = "region_id",
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    for fold_idx, (tr, va) in enumerate(
        make_region_stratified_group_folds(df, n_splits=n_splits, group_col=group_col, region_col=region_col)
    ):
        yield fold_idx, tr, va