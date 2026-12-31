"""Unit tests for Phase A multi-region configuration, Maharashtra stamp duty, and CV splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config.regions import (
    compute_universal_hub_commutes,
    get_active_regions,
    get_corridor_to_region_map,
    get_region,
    get_stamp_duty_rates,
    load_regions,
    resolve_region_for_corridor,
)
from src.models.region_cv import make_region_stratified_group_folds


def test_regions_yaml_loads_all_five_maharashtra_regions():
    regions = load_regions()
    assert set(regions.keys()) == {"mmr", "pmr", "nagpur", "nashik", "sambhajinagar"}

    active = [r.region_id for r in get_active_regions()]
    assert set(active) == {"mmr", "pmr", "nagpur", "nashik", "sambhajinagar"}

    mmr = get_region("mmr")
    assert len(mmr.hubs) == 6
    assert len(mmr.corridors) == 7
    assert mmr.hub_by_id("airoli") is not None


def test_corridor_to_region_resolution():
    cmap = get_corridor_to_region_map()
    assert cmap["thane"] == "mmr"
    assert cmap["hinjewadi_wakad"] == "pmr"
    assert cmap["wardha_road_mihan"] == "nagpur"
    assert cmap["gangapur_road"] == "nashik"
    assert cmap["shendra_auric_dmic"] == "sambhajinagar"
    assert resolve_region_for_corridor("Kalyan-Dombivli") == "mmr"
    assert resolve_region_for_corridor("unknown_village") == "mmr"


@pytest.mark.parametrize(
    "region_id,corridor,buyer_type,expected_pct",
    [
        ("mmr", "thane", "male", 7.0),
        ("mmr", "thane", "female_sole", 6.0),
        ("mmr", "thane", "joint_mf", 7.0),
        ("mmr", "thane", "joint_ff", 6.0),
        ("mmr", "mumbai_bmc", "male", 6.0),
        ("mmr", "mumbai_bmc", "female_sole", 5.0),
        ("pmr", "hinjewadi_wakad", "male", 7.0),
        ("pmr", "hinjewadi_wakad", "female_sole", 6.0),
        ("pmr", "chakan_talegaon", "male", 5.0),
        ("pmr", "purandar_saswad", "male", 4.0),
        ("pmr", "purandar_saswad", "female_sole", 3.0),
        ("nagpur", "wardha_road_mihan", "male", 7.0),
        ("nashik", "gangapur_road", "male", 5.0),
        ("nashik", "gangapur_road", "female_sole", 4.0),
        ("sambhajinagar", "shendra_auric_dmic", "male", 5.0),
        ("sambhajinagar", "shendra_auric_dmic", "female_sole", 4.0),
    ],
)
def test_maharashtra_stamp_duty_jurisdictions(region_id, corridor, buyer_type, expected_pct):
    res = get_stamp_duty_rates(region_id, corridor, buyer_type)
    assert res.stamp_duty_pct == pytest.approx(expected_pct)
    assert res.calc_registration_fee(2_000_000) == pytest.approx(20_000.0)
    assert res.calc_registration_fee(8_500_000) == pytest.approx(30_000.0)


def test_universal_hub_commute_features():
    df = pd.DataFrame(
        {
            "h3_id": ["hex_a", "hex_b"],
            "road_tt_bkc_min": [40.0, 55.0],
            "road_tt_lower_parel_min": [52.0, 68.0],
            "road_tt_thane_wagle_min": [18.0, 35.0],
            "road_tt_airoli_min": [22.0, 29.0],
            "road_tt_belapur_min": [36.0, 20.0],
            "road_tt_nmia_min": [45.0, 25.0],
        }
    )
    out = compute_universal_hub_commutes(df, "mmr")
    assert out.loc[0, "road_tt_primary_cbd_min"] == pytest.approx(36.0)
    assert out.loc[0, "road_tt_nearest_it_hub_min"] == pytest.approx(18.0)
    assert out.loc[0, "road_tt_airport_min"] == pytest.approx(45.0)
    # Top-3 shortest for hex_a: 18, 22, 36 -> mean 25.3333
    assert out.loc[0, "road_avg_top3_hubs_min"] == pytest.approx((18.0 + 22.0 + 36.0) / 3.0)


def test_region_stratified_group_folds_zero_hex_leakage():
    rows = []
    for rid, count in [("mmr", 30), ("pmr", 25)]:
        for i in range(count):
            for q in ("2024Q2", "2026Q3"):
                rows.append({"h3_id": f"{rid}_{i:03d}", "region_id": rid, "quarter": q})
    df = pd.DataFrame(rows)

    folds = make_region_stratified_group_folds(df, n_splits=5)
    assert len(folds) == 5

    all_val_indices = []
    for tr, va in folds:
        tr_hexes = set(df.iloc[tr]["h3_id"])
        va_hexes = set(df.iloc[va]["h3_id"])
        assert tr_hexes.isdisjoint(va_hexes), "Hex leaked between train and val!"
        assert set(df.iloc[va]["region_id"]) == {"mmr", "pmr"}, "Fold missing a region!"
        all_val_indices.extend(va.tolist())

    assert sorted(all_val_indices) == list(range(len(df)))