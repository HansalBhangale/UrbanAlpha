"""Region configuration loader, Maharashtra stamp-duty resolver, and universal hub-commute helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
REGIONS_YAML_PATH = REPO_ROOT / "configs" / "regions.yaml"
DEFAULT_REGION_ID = "mmr"

BuyerType = Literal["male", "female_sole", "joint_mf", "joint_ff"]
HubRole = Literal["cbd", "it", "industrial", "airport"]


@dataclass(frozen=True)
class HubConfig:
    id: str
    name: str
    role: HubRole
    lat: float
    lon: float
    commute_col: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "lat": self.lat,
            "lon": self.lon,
            "at": [self.lon, self.lat],
            "commute_col": self.commute_col,
        }


@dataclass(frozen=True)
class CameraConfig:
    center: tuple[float, float]
    zoom: float
    pitch: float
    bearing: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": [self.center[0], self.center[1]],
            "zoom": self.zoom,
            "pitch": self.pitch,
            "bearing": self.bearing,
        }


@dataclass(frozen=True)
class StampDutyConfig:
    default_male_pct: float
    female_rebate_pct: float
    registration_pct: float
    registration_cap_inr: float
    registration_cap_threshold_inr: float
    rule_label: str
    corridor_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_male_pct": self.default_male_pct,
            "female_rebate_pct": self.female_rebate_pct,
            "registration_pct": self.registration_pct,
            "registration_cap_inr": self.registration_cap_inr,
            "rule_label": self.rule_label,
        }


@dataclass(frozen=True)
class StampDutyResult:
    region_id: str
    corridor: str | None
    buyer_type: BuyerType
    stamp_duty_pct: float
    male_base_pct: float
    registration_pct: float
    registration_cap_inr: float
    registration_cap_threshold_inr: float
    rule_label: str

    def calc_registration_fee(self, agreement_value_inr: float) -> float:
        if agreement_value_inr > self.registration_cap_threshold_inr:
            return float(self.registration_cap_inr)
        return float(min(agreement_value_inr * (self.registration_pct / 100.0), self.registration_cap_inr))


@dataclass(frozen=True)
class RegionConfig:
    region_id: str
    display_name: str
    short_name: str
    status: Literal["active", "planned"]
    camera: CameraConfig
    bbox: tuple[float, float, float, float]
    stamp_duty: StampDutyConfig
    hubs: tuple[HubConfig, ...]
    corridors: tuple[str, ...]

    def hub_by_id(self, hub_id: str) -> HubConfig | None:
        key = hub_id.strip().lower()
        for h in self.hubs:
            if h.id == key:
                return h
        return None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "display_name": self.display_name,
            "short_name": self.short_name,
            "status": self.status,
            "camera": self.camera.to_dict(),
            "bbox": list(self.bbox),
            "stamp_duty": self.stamp_duty.to_dict(),
            "hubs": [h.to_dict() for h in self.hubs],
            "corridors": list(self.corridors),
        }


def _normalize_slug(val: str | None) -> str:
    if not val:
        return ""
    return val.strip().lower().replace("-", "_").replace(" ", "_")


@lru_cache(maxsize=1)
def load_regions(path: Path = REGIONS_YAML_PATH) -> dict[str, RegionConfig]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    regions: dict[str, RegionConfig] = {}
    for rid, cfg in raw["regions"].items():
        cam_raw = cfg["camera"]
        sd_raw = cfg["stamp_duty"]
        hubs = tuple(
            HubConfig(
                id=h["id"],
                name=h["name"],
                role=h["role"],
                lat=float(h["lat"]),
                lon=float(h["lon"]),
                commute_col=h["commute_col"],
            )
            for h in cfg["hubs"]
        )
        regions[rid] = RegionConfig(
            region_id=rid,
            display_name=cfg["display_name"],
            short_name=cfg["short_name"],
            status=cfg["status"],
            camera=CameraConfig(
                center=(float(cam_raw["center"][0]), float(cam_raw["center"][1])),
                zoom=float(cam_raw["zoom"]),
                pitch=float(cam_raw["pitch"]),
                bearing=float(cam_raw["bearing"]),
            ),
            bbox=tuple(float(x) for x in cfg["bbox"]),  # type: ignore[arg-type]
            stamp_duty=StampDutyConfig(
                default_male_pct=float(sd_raw["default_male_pct"]),
                female_rebate_pct=float(sd_raw["female_rebate_pct"]),
                registration_pct=float(sd_raw.get("registration_pct", 1.0)),
                registration_cap_inr=float(sd_raw.get("registration_cap_inr", 30_000)),
                registration_cap_threshold_inr=float(sd_raw.get("registration_cap_threshold_inr", 3_000_000)),
                rule_label=str(sd_raw["rule_label"]),
                corridor_overrides=dict(sd_raw.get("corridor_overrides") or {}),
            ),
            hubs=hubs,
            corridors=tuple(_normalize_slug(c) for c in cfg.get("corridors", [])),
        )
    return regions


def reload_regions() -> dict[str, RegionConfig]:
    load_regions.cache_clear()
    return load_regions()


def get_region(region_id: str) -> RegionConfig:
    key = _normalize_slug(region_id)
    regions = load_regions()
    if key not in regions:
        raise ValueError(f"Unknown region_id '{region_id}'. Valid regions: {sorted(regions.keys())}")
    return regions[key]


def get_active_regions() -> list[RegionConfig]:
    return [r for r in load_regions().values() if r.status == "active"]


def get_corridor_to_region_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for rid, reg in load_regions().items():
        for corr in reg.corridors:
            mapping[corr] = rid
    return mapping


def resolve_region_for_corridor(corridor: str | None, fallback: str = DEFAULT_REGION_ID) -> str:
    slug = _normalize_slug(corridor)
    return get_corridor_to_region_map().get(slug, fallback)


def get_stamp_duty_rates(
    region_id: str,
    corridor: str | None = None,
    buyer_type: BuyerType = "male",
) -> StampDutyResult:
    """Resolve FY 2026-27 Maharashtra IGR stamp duty and registration rules for any region/corridor."""
    if buyer_type not in ("male", "female_sole", "joint_mf", "joint_ff"):
        raise ValueError(f"Invalid buyer_type '{buyer_type}'")

    reg = get_region(region_id)
    sd = reg.stamp_duty
    corr_slug = _normalize_slug(corridor)
    override = sd.corridor_overrides.get(corr_slug, {})

    male_pct = float(override.get("male_pct", sd.default_male_pct))
    rule_label = str(override.get("rule_label", sd.rule_label))
    is_women_only = buyer_type in ("female_sole", "joint_ff")
    effective_pct = max(0.0, male_pct - (sd.female_rebate_pct if is_women_only else 0.0))

    return StampDutyResult(
        region_id=reg.region_id,
        corridor=corr_slug or None,
        buyer_type=buyer_type,
        stamp_duty_pct=effective_pct,
        male_base_pct=male_pct,
        registration_pct=sd.registration_pct,
        registration_cap_inr=sd.registration_cap_inr,
        registration_cap_threshold_inr=sd.registration_cap_threshold_inr,
        rule_label=rule_label,
    )


def compute_universal_hub_commutes(df: pd.DataFrame, region_id: str) -> pd.DataFrame:
    """Compute region-agnostic role-based road commute features from a region's configured hubs.

    Adds four universal ML features without mutating or removing legacy region-specific columns:
      - road_tt_primary_cbd_min: fastest drive time to a regional CBD hub
      - road_tt_nearest_it_hub_min: fastest drive time to a regional IT/industrial employment hub
      - road_tt_airport_min: drive time to the regional airport hub
      - road_avg_top3_hubs_min: mean of the 3 shortest regional hub drive times
    """
    reg = get_region(region_id)
    out = df.copy()

    def _present_cols(roles: tuple[HubRole, ...]) -> list[str]:
        cols = [h.commute_col for h in reg.hubs if h.role in roles and h.commute_col in out.columns]
        return cols

    cbd_cols = _present_cols(("cbd",))
    it_cols = _present_cols(("it",)) or _present_cols(("industrial", "cbd"))
    airport_cols = _present_cols(("airport",))
    all_hub_cols = [h.commute_col for h in reg.hubs if h.commute_col in out.columns]

    out["road_tt_primary_cbd_min"] = out[cbd_cols].min(axis=1) if cbd_cols else np.nan
    out["road_tt_nearest_it_hub_min"] = out[it_cols].min(axis=1) if it_cols else np.nan
    out["road_tt_airport_min"] = out[airport_cols].min(axis=1) if airport_cols else np.nan

    if all_hub_cols:
        mat = np.sort(out[all_hub_cols].to_numpy(dtype=float), axis=1)
        k = min(3, mat.shape[1])
        out["road_avg_top3_hubs_min"] = np.nanmean(mat[:, :k], axis=1)
    else:
        out["road_avg_top3_hubs_min"] = np.nan

    return out