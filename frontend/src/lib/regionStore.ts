import { useEffect, useState } from 'react';

export interface RegionHub {
  id: string;
  name: string;
  role: 'cbd' | 'it' | 'industrial' | 'airport';
  lat: number;
  lon: number;
  at: [number, number];
  commute_col: string;
}

export interface RegionCamera {
  center: [number, number];
  zoom: number;
  pitch: number;
  bearing: number;
}

export interface RegionStampDuty {
  default_male_pct: number;
  female_rebate_pct: number;
  registration_pct: number;
  registration_cap_inr: number;
  rule_label: string;
}

export interface RegionStats {
  hex_count: number;
  observed_count: number;
  median_fair_sqft: number | null;
  median_rerating_3y_pct: number | null;
}

export interface RegionInfo {
  region_id: string;
  display_name: string;
  short_name: string;
  status: 'active' | 'planned';
  camera: RegionCamera;
  bbox: [number, number, number, number];
  stamp_duty: RegionStampDuty;
  hubs: RegionHub[];
  corridors: string[];
  stats: RegionStats;
}

export interface RegionsPayload {
  default_region: string;
  active_regions: string[];
  total_configured: number;
  regions: RegionInfo[];
}

const API_BASE = (
  import.meta.env.VITE_API_URL ??
  import.meta.env.VITE_API_BASE ??
  ''
).replace(/\/+$/, '');

const FALLBACK_MMR: RegionInfo = {
  region_id: 'mmr',
  display_name: 'Mumbai Metropolitan Region',
  short_name: 'MMR',
  status: 'active',
  camera: { center: [72.99, 19.17], zoom: 9.9, pitch: 52, bearing: -18 },
  bbox: [72.75, 18.88, 73.32, 19.52],
  stamp_duty: {
    default_male_pct: 7.0,
    female_rebate_pct: 1.0,
    registration_pct: 1.0,
    registration_cap_inr: 30000,
    rule_label: 'FY 2026-27 Outer-MMR Municipal Corp (7% male / 6% women)',
  },
  hubs: [
    { id: 'bkc', name: 'BKC', role: 'cbd', lat: 19.065, lon: 72.868, at: [72.868, 19.065], commute_col: 'road_tt_bkc_min' },
    { id: 'lower_parel', name: 'Lower Parel', role: 'cbd', lat: 18.998, lon: 72.831, at: [72.831, 18.998], commute_col: 'road_tt_lower_parel_min' },
    { id: 'thane_wagle', name: 'Thane Wagle', role: 'it', lat: 19.197, lon: 72.952, at: [72.952, 19.197], commute_col: 'road_tt_thane_wagle_min' },
    { id: 'airoli', name: 'Airoli IT', role: 'it', lat: 19.158, lon: 72.999, at: [72.999, 19.158], commute_col: 'road_tt_airoli_min' },
    { id: 'belapur', name: 'CBD Belapur', role: 'cbd', lat: 19.023, lon: 73.039, at: [73.039, 19.023], commute_col: 'road_tt_belapur_min' },
    { id: 'nmia', name: 'NMIA Airport', role: 'airport', lat: 18.99, lon: 73.068, at: [73.068, 18.99], commute_col: 'road_tt_nmia_min' },
  ],
  corridors: ['thane', 'navi_mumbai', 'panvel', 'kalyan_dombivli', 'mira_bhayandar', 'vasai_virar', 'bhiwandi'],
  stats: { hex_count: 209, observed_count: 128, median_fair_sqft: null, median_rerating_3y_pct: null },
};

let currentRegionId = readRegionFromUrl() || 'mmr';
let cachedRegions: RegionInfo[] = [FALLBACK_MMR];
let loadedFromApi = false;
let inflightFetch: Promise<RegionInfo[]> | null = null;

const listeners = new Set<() => void>();

function notify(): void {
  listeners.forEach((fn) => fn());
}

function readRegionFromUrl(): string | null {
  if (typeof window === 'undefined') return null;
  const hash = window.location.hash || '';
  const qIdx = hash.indexOf('?');
  if (qIdx >= 0) {
    const params = new URLSearchParams(hash.slice(qIdx + 1));
    const r = params.get('region');
    if (r) return r.trim().toLowerCase();
  }
  const searchParams = new URLSearchParams(window.location.search);
  const s = searchParams.get('region');
  return s ? s.trim().toLowerCase() : null;
}

export async function fetchRegions(force = false): Promise<RegionInfo[]> {
  if (loadedFromApi && !force) return cachedRegions;
  if (inflightFetch && !force) return inflightFetch;

  inflightFetch = fetch(`${API_BASE}/api/v1/regions`)
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json() as Promise<RegionsPayload>;
    })
    .then((payload) => {
      if (Array.isArray(payload.regions) && payload.regions.length > 0) {
        cachedRegions = payload.regions;
        loadedFromApi = true;
        // If URL selected a planned/unknown region, snap back to default active region
        const activeMatch = cachedRegions.find(
          (r) => r.region_id === currentRegionId && r.status === 'active'
        );
        if (!activeMatch) {
          currentRegionId = payload.default_region || 'mmr';
        }
        notify();
      }
      return cachedRegions;
    })
    .catch(() => cachedRegions)
    .finally(() => {
      inflightFetch = null;
    });

  return inflightFetch;
}

export function getActiveRegionId(): string {
  return currentRegionId;
}

export function setActiveRegionId(regionId: string): void {
  const clean = regionId.trim().toLowerCase();
  const target = cachedRegions.find((r) => r.region_id === clean && r.status === 'active');
  if (!target || clean === currentRegionId) return;
  currentRegionId = clean;
  notify();
}

export function useRegionState(): {
  regionId: string;
  activeRegion: RegionInfo;
  regions: RegionInfo[];
  loaded: boolean;
  setRegion: (id: string) => void;
} {
  const [, setTick] = useState(0);

  useEffect(() => {
    const onChange = () => setTick((t) => t + 1);
    listeners.add(onChange);
    void fetchRegions();
    return () => {
      listeners.delete(onChange);
    };
  }, []);

  const activeRegion =
    cachedRegions.find((r) => r.region_id === currentRegionId) ??
    cachedRegions[0] ??
    FALLBACK_MMR;

  return {
    regionId: activeRegion.region_id,
    activeRegion,
    regions: cachedRegions,
    loaded: loadedFromApi,
    setRegion: setActiveRegionId,
  };
}