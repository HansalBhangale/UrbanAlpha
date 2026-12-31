/** Typed client for UrbanAlpha Statewide Cluster Discovery API (/api/v1/discovery/*). */
import { useSyncExternalStore } from 'react';
const BASE = (import.meta.env.VITE_API_URL ?? import.meta.env.VITE_API_BASE ?? '') as string;

async function req<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) {
        detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
      }
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export type DiscoveryTier = 'all' | 'greenfield_frontier' | 'active_expansion';
export type DiscoverySort = 'rank' | 'prob' | 'catalyst' | 'area';

export interface RankingMetrics {
  n_cells: number;
  n_positives: number;
  base_rate: number;
  pr_auc: number;
  pr_auc_vs_random: number;
  roc_auc: number;
  brier_score: number;
  precision_at_50: number;
  lift_at_50: number;
  precision_at_100: number;
  lift_at_100: number;
  recall_at_200: number;
  recall_at_400: number;
}

export interface LandmarkRecovery {
  landmark: string;
  district: string;
  h3_res6: string;
  focal_oof_prob: number | null;
  ring1_peak_oof_prob: number | null;
  ring1_peak_statewide_pct: number | null;
  actual_21_25_takeoff_in_ring: boolean;
}

export interface FeatureImportanceItem {
  feature: string;
  importance_pct: number;
}

export interface DiscoverySummaryResponse {
  version: string;
  as_of: string;
  forecast_horizon: string;
  clustering_method: string;
  greenfield_built_threshold: number;
  counts: {
    clusters_total: number;
    greenfield_total: number;
    greenfield_net_new: number;
    expansion_total: number;
    expansion_net_new: number;
  };
  filters: {
    tiers: string[];
    archetypes: string[];
    districts: string[];
  };
  backtest: {
    window: string;
    validation_scheme: string;
    ensemble: string;
    mean_fold_pr_auc: number;
    mean_fold_roc_auc: number;
    catalyst_monotonicity_check: {
      min_raw_uplift_pp: number;
      max_raw_uplift_pp: number;
    };
    statewide_all: RankingMetrics;
    unmapped_districts_only: RankingMetrics;
    greenfield_frontier_only: RankingMetrics;
    blind_landmark_recovery: LandmarkRecovery[];
    feature_importance: FeatureImportanceItem[];
  };
}

export interface DiscoveredCluster {
  cluster_id: string;
  tier: 'greenfield_frontier' | 'active_expansion';
  tier_rank: number;
  name: string;
  district: string;
  districts_spanned: string[];
  archetype: string;
  peak_h3_res6: string;
  n_hexes: number;
  area_km2: number;
  mean_prob_2026_2030: number;
  max_prob_2026_2030: number;
  mean_prob_base: number;
  mean_catalyst_uplift_pp: number;
  max_catalyst_uplift_pp: number;
  mean_dw_built_2026: number;
  centroid_lat: number;
  centroid_lon: number;
  nearest_pipeline_node: string;
  dist_pipeline_km: number;
  nearest_midc_node: string;
  dist_midc_km: number;
  already_mapped_frac: number;
  peak_in_known_5_regions: boolean;
  is_net_new_cluster: boolean;
  h3_res6_cells: string[];
}

export interface DiscoveryClustersResponse {
  as_of: string;
  forecast_horizon: string;
  total_matched: number;
  returned: number;
  clusters: DiscoveredCluster[];
}

export interface DiscoveryCellDetail {
  h3_res6: string;
  district: string;
  is_peak: boolean;
  in_known_5_regions: boolean;
  lat: number | null;
  lon: number | null;
  prob_2026_2030: number | null;
  prob_2026_2030_base: number | null;
  catalyst_uplift_pp: number | null;
  archetype: string;
  developable_frac: number | null;
  slope_mean: number | null;
  dw_built_2021: number | null;
  dw_built_2026: number | null;
  dw_built_delta_23_26: number | null;
  viirs_2021: number | null;
  viirs_2026: number | null;
  dist_operational_corridor_km: number | null;
  nearest_operational_node: string;
  dist_pipeline_catalyst_km: number | null;
  nearest_pipeline_node: string;
  dist_midc_sez_km: number | null;
  nearest_midc_node: string;
  dist_urban_core_km: number | null;
  nearest_urban_core: string;
}

export interface DiscoveryHexFeatureProps {
  h3_res6: string;
  district: string;
  radar_tier: string;
  archetype: string;
  prob_2026_2030: number | null;
  prob_2026_2030_base: number | null;
  catalyst_uplift_pp: number | null;
  dw_built_2026: number | null;
  viirs_2026: number | null;
  developable_frac: number | null;
  in_known_5_regions: boolean;
  cluster_id: string | null;
  cluster_name: string | null;
  is_net_new_cluster: boolean;
}

export type DiscoveryGeoJsonResponse = GeoJSON.FeatureCollection<
  GeoJSON.Polygon,
  DiscoveryHexFeatureProps
> & {
  metadata: {
    returned_hexes: number;
    tier: string;
    clustered_only: boolean;
    net_new_only: boolean;
  };
};

export interface DiscoveryClusterDetailResponse {
  cluster: DiscoveredCluster;
  cells: DiscoveryCellDetail[];
  geojson: GeoJSON.FeatureCollection<GeoJSON.Polygon, DiscoveryCellDetail>;
}

export interface DistrictRollup {
  district: string;
  eligible_hexes: number;
  mapped_hexes: number;
  top5_mean_prob: number | null;
  max_prob: number | null;
  max_catalyst_uplift_pp: number | null;
  n_clusters: number;
  n_greenfield_clusters: number;
  n_expansion_clusters: number;
  n_net_new_clusters: number;
  top_cluster_name: string | null;
  centroid_lat: number | null;
  centroid_lon: number | null;
}

export interface DiscoveryDistrictsResponse {
  n_districts: number;
  districts: DistrictRollup[];
}

export const discoveryApi = {
  summary: () => req<DiscoverySummaryResponse>('/api/v1/discovery/summary'),

  clusters: (params: {
    tier?: DiscoveryTier;
    net_new_only?: boolean;
    archetype?: string;
    district?: string;
    sort_by?: DiscoverySort;
    limit?: number;
  }) => {
    const sp = new URLSearchParams();
    if (params.tier) sp.set('tier', params.tier);
    if (params.net_new_only) sp.set('net_new_only', 'true');
    if (params.archetype) sp.set('archetype', params.archetype);
    if (params.district) sp.set('district', params.district);
    if (params.sort_by) sp.set('sort_by', params.sort_by);
    sp.set('limit', String(params.limit ?? 150));
    return req<DiscoveryClustersResponse>(`/api/v1/discovery/clusters?${sp.toString()}`);
  },

  clusterDetail: (clusterId: string) =>
    req<DiscoveryClusterDetailResponse>(
      `/api/v1/discovery/clusters/${encodeURIComponent(clusterId)}`,
    ),

  geojson: (params: {
    tier?: DiscoveryTier;
    clustered_only?: boolean;
    net_new_only?: boolean;
    district?: string;
    limit?: number;
  }) => {
    const sp = new URLSearchParams();
    if (params.tier) sp.set('tier', params.tier);
    sp.set('clustered_only', String(params.clustered_only ?? true));
    if (params.net_new_only) sp.set('net_new_only', 'true');
    if (params.district) sp.set('district', params.district);
    sp.set('limit', String(params.limit ?? 600));
    return req<DiscoveryGeoJsonResponse>(`/api/v1/discovery/geojson?${sp.toString()}`);
  },

  districts: () => req<DiscoveryDistrictsResponse>('/api/v1/discovery/districts'),
};

export function fmtNodeCode(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/^core_/, '')
    .replace(/^prr_/, 'pune ring rd ')
    .replace(/^jne_/, 'jalna-nanded ')
    .replace(/^pne_nashik_/, 'pune-nashik ')
    .replace(/^dryport_/, 'dry port ')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase())
    .replace(/\bMidc\b/g, 'MIDC')
    .replace(/\bVamc\b/g, 'VAMC')
    .replace(/\bMpew\b/g, 'MPEW')
    .replace(/\bSez\b/g, 'SEZ')
    .replace(/\bAuric\b/g, 'AURIC')
    .replace(/\bMihan\b/g, 'MIHAN')
    .replace(/\bNh(\d+)\b/g, 'NH-$1')
    .trim();
}

export interface DiscoveryMapState {
  hexes: DiscoveryHexFeatureProps[];
  selectedClusterId: string | null;
  selectedLabel: { name: string; at: [number, number] } | null;
  inspectMode: boolean;
}

let discoveryMapState: DiscoveryMapState = {
  hexes: [],
  selectedClusterId: null,
  selectedLabel: null,
  inspectMode: false,
};
const discoveryMapSubs = new Set<() => void>();

export function setDiscoveryMapState(patch: Partial<DiscoveryMapState>) {
  discoveryMapState = { ...discoveryMapState, ...patch };
  discoveryMapSubs.forEach((fn) => fn());
}

export function resetDiscoveryMapState() {
  setDiscoveryMapState({
    hexes: [],
    selectedClusterId: null,
    selectedLabel: null,
    inspectMode: false,
  });
}

export function useDiscoveryMapState(): DiscoveryMapState {
  return useSyncExternalStore(
    (cb) => {
      discoveryMapSubs.add(cb);
      return () => discoveryMapSubs.delete(cb);
    },
    () => discoveryMapState,
  );
}