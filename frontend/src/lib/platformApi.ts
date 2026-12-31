/** Typed client for all 17 UrbanAlpha FastAPI v2.2.0 endpoints. */

const BASE = (import.meta.env.VITE_API_URL ?? import.meta.env.VITE_API_BASE ?? '') as string;

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
    } catch { /* ignore */ }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const fmtInr = (v: number | null | undefined): string =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `₹${Math.round(v).toLocaleString('en-IN')}`;

export const fmtLakh = (inrVal: number | null | undefined): string => {
  if (inrVal === null || inrVal === undefined || Number.isNaN(inrVal)) return '—';
  const l = inrVal / 100_000;
  return Math.abs(l) >= 100 ? `₹${(l / 100).toFixed(2)} Cr` : `₹${l.toFixed(1)} L`;
};

export const fmtPct = (v: number | null | undefined, digits = 1): string => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${v > 0 ? '+' : ''}${v.toFixed(digits)}%`;
};

export const fmtCorridor = (c: string | null | undefined): string =>
  (c ?? '').replace(/_/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());

export interface ScreenerRow {
  h3_id: string;
  corridor: string;
  locality_label: string;
  market_segment: 'LIQUID' | 'FRONTIER';
  lat: number;
  lon: number;
  obs_price_sqft: number | null;
  fair_q10_sqft: number;
  fair_q50_sqft: number;
  fair_q90_sqft: number;
  proj_2029_sqft: number;
  value_gap_pct: number | null;
  ooh_rerating_3y_pct: number;
  total_implied_upside_3y_pct: number | null;
  sched_commute_gain_min: number | null;
  pred_phys_boom_pctile: number | null;
  pred_new_rera_3y: number | null;
  flood_risk_index: number | null;
  flood_risk_flag: 'LOW' | 'MODERATE' | 'HIGH_FLOOD';
  extension_rate: number | null;
  liquidity_risk_score?: number | null;
  next_boom_v2_score: number;
  investable_alpha_score?: number | null;
  screening_score?: number | null;
  investment_tier: string;
}

export interface CorridorSummary {
  corridor: string;
  n_hexes: number;
  n_observed: number;
  median_obs_sqft: number | null;
  median_fair_sqft: number;
  median_proj_2029_sqft: number;
  median_value_gap_pct: number | null;
  median_ooh_rerating_3y_pct: number;
  median_boom_score: number;
  median_yield_pct: number | null;
  avg_road_commute_min: number;
  avg_sched_commute_gain_min: number;
  avg_flood_risk: number;
  avg_rera_extension_rate: number;
  pct_uplift_per_10min?: number | null;
  inr_sqft_lift?: number | null;
  p_value?: number | null;
}

export interface InfraGeoFeature {
  type: 'Feature';
  geometry: { type: 'LineString'; coordinates: [number, number][] } | { type: 'Point'; coordinates: [number, number] };
  properties: {
    project_id: string;
    project_name: string;
    mode: string;
    status: 'OPEN' | 'CATALYST_2026_2029' | 'PIPELINE_POST_2029';
    feature_type: 'corridor' | 'milestone';
    planned_open_q: string | null;
    actual_open_q: string | null;
    station_name?: string | null;
    h3_id?: string | null;
  };
}

export interface InfraGeoResponse {
  type: 'FeatureCollection';
  project_count: number;
  corridor_count: number;
  milestone_count: number;
  features: InfraGeoFeature[];
}

export interface ShapBucket {
  key: string;
  label: string;
  delta_sqft: number;
  pct_impact: number;
  direction: 'positive' | 'negative' | 'neutral';
}

export interface CatalystItem {
  project_id: string;
  project_name: string;
  mode: string;
  planned_open_q: string;
  nearest_station: string;
  distance_km: number;
  commute_saved_min: number;
  rerating_contrib_pct: number;
  rerating_if_delayed_pct: number;
}

export interface PhysicalComp {
  h3_id: string;
  locality_label: string;
  corridor: string;
  similarity_pct: number;
  distance_km: number;
  obs_price_sqft: number;
  fair_q50_sqft: number;
  ooh_rerating_3y_pct: number;
}

export interface HexExplainability {
  shap_waterfall: { base_mmr_sqft: number; fair_q50_sqft: number; buckets: ShapBucket[] };
  catalyst_attribution: {
    baseline_rerating_3y_pct: number;
    baseline_commute_gain_min: number;
    physical_only_rerating_3y_pct: number;
    infra_total_rerating_pct: number;
    catalysts: CatalystItem[];
  };
  physical_comps: PhysicalComp[];
  auto_thesis: string;
}

export interface QuarterlyPoint {
  h3_id: string;
  quarter: string;
  price_per_sqft: number | null;
  rent_per_sqft: number | null;
  cum_projects: number | null;
  active_projects: number | null;
  extension_rate: number | null;
  ndbi_mean: number | null;
  viirs_rad_mean: number | null;
  avg_hub_commute_min: number | null;
}

export interface HexDossierResponse {
  h3_id: string;
  summary: ScreenerRow & Record<string, number | string | null>;
  explainability: HexExplainability | null;
  gatv2_spatial_spillovers: {
    h3_id: string;
    neighbor_h3: string;
    neighbor_rank: number;
    attention_weight: number;
    neighbor_locality?: string;
    neighbor_corridor?: string;
  }[];
  quarterly_history: QuarterlyPoint[];
}

export interface StressTestResponse {
  h3_id: string;
  locality_label: string;
  corridor: string;
  delayed_projects: string[];
  available_opening_projects: { project_id: string; project_name: string; mode: string; planned_open_q: string }[];
  baseline: {
    fair_q50_sqft: number;
    rerating_3y_pct: number;
    proj_2029_sqft: number;
    total_implied_upside_3y_pct: number;
    sched_commute_gain_min: number;
  };
  stressed: {
    fair_q50_sqft: number;
    rerating_3y_pct: number;
    proj_2029_sqft: number;
    total_implied_upside_3y_pct: number;
    sched_commute_gain_min: number;
  };
  impact: { rerating_delta_pp: number; proj_2029_delta_sqft: number; commute_loss_min: number };
}

export interface DealCalcRequest {
  carpet_area_sqft: number;
  quoted_price_sqft?: number | null;
  buyer_type: 'male' | 'female_sole' | 'joint_mf' | 'joint_ff';
  property_status: 'ready' | 'under_construction';
  down_payment_pct: number;
  loan_interest_rate_pct: number;
  loan_tenure_years: number;
  delay_projects: string[];
}

export interface DealCalcResponse {
  h3_id: string;
  locality_label: string;
  corridor: string;
  pricing_verdict: {
    quoted_sqft: number;
    obs_market_sqft: number | null;
    fair_q10_sqft: number;
    fair_q50_sqft: number;
    fair_q90_sqft: number;
    overpay_or_discount_inr: number;
    overpay_or_discount_pct: number;
    verdict: 'STRONG_DEAL' | 'FAIR_PRICE' | 'RICH_NEGOTIATE' | 'OVERPRICED_ABOVE_CQR90';
    flood_risk_flag: string | null;
    rera_extension_rate_pct: number;
  };
  cost_breakdown_inr: {
    agreement_value: number;
    stamp_duty_pct: number;
    stamp_duty: number;
    registration_fee: number;
    gst_pct: number;
    gst: number;
    total_closing_costs: number;
    all_in_acquisition_cost: number;
  };
  financing_and_cashflow: {
    down_payment_inr: number;
    upfront_cash_needed_inr: number;
    loan_principal_inr: number;
    monthly_emi_inr: number;
    est_gross_monthly_rent_inr: number;
    est_net_monthly_rent_inr: number;
    net_monthly_outflow_inr: number;
    gross_rental_yield_pct: number;
  };
  scenarios_3y: {
    scenario: string;
    description: string;
    exit_2029_sqft: number;
    exit_property_value_inr: number;
    remaining_loan_month36_inr: number;
    net_equity_at_exit_inr: number;
    total_net_profit_levered_inr: number;
    unlevered_irr_3y_pct: number | null;
    levered_irr_3y_pct: number | null;
  }[];
  assumptions: { jurisdiction_tax_rule: string; net_rent_haircut_pct: number; exit_brokerage_pct: number };
}

export interface SearchHit {
  h3_id: string;
  locality_label: string;
  corridor: string;
  market_segment: string;
  lat: number;
  lon: number;
  obs_price_sqft: number | null;
  fair_q50_sqft: number;
  proj_2029_sqft: number;
  value_gap_pct: number | null;
  ooh_rerating_3y_pct: number;
  flood_risk_flag: string;
  investment_tier: string;
}

export interface RecommendPayload {
  region?: string;
  max_budget_lakhs: number;
  include_closing_costs_in_budget: boolean;
  min_carpet_sqft: number;
  work_hub: 'any' | 'bkc' | 'lower_parel' | 'thane_wagle' | 'airoli' | 'belapur' | 'nmia';
  max_commute_min: number;
  corridors: string[] | null;
  include_frontier: boolean;
  exclude_high_flood: boolean;
  max_rera_delay_pct: number;
  priority: 'balanced' | 'growth' | 'value' | 'livability' | 'low_risk';
  limit: number;
}

export interface RecommendResponse {
  implied_max_price_sqft: number;
  commute_metric_used: string;
  pool_checked: number;
  strict_matches: number;
  relaxed_fallback: boolean;
  note: string | null;
  recommendations: (ScreenerRow & {
    match_score: number;
    est_ticket_lakhs: number;
    hub_commute_min: number;
    rera_delay_pct: number;
    match_reasons: string[];
  })[];
}

export interface CompareResponse {
  count: number;
  h3_ids: string[];
  winner_by_metric: Record<string, string | null>;
  hexes: {
    h3_id: string;
    summary: ScreenerRow & Record<string, number | string | null>;
    explainability: HexExplainability | null;
    gatv2_spatial_spillovers: HexDossierResponse['gatv2_spatial_spillovers'];
  }[];
}

export interface BenchmarksResponse {
  phase2_tabular_avm: Record<string, number | string | null>[];
  phase4_gatv2_head_to_head: Record<string, number | string | null>[];
  phase5_causal_uplift: Record<string, number | string | null>[];
  phase5_causal_cate_by_corridor: Record<string, number | string | null>[];
  boom_stage1_physical_oos: Record<string, number | string | null>[];
  boom_v2_mitigated_4y_backtest: Record<string, number | string | null>[];
}

export interface MonitoringResponse {
  service_version: string;
  last_reloaded_utc: string;
  active_release: {
    release_id: string;
    as_of_quarter?: string;
    promoted_at_utc?: string;
    gates_passed?: Record<string, boolean>;
    metrics?: Record<string, number>;
  };
  live_snapshot_health: {
    total_hexes: number;
    observed_liquid_hexes: number;
    live_ooh_mdape_pct: number | null;
    live_cqr_cov80: number | null;
    explainability_loaded: boolean;
  };
  drift_log_recent: Record<string, number | string | boolean | null>[];
}

export interface HealthResponse {
  status: string;
  version: string;
  artifacts: Record<string, boolean>;
  hex_count: number;
}

export const platformApi = {
  health: () => req<HealthResponse>('/health'),
  infraGeo: (params?: { status?: string; mode?: string; region?: string }) => {
    const q = new URLSearchParams();
    if (params?.status) q.set('status', params.status);
    if (params?.mode) q.set('mode', params.mode);
    if (params?.region && params.region !== 'all') q.set('region', params.region);
    return req<InfraGeoResponse>(`/api/v1/infrastructure/geojson${q.toString() ? `?${q}` : ''}`);
  },
  corridors: (region?: string) => {
    const q = region && region !== 'all' ? `?region=${encodeURIComponent(region)}` : '';
    return req<{ corridors: CorridorSummary[] }>(`/api/v1/corridors/summary${q}`);
  },
  boomScreener: (p: {
    region?: string;
    segment?: string;
    corridor?: string;
    rank_by?: 'investable_alpha' | 'structural_boom';
    exclude_high_flood?: boolean;
    exclude_overpriced?: boolean;
    limit?: number;
  }) => {
    const q = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => {
      if (v !== undefined && v !== '' && v !== 'all') q.set(k, String(v));
    });
    return req<{ as_of_quarter: string; forecast_horizon: string; rank_by: string; count: number; opportunities: ScreenerRow[] }>(
      `/api/v1/screener/boom?${q}`,
    );
  },
  topValue: (p: { region?: string; corridor?: string; exclude_high_flood?: boolean; include_frontier?: boolean; limit?: number }) => {
    const q = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => {
      if (v !== undefined && v !== '' && v !== 'all') q.set(k, String(v));
    });
    return req<{ as_of_quarter: string; count: number; opportunities: ScreenerRow[] }>(`/api/v1/screener/top?${q}`);
  },
  listHexes: (p: { region?: string; corridor?: string; segment?: string; exclude_high_flood?: boolean; sort_by?: string; limit?: number }) => {
    const q = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => {
      if (v !== undefined && v !== '' && v !== 'all') q.set(k, String(v));
    });
    return req<{ count: number; items: ScreenerRow[] }>(`/api/v1/hexes?${q}`);
  },
  dossier: (h3Id: string) => req<HexDossierResponse>(`/api/v1/hex/${encodeURIComponent(h3Id)}`),
  stressTest: (h3Id: string, delayProjects: string[]) => {
    const q = delayProjects.length ? `?delay_projects=${encodeURIComponent(delayProjects.join(','))}` : '';
    return req<StressTestResponse>(`/api/v1/hex/${encodeURIComponent(h3Id)}/stress-test${q}`);
  },
  dealCalc: (h3Id: string, body: DealCalcRequest) =>
    req<DealCalcResponse>(`/api/v1/hex/${encodeURIComponent(h3Id)}/deal-calculator`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  search: (query: string, limit = 8, region?: string) => {
    const q = new URLSearchParams({ q: query, limit: String(limit) });
    if (region && region !== 'all') q.set('region', region);
    return req<{ query: string; count: number; results: SearchHit[] }>(`/api/v1/search?${q}`);
  },
  recommend: (body: RecommendPayload) =>
    req<RecommendResponse>('/api/v1/recommend', { method: 'POST', body: JSON.stringify(body) }),
  compare: (ids: string[]) => req<CompareResponse>(`/api/v1/compare?h3_ids=${encodeURIComponent(ids.join(','))}`),
  benchmarks: () => req<BenchmarksResponse>('/api/v1/benchmarks'),
  monitoring: () => req<MonitoringResponse>('/api/v1/monitoring/status'),
  reloadAdmin: (token: string) =>
    req<{ status: string; reloaded_at_utc: string; active_release_id: string; hex_count: number }>(
      '/api/v1/admin/reload',
      { method: 'POST', headers: { 'X-Admin-Token': token } },
    ),
};