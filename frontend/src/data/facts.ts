/** Every number here is copied from the UrbanAlpha README (v2.2.0). Edit here, nowhere else. */

export const STATS = [
  { value: 209, label: 'spatial hexagons' },
  { value: 32, label: 'quarters, 2019–2026' },
  { value: 14, label: 'infrastructure projects' },
  { value: 61, label: 'project milestones' },
] as const;

export interface Corridor {
  name: string;
  ask: number;
  fair: number;
  rerate: number;
  commuteGain: number;
  lat: number;
  lng: number;
}

/** Live 2026Q3 corridor medians. lat/lng are approximate town centres for labels only. */
export const CORRIDORS: Corridor[] = [
  { name: 'Bhiwandi', ask: 7979, fair: 8800, rerate: 18.15, commuteGain: 7.54, lat: 19.29, lng: 73.07 },
  { name: 'Kalyan–Dombivli', ask: 8200, fair: 8221, rerate: 16.2, commuteGain: 5.57, lat: 19.225, lng: 73.135 },
  { name: 'Mira–Bhayandar', ask: 12588, fair: 12106, rerate: 13.23, commuteGain: 6.42, lat: 19.29, lng: 72.865 },
  { name: 'Thane', ask: 17168, fair: 15975, rerate: 9.1, commuteGain: 9.49, lat: 19.215, lng: 72.975 },
  { name: 'Vasai–Virar', ask: 8025, fair: 8011, rerate: 4.13, commuteGain: 1.5, lat: 19.41, lng: 72.84 },
  { name: 'Navi Mumbai', ask: 16477, fair: 14932, rerate: 3.47, commuteGain: 5.47, lat: 19.055, lng: 73.02 },
  { name: 'Panvel', ask: 9745, fair: 9102, rerate: 2.31, commuteGain: 2.43, lat: 18.99, lng: 73.115 },
];

export const HUBS: { name: string; at: [number, number] }[] = [
  { name: 'BKC', at: [72.865, 19.067] },
  { name: 'Lower Parel', at: [72.83, 18.995] },
  { name: 'Thane Wagle', at: [72.95, 19.19] },
  { name: 'Airoli IT', at: [72.998, 19.158] },
  { name: 'CBD Belapur', at: [73.039, 19.018] },
  { name: 'NMIA', at: [73.07, 18.99] },
];

export type Mode = 'Metro' | 'Expressway' | 'Sea link' | 'Airport';

export interface Project {
  id: string;
  name: string;
  mode: Mode;
  planned: string; // planned opening quarter, not an observed opening
  year: number;
  /** Schematic alignment: approximate, for illustration. Not survey geometry. */
  path: [number, number][];
}

export const PROJECTS: Project[] = [
  { id: 'NM_METRO_L1', name: 'Navi Mumbai Metro L1', mode: 'Metro', planned: '2022 Q4', year: 2022, path: [[73.039, 19.018], [73.066, 19.047], [73.082, 19.068]] },
  { id: 'ATAL_SETU_MTHL', name: 'Atal Setu (MTHL)', mode: 'Sea link', planned: '2023 Q4', year: 2023, path: [[72.858, 18.999], [72.94, 18.975], [73.005, 18.96]] },
  { id: 'NMIA_AIRPORT', name: 'Navi Mumbai Airport', mode: 'Airport', planned: '2025 Q2', year: 2025, path: [[73.055, 18.985], [73.085, 18.995]] },
  { id: 'METRO_L9_P1', name: 'Metro Line 9, phase 1', mode: 'Metro', planned: '2025 Q4', year: 2025, path: [[72.868, 19.255], [72.87, 19.28]] },
  { id: 'METRO_L4_4A', name: 'Metro Lines 4 and 4A', mode: 'Metro', planned: '2026 Q4', year: 2026, path: [[72.9, 19.08], [72.955, 19.17], [72.975, 19.22], [72.965, 19.265]] },
  { id: 'METRO_L9_P2', name: 'Metro Line 9, phase 2', mode: 'Metro', planned: '2026 Q4', year: 2026, path: [[72.87, 19.28], [72.85, 19.3]] },
  { id: 'ULWE_COASTAL_ROAD', name: 'Ulwe Coastal Road', mode: 'Expressway', planned: '2027 Q2', year: 2027, path: [[73.005, 18.96], [73.035, 18.975], [73.06, 18.99]] },
  { id: 'AIROLI_KATAI_FWY', name: 'Airoli–Katai freeway', mode: 'Expressway', planned: '2027 Q4', year: 2027, path: [[72.998, 19.158], [73.03, 19.165], [73.085, 19.175]] },
  { id: 'METRO_L5_P1', name: 'Metro Line 5, phase 1', mode: 'Metro', planned: '2028 Q4', year: 2028, path: [[72.978, 19.205], [73.02, 19.25], [73.065, 19.29]] },
  { id: 'THANE_BORIVALI_TUNNEL', name: 'Thane–Borivali tunnel', mode: 'Expressway', planned: '2028 Q4', year: 2028, path: [[72.96, 19.23], [72.91, 19.232], [72.862, 19.228]] },
  { id: 'KHARGHAR_TURBHE_LINK', name: 'Kharghar–Turbhe link', mode: 'Expressway', planned: '2028 Q4', year: 2028, path: [[73.065, 19.045], [73.045, 19.06], [73.02, 19.075]] },
  { id: 'METRO_L5_P2', name: 'Metro Line 5, phase 2', mode: 'Metro', planned: 'after 2029 Q3', year: 2030, path: [[73.065, 19.29], [73.1, 19.265], [73.128, 19.243]] },
  { id: 'METRO_L12', name: 'Metro Line 12', mode: 'Metro', planned: 'after 2029 Q3', year: 2030, path: [[73.128, 19.243], [73.095, 19.18], [73.09, 19.07]] },
  { id: 'METRO_L13', name: 'Metro Line 13', mode: 'Metro', planned: 'after 2029 Q3', year: 2030, path: [[72.85, 19.3], [72.84, 19.37], [72.812, 19.455]] },
];

export const BENCH = {
  spatial: {
    tab: 'Unseen hexagon, today',
    note: 'Spatial out-of-hex, 2026Q3, n=128. Prices a neighbourhood the model never trained on; coverage is cross-conformal out-of-sample.',
    metrics: [
      { label: 'Median error (MdAPE)', value: 10.42, digits: 2, suffix: '%', fill: 0.1042 },
      { label: 'R²', value: 0.8335, digits: 3, suffix: '', fill: 0.8335 },
      { label: 'Spearman', value: 0.9042, digits: 3, suffix: '', fill: 0.9042 },
      { label: 'Coverage of 80% band', value: 81.25, digits: 1, suffix: '%', fill: 0.8125 },
    ],
  },
  temporal: {
    tab: 'Forward in time',
    note: 'Strict temporal out-of-sample, trained to 2024Q2 and tested on 2026Q3 from a portal it had not seen.',
    metrics: [
      { label: 'Median error (MdAPE)', value: 10.56, digits: 2, suffix: '%', fill: 0.1056 },
      { label: 'R²', value: 0.7407, digits: 3, suffix: '', fill: 0.7407 },
      { label: 'Spearman', value: 0.9052, digits: 3, suffix: '', fill: 0.9052 },
      { label: 'Coverage of 80% band', value: 85.16, digits: 1, suffix: '%', fill: 0.8516 },
    ],
  },
  backtest: {
    tab: 'Blind 4-year backtest',
    note: 'Frozen at 2022Q3, checked at 2026Q3. Boom precision is Stage 1 B4 8Q OOS; price figures use 59 exact-hex pairs from one market cycle of asking prices. Not a promise of returns.',
    metrics: [
      { label: 'Physical boom, top-20 precision', value: 56.2, digits: 1, suffix: '%', fill: 0.562 },
      { label: 'Price re-rating, partial correlation', value: 0.3645, digits: 3, suffix: '', fill: 0.3645 },
      { label: 'Top-ranked beating the median', value: 79, digits: 0, suffix: '%', fill: 0.79 },
      { label: 'Top minus bottom quartile', value: 23.6, digits: 1, suffix: ' pp', fill: 0.236 },
    ],
  },
  causal: {
    tab: 'Causal estimates',
    note: 'Phase 5 orthogonal DML, hex-clustered. Under-construction uplift is not statistically distinguishable from zero.',
    metrics: [
      { label: '10 minutes off the commute (p<0.0001)', value: 6.63, digits: 2, suffix: '%', fill: 0.54 },
      { label: 'Open project within 3 km (p=0.021)', value: 12.26, digits: 2, suffix: '%', fill: 1 },
      { label: 'Under construction within 4 km (p=0.380)', value: 4.3, digits: 2, suffix: '%', fill: 0.35 },
    ],
  },
} as const;

export const TIERS = [
  { name: 'Unpriced frontier', n: 81 },
  { name: 'High-risk caution', n: 42 },
  { name: 'Fairly valued, hold', n: 34 },
  { name: 'High-conviction boom and value', n: 23 },
  { name: 'Rich or overpriced', n: 19 },
  { name: 'Undervalued', n: 10 },
];
