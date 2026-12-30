import { useEffect, useState } from 'react';
import { cellToLatLng, gridDisk, latLngToCell } from 'h3-js';
import { CORRIDORS } from '../data/facts';

export interface Hex {
  h3_id: string;
  center: [number, number];
  corridor: string;
  label: string;
  obs: number | null;
  q10: number | null;
  q50: number | null;
  q90: number | null;
  gap: number | null; // percent
  rerate: number | null; // percent
  proj: number | null;
  flood: number | null;
  liquidity: number | null;
  supply: number | null;
  delay: number | null;
  tier: string | null;
}

/** live = FastAPI rows. snapshot = schematic cells painted with README corridor medians. */
export interface Dataset {
  status: 'loading' | 'live' | 'snapshot';
  hexes: Hex[];
  error?: string;
}

type Row = Record<string, unknown>;
const BASE: string = import.meta.env.VITE_API_URL ?? import.meta.env.VITE_API_BASE ?? '';

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);

async function getJson(path: string): Promise<unknown> {
  const res = await fetch(BASE + path, { signal: AbortSignal.timeout(8000) });
  if (!res.ok) throw new Error(`${path} returned ${res.status}`);
  return res.json();
}

/** The list envelope key is not documented, so accept an array or the first array property. */
function rowsOf(body: unknown): Row[] {
  if (Array.isArray(body)) return body as Row[];
  const found = Object.values((body ?? {}) as Row).find(Array.isArray);
  return (found as Row[] | undefined) ?? [];
}

function toHex(r: Row): Hex | null {
  const id = str(r.h3_id);
  if (!id) return null;
  const [lat, lng] = cellToLatLng(id);
  return {
    h3_id: id,
    center: [lng, lat],
    corridor: str(r.corridor) ?? 'MMR',
    label: str(r.locality_label) ?? str(r.corridor) ?? id,
    obs: num(r.obs_price_sqft),
    q10: num(r.fair_q10_sqft),
    q50: num(r.fair_q50_sqft),
    q90: num(r.fair_q90_sqft),
    gap: num(r.value_gap_pct),
    rerate: num(r.ooh_rerating_3y_pct),
    proj: num(r.proj_2029_sqft),
    flood: num(r.flood_risk_index),
    liquidity: num(r.liquidity_risk_score),
    supply: num(r.supply_pressure_index),
    delay: num(r.extension_rate),
    tier: str(r.investment_tier),
  };
}

/** Schematic grid around corridor towns. Used only when the API is unreachable. */
function snapshotHexes(): Hex[] {
  const seen = new Set<string>();
  return CORRIDORS.flatMap((c) =>
    gridDisk(latLngToCell(c.lat, c.lng, 7), 3)
      .filter((id) => !seen.has(id) && seen.add(id))
      .map((id) => {
        const [lat, lng] = cellToLatLng(id);
        return {
          h3_id: id, center: [lng, lat] as [number, number], corridor: c.name, label: c.name,
          obs: c.ask, q10: null, q50: c.fair, q90: null,
          gap: (c.fair / c.ask - 1) * 100, rerate: c.rerate,
          proj: Math.round(c.fair * (1 + c.rerate / 100)),
          flood: null, liquidity: null, supply: null, delay: null, tier: null,
        };
      }),
  );
}

let cache: Promise<Dataset> | null = null;

async function load(): Promise<Dataset> {
  try {
    const [geo, list] = await Promise.all([
      getJson('/api/v1/hexes/geojson'),
      getJson('/api/v1/hexes?limit=209').catch(() => []),
    ]);
    const merged = new Map<string, Row>();
    for (const f of (geo as { features?: { properties?: Row }[] }).features ?? []) {
      const p = f.properties ?? {};
      const id = str(p.h3_id);
      if (id) merged.set(id, p);
    }
    for (const r of rowsOf(list)) {
      const id = str(r.h3_id);
      if (id) merged.set(id, { ...merged.get(id), ...r });
    }
    const hexes = [...merged.values()].map(toHex).filter((h): h is Hex => h !== null);
    if (!hexes.length) throw new Error('The API returned no hexagons');
    return { status: 'live', hexes };
  } catch (e) {
    return { status: 'snapshot', hexes: snapshotHexes(), error: e instanceof Error ? e.message : String(e) };
  }
}

export function useDataset(): Dataset & { retry: () => void } {
  const [data, setData] = useState<Dataset>({ status: 'loading', hexes: [] });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let alive = true;
    cache ??= load();
    void cache.then((d) => alive && setData(d));
    return () => { alive = false; };
  }, [attempt]);
  return {
    ...data,
    retry: () => { cache = null; setData({ status: 'loading', hexes: [] }); setAttempt((a) => a + 1); },
  };
}

/** Top GATv2 spillover neighbours from the dossier endpoint. */
export async function fetchSpillovers(id: string): Promise<string[]> {
  const body = (await getJson(`/api/v1/hex/${id}`)) as Row;
  const rows = Array.isArray(body.gatv2_spatial_spillovers) ? (body.gatv2_spatial_spillovers as Row[]) : [];
  return rows
    .map((r) => Object.values(r).find((v): v is string => typeof v === 'string' && /^8[0-9a-f]{14}$/.test(v) && v !== id))
    .filter((v): v is string => Boolean(v));
}

export const inr = (v: number | null) => (v === null ? '—' : `₹${Math.round(v).toLocaleString('en-IN')}`);
export const pct = (v: number | null) => (v === null ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(1)}%`);
