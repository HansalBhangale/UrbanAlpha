import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useState } from 'react';
import { Count, Split } from '../components/ui';
import {
  fmtCorridor,
  fmtInr,
  fmtPct,
  platformApi,
  type CorridorSummary,
  type ScreenerRow,
} from '../lib/platformApi';
import { EASE, SPRING, reducedMotion, setStage, type Scene } from '../lib/motion';
import { navigate, setMapFocus, toggleCompare, useCompareIds } from '../lib/router';
import { useRegionState } from '../lib/regionStore';

type Mode = 'boom_alpha' | 'boom_structural' | 'value_gap' | 'frontier' | 'all';

const MODES: { id: Mode; label: string; scene: Scene; note: string }[] = [
  { id: 'boom_alpha', label: 'Investable alpha', scene: 'growth', note: 'Liquid markets ranked by risk-weighted net 3-year upside (entry gap + 2029 re-rating).' },
  { id: 'boom_structural', label: 'Structural boom', scene: 'growth', note: 'Price-blind 2026–2029 Out-of-Hex Trees re-rating and build-out score.' },
  { id: 'value_gap', label: 'Value gap today', scene: 'fair', note: 'Observed asking rates trading furthest below E3 intrinsic fair value.' },
  { id: 'frontier', label: 'Frontier discovery', scene: 'growth', note: 'Unpriced outer-MMR zones scored purely from satellite, road and infra catalysts.' },
  { id: 'all', label: 'All region hexes', scene: 'fair', note: 'Full MMR H3 inventory sorted by structural boom score.' },
];

export function ScreenerPage() {
  const { regionId, activeRegion } = useRegionState();
  const corridorOpts = ['all', ...activeRegion.corridors];
  const [mode, setMode] = useState<Mode>('boom_alpha');
  const [corridor, setCorridor] = useState('all');
  const [excludeFlood, setExcludeFlood] = useState(true);
  const [excludeOverpriced, setExcludeOverpriced] = useState(true);
  const [rows, setRows] = useState<ScreenerRow[]>([]);
  const [corridors, setCorridors] = useState<CorridorSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const compareIds = useCompareIds();

  const activeMode = MODES.find((m) => m.id === mode)!;

  useEffect(() => {
    setCorridor('all');
  }, [regionId]);

  useEffect(() => {
    setStage({ scene: activeMode.scene, project: null });
    setMapFocus({ clickOpensDossier: true, focusCenter: null, focusZoom: null, hubTarget: null });
    return () => setMapFocus({ highlightIds: [], clickOpensDossier: false });
  }, [activeMode.scene]);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErr(null);

    const load = async () => {
      try {
        let next: ScreenerRow[] = [];
        if (mode === 'boom_alpha') {
          const r = await platformApi.boomScreener({
            region: regionId,
            segment: 'LIQUID',
            corridor,
            rank_by: 'investable_alpha',
            exclude_high_flood: excludeFlood,
            exclude_overpriced: excludeOverpriced,
            limit: 30,
          });
          next = r.opportunities;
        } else if (mode === 'boom_structural') {
          const r = await platformApi.boomScreener({
            region: regionId,
            segment: 'LIQUID',
            corridor,
            rank_by: 'structural_boom',
            exclude_high_flood: excludeFlood,
            exclude_overpriced: excludeOverpriced,
            limit: 30,
          });
          next = r.opportunities;
        } else if (mode === 'value_gap') {
          const r = await platformApi.topValue({
            region: regionId,
            corridor,
            exclude_high_flood: excludeFlood,
            include_frontier: false,
            limit: 30,
          });
          next = r.opportunities;
        } else if (mode === 'frontier') {
          const r = await platformApi.boomScreener({
            region: regionId,
            segment: 'FRONTIER',
            corridor,
            rank_by: 'structural_boom',
            exclude_high_flood: excludeFlood,
            exclude_overpriced: false,
            limit: 30,
          });
          next = r.opportunities;
        } else {
          const r = await platformApi.listHexes({
            region: regionId,
            corridor,
            exclude_high_flood: excludeFlood,
            sort_by: 'next_boom_v2_score',
            limit: 250,
          });
          next = r.items;
        }
        if (!alive) return;
        setRows(next);
        setMapFocus({ highlightIds: next.slice(0, 12).map((x) => x.h3_id) });
      } catch (e) {
        if (alive) setErr(e instanceof Error ? e.message : 'API unavailable');
      } finally {
        if (alive) setLoading(false);
      }
    };
    load();
    return () => { alive = false; };
  }, [mode, corridor, excludeFlood, excludeOverpriced, attempt, regionId]);

  useEffect(() => {
    platformApi.corridors(regionId).then((r) => setCorridors(r.corridors)).catch(() => undefined);
  }, [regionId]);

  return (
    <div className="page">
      {/* Map-backed header stage */}
      <section className="pagehero onmap">
        <div className="panel pagehero__card">
          <p className="eyebrow num">LIVE SCREENER · 2026Q3 → 2029Q3</p>
          <Split as="h1" text="Rank every micro-market." />
          <p className="lede">{activeMode.note}</p>
          <div className="tabs" role="tablist" aria-label="Screener lens">
            {MODES.map((m) => (
              <button key={m.id} role="tab" aria-selected={mode === m.id} onClick={() => setMode(m.id)}>
                {mode === m.id && <motion.i layoutId="scr-mode" transition={SPRING} />}
                <span>{m.label}</span>
              </button>
            ))}
          </div>
          <p className="source">Click any hexagon on the map or row below to open its SHAP dossier, stress-test and deal calculator.</p>
        </div>
      </section>

      {/* Ranked Table with M18 Rank Reorder Cascade & M19 Dual Upside Split-Bar */}
      <section className="solid" data-scene="off">
        <div className="toolbar">
          <div className="chips" role="group" aria-label="Filter corridor">
            {corridorOpts.map((c) => (
              <button key={c} aria-pressed={corridor === c} onClick={() => setCorridor(c)}>
                {corridor === c && <motion.i layoutId="scr-corr" transition={SPRING} />}
                <span>{c === 'all' ? 'All corridors' : fmtCorridor(c)}</span>
              </button>
            ))}
          </div>
          <div className="toggles">
            <label className="check">
              <input type="checkbox" checked={excludeFlood} onChange={(e) => setExcludeFlood(e.target.checked)} />
              <span>Exclude HIGH_FLOOD</span>
            </label>
            {(mode === 'boom_alpha' || mode === 'boom_structural') && (
              <label className="check">
                <input type="checkbox" checked={excludeOverpriced} onChange={(e) => setExcludeOverpriced(e.target.checked)} />
                <span>Exclude negative 3Y upside</span>
              </label>
            )}
          </div>
        </div>

        {err && (
          <p className="empty">
            Screener unavailable ({err}). Start FastAPI on port 8000 to view live ranks.{' '}
            <button type="button" className="link" onClick={() => setAttempt((a) => a + 1)}>Retry</button>
          </p>
        )}
        {!err && loading && <p className="empty">Ranking hexagons…</p>}
        {!err && !loading && !rows.length && <p className="empty">No hexagons matched these filters.</p>}

        {!err && rows.length > 0 && (
          <div className="ranklist" role="table" aria-label="Ranked MMR micro-markets">
            <div className="rankrow rankrow--head" role="row">
              <span>#</span>
              <span>Locality & corridor</span>
              <span>Ask</span>
              <span>Fair q50</span>
              <span>2029 est.</span>
              <span>Entry gap + 3Y re-rating</span>
              <span>Risk</span>
              <span>Actions</span>
            </div>
            <AnimatePresence initial={false}>
              {rows.map((r, idx) => {
                const inCmp = compareIds.includes(r.h3_id);
                const gapW = Math.min(48, Math.max(0, (r.value_gap_pct ?? 0) * 1.1));
                const overW = Math.min(48, Math.max(0, -(r.value_gap_pct ?? 0) * 1.1));
                const rerateW = Math.min(52, Math.max(0, r.ooh_rerating_3y_pct * 1.1));
                return (
                  <motion.div
                    key={r.h3_id}
                    layout
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -8 }}
                    transition={SPRING}
                    className="rankrow"
                    role="row"
                    onMouseEnter={() => setMapFocus({ highlightIds: [r.h3_id], focusCenter: [r.lon, r.lat], focusZoom: 11.1 })}
                  >
                    <span className="num rankrow__idx">{String(idx + 1).padStart(2, '0')}</span>
                    <div className="rankrow__loc">
                      <button className="rankrow__title" onClick={() => navigate(`/dossier/${r.h3_id}`)}>
                        {r.locality_label}
                      </button>
                      <small className="num">{fmtCorridor(r.corridor)} · {r.market_segment}</small>
                    </div>
                    <span className="num">{fmtInr(r.obs_price_sqft)}</span>
                    <span className="num">{fmtInr(r.fair_q50_sqft)}</span>
                    <span className="num">{fmtInr(r.proj_2029_sqft)}</span>
                    {/* M19 · Dual Upside Split-Bar */}
                    <div className="splitbar">
                      <div className="splitbar__track">
                        {gapW > 0 && (
                          <motion.span
                            className="splitbar__jade"
                            initial={{ scaleX: 0 }}
                            animate={{ scaleX: 1 }}
                            transition={{ duration: 0.65, ease: EASE.css }}
                            style={{ width: `${gapW}%` }}
                          />
                        )}
                        {overW > 0 && (
                          <motion.span
                            className="splitbar__vermilion"
                            initial={{ scaleX: 0 }}
                            animate={{ scaleX: 1 }}
                            transition={{ duration: 0.65, ease: EASE.css }}
                            style={{ width: `${overW}%` }}
                          />
                        )}
                        <motion.span
                          className="splitbar__marigold"
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 1 }}
                          transition={{ duration: 0.8, delay: 0.08, ease: EASE.css }}
                          style={{ width: `${rerateW}%` }}
                        />
                      </div>
                      <small className="num">
                        Gap {fmtPct(r.value_gap_pct)} · 3Y {fmtPct(r.ooh_rerating_3y_pct)}
                        {r.investable_alpha_score !== undefined && r.investable_alpha_score !== null
                          ? ` · α ${r.investable_alpha_score.toFixed(1)}`
                          : ''}
                      </small>
                    </div>
                    <span className={`tag tag--${r.flood_risk_flag.toLowerCase()} num`}>{r.flood_risk_flag}</span>
                    <div className="rankrow__act">
                      <button className="btn btn--sm" onClick={() => navigate(`/dossier/${r.h3_id}`)}>Dossier</button>
                      <button
                        className={`btn btn--sm ${inCmp ? '' : 'btn--ghost'}`}
                        onClick={() => toggleCompare(r.h3_id)}
                        aria-pressed={inCmp}
                      >
                        {inCmp ? 'Added' : '+ Compare'}
                      </button>
                    </div>
                  </motion.div>
                );
              })}
            </AnimatePresence>
          </div>
        )}
        <p className="source">
          Source: Live FastAPI screener (`E3` Fair Value + Boom v2.2 OOH Trees). Jade = asking below fair value; vermilion = asking above fair value; marigold = modelled 2026–2029 re-rating. Model estimates, not return guarantees.
        </p>
      </section>

      {/* Corridor Summary Matrix on Paper */}
      <section className="solid paper" data-scene="off">
        <Split text="Seven corridors at a glance." />
        <p className="lede">Median asking rates, intrinsic fair values, modelled 3-year re-rating and DML causal commute sensitivity per corridor.</p>
        <div className="corridgrid">
          {corridors.map((c) => (
            <motion.article
              key={c.corridor}
              className="corridcard"
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.4 }}
              transition={SPRING}
            >
              <header>
                <h3>{fmtCorridor(c.corridor)}</h3>
                <span className="num">{c.n_observed}/{c.n_hexes} liquid</span>
              </header>
              <dl className="corridcard__dl">
                <div><dt>Median ask</dt><dd className="num">{fmtInr(c.median_obs_sqft)}</dd></div>
                <div><dt>Median fair</dt><dd className="num">{fmtInr(c.median_fair_sqft)}</dd></div>
                <div><dt>3Y re-rating</dt><dd><Count to={c.median_ooh_rerating_3y_pct} digits={1} prefix="+" suffix="%" /></dd></div>
                <div><dt>Commute gain</dt><dd className="num">{c.avg_sched_commute_gain_min.toFixed(1)} min</dd></div>
                <div><dt>Gross yield</dt><dd className="num">{c.median_yield_pct !== null ? `${c.median_yield_pct.toFixed(2)}%` : '—'}</dd></div>
                <div><dt>DML / -10 min</dt><dd className="num">{c.pct_uplift_per_10min != null ? fmtPct(c.pct_uplift_per_10min) : '—'}</dd></div>
              </dl>
              <button
                className="link num"
                onClick={() => {
                  setCorridor(c.corridor);
                  window.scrollTo({ top: 480, behavior: reducedMotion() ? 'auto' : 'smooth' });
                }}
              >
                Filter screener to {fmtCorridor(c.corridor)} →
              </button>
            </motion.article>
          ))}
        </div>
        <p className="source">Source: GET /api/v1/corridors/summary + Phase 5 Hex-Clustered DML corridor CATE.</p>
      </section>
    </div>
  );
}