import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useState } from 'react';
import { Split } from '../components/ui';
import {
  fmtCorridor,
  fmtInr,
  fmtPct,
  platformApi,
  type CompareResponse,
  type SearchHit,
} from '../lib/platformApi';
import { EASE, SPRING, setStage } from '../lib/motion';
import { navigate, setCompareIds, setMapFocus, toggleCompare, useCompareIds } from '../lib/router';

type RowSpec = {
  label: string;
  winKey?: string;
  read: (h: CompareResponse['hexes'][number]) => string;
};

const COMPARE_ROWS: RowSpec[] = [
  { label: 'Observed ask', winKey: 'lowest_ask_sqft', read: (h) => fmtInr(h.summary.obs_price_sqft) },
  { label: 'E3 fair q50', read: (h) => fmtInr(h.summary.fair_q50_sqft) },
  { label: '80% CQR band', read: (h) => `${fmtInr(h.summary.fair_q10_sqft)}–${fmtInr(h.summary.fair_q90_sqft)}` },
  { label: 'Value gap today', winKey: 'highest_value_gap_pct', read: (h) => fmtPct(h.summary.value_gap_pct) },
  { label: '2029 estimate', read: (h) => fmtInr(h.summary.proj_2029_sqft) },
  { label: '3Y OOH re-rating', winKey: 'highest_rerating_3y_pct', read: (h) => fmtPct(h.summary.ooh_rerating_3y_pct) },
  { label: 'Implied 3Y upside', winKey: 'highest_implied_upside_3y_pct', read: (h) => fmtPct(h.summary.total_implied_upside_3y_pct) },
  { label: 'Avg road commute', winKey: 'fastest_road_commute', read: (h) => typeof h.summary.road_avg_hub_min === 'number' ? `${h.summary.road_avg_hub_min.toFixed(1)} min` : '—' },
  { label: 'Sched. commute gain', read: (h) => typeof h.summary.sched_commute_gain_min === 'number' ? `−${h.summary.sched_commute_gain_min.toFixed(1)} min` : '—' },
  { label: 'Flood risk index', winKey: 'lowest_flood_risk', read: (h) => typeof h.summary.flood_risk_index === 'number' ? `${h.summary.flood_risk_index.toFixed(2)} (${h.summary.flood_risk_flag})` : '—' },
  { label: 'MahaRERA delay rate', read: (h) => typeof h.summary.extension_rate === 'number' ? `${(h.summary.extension_rate * 100).toFixed(0)}%` : '—' },
  { label: 'Investment tier', read: (h) => h.summary.investment_tier },
];

export function ComparePage() {
  const compareIds = useCompareIds();
  const [data, setData] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [seeded, setSeeded] = useState(false);

  // Add-locality search bar
  const [q, setQ] = useState('');
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [searchErr, setSearchErr] = useState<string | null>(null);

  useEffect(() => {
    setStage({ scene: 'fair', project: null });
    return () => setMapFocus({ highlightIds: [], focusCenter: null, focusZoom: null, clickOpensDossier: false });
  }, []);

  // Auto-seed top 3 investable markets on first visit if tray has < 2 hexes
  useEffect(() => {
    if (compareIds.length >= 2 || seeded) return;
    setSeeded(true);
    platformApi.boomScreener({ segment: 'LIQUID', limit: 3 })
      .then((r) => {
        const ids = r.opportunities.map((o) => o.h3_id);
        if (ids.length >= 2) setCompareIds(ids);
      })
      .catch(() => undefined);
  }, [compareIds.length, seeded]);

  // Fetch GET /api/v1/compare whenever 2-5 IDs are active
  useEffect(() => {
    if (compareIds.length < 2) {
      setData(null);
      setMapFocus({ highlightIds: compareIds });
      return;
    }
    let alive = true;
    setLoading(true);
    setErr(null);
    platformApi.compare(compareIds)
      .then((res) => {
        if (!alive) return;
        setData(res);
        setMapFocus({ highlightIds: res.h3_ids, clickOpensDossier: true });
      })
      .catch((e) => alive && setErr(e instanceof Error ? e.message : 'Compare failed'))
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, [compareIds, attempt]);

  // Autocomplete search for adding hexes (up to 5)
  useEffect(() => {
    if (q.trim().length < 2) { setHits([]); setSearchErr(null); return; }
    let alive = true;
    const t = window.setTimeout(() => {
      platformApi.search(q.trim(), 6)
        .then((r) => {
          if (!alive) return;
          setHits(r.results.filter((h) => !compareIds.includes(h.h3_id)));
          setSearchErr(null);
        })
        .catch((e) => {
          if (!alive) return;
          setHits([]);
          setSearchErr(e instanceof Error ? e.message : 'Search unavailable');
        });
    }, 150);
    return () => { alive = false; clearTimeout(t); };
  }, [q, compareIds]);

  const addHex = (id: string) => {
    if (compareIds.length >= 5 || compareIds.includes(id)) return;
    setCompareIds([...compareIds, id]);
    setQ('');
    setHits([]);
  };

  return (
    <div className="page">
      {/* Map-backed Compare Header */}
      <section className="pagehero onmap">
        <div className="panel pagehero__card pagehero__card--wide">
          <p className="eyebrow num">SIDE-BY-SIDE COMPARE · 2 TO 5 MICRO-MARKETS</p>
          <Split as="h1" text="Put shortlisted neighbourhoods head to head." />
          <p className="lede">
            Compare asking prices, E3 fair-value bands, 2029 projections, road commutes, risk indices and SHAP drivers in one aligned grid.
          </p>

          <div className="cmpbar">
            <div className="cmpbar__pills">
              {compareIds.map((id) => {
                const match = data?.hexes.find((h) => h.h3_id === id);
                return (
                  <motion.span key={id} layout className="cmppill num">
                    {match ? match.summary.locality_label : id}
                    <button type="button" aria-label={`Remove ${id}`} onClick={() => toggleCompare(id)}>×</button>
                  </motion.span>
                );
              })}
            </div>

            {compareIds.length < 5 && (
              <div className="cmpsearch">
                <input
                  type="search"
                  placeholder="Add locality to compare (max 5)…"
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                />
                <AnimatePresence>
                  {hits.length > 0 && (
                    <motion.ul
                      className="navsearch__list"
                      initial={{ opacity: 0, y: -6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -6 }}
                    >
                      {hits.map((h) => (
                        <li key={h.h3_id}>
                          <button type="button" onClick={() => addHex(h.h3_id)} onMouseDown={(e) => e.preventDefault()}>
                            <span>{h.locality_label}<small>{fmtCorridor(h.corridor)}</small></span>
                            <b className="num">{fmtInr(h.fair_q50_sqft)}</b>
                          </button>
                        </li>
                      ))}
                    </motion.ul>
                  )}
                </AnimatePresence>
                {searchErr && <p className="source">Search error: {searchErr}</p>}
              </div>
            )}
          </div>
          <p className="source">Highlighted cells on the map correspond to your active shortlist.</p>
        </div>
      </section>

      {/* M25 · Aligned Comparison Matrix + Winner Beacon (Ink) */}
      <section className="solid" data-scene="off">
        {err && (
          <p className="empty">
            Compare error: {err}.{' '}
            <button type="button" className="link" onClick={() => setAttempt((a) => a + 1)}>Retry</button>
          </p>
        )}
        {!err && compareIds.length < 2 && (
          <p className="empty">Select at least two hexagons from the search box above or the Screener to compare them.</p>
        )}
        {!err && loading && <p className="empty num">Aligning dossiers…</p>}

        {data && data.hexes.length >= 2 && (
          <>
            <div className="cmptable-wrap">
              <div
                className="cmptable"
                style={{ gridTemplateColumns: `13rem repeat(${data.hexes.length}, minmax(11rem, 1fr))` }}
              >
                {/* Header row */}
                <div className="cmpcell cmpcell--head">Metric</div>
                {data.hexes.map((h) => (
                  <div className="cmpcell cmpcell--head" key={h.h3_id}>
                    <button className="rankrow__title" onClick={() => navigate(`/dossier/${h.h3_id}`)}>
                      {h.summary.locality_label}
                    </button>
                    <small className="num">{fmtCorridor(h.summary.corridor)} · {h.summary.market_segment}</small>
                  </div>
                ))}

                {/* Metric rows with M25 Winner Beacon */}
                {COMPARE_ROWS.map((row) => {
                  const winnerId = row.winKey ? data.winner_by_metric[row.winKey] : null;
                  return (
                    <div className="cmprow" key={row.label} style={{ display: 'contents' }}>
                      <div className="cmpcell cmpcell--label">{row.label}</div>
                      {data.hexes.map((h) => {
                        const isWin = winnerId !== null && winnerId === h.h3_id;
                        return (
                          <div className={`cmpcell num ${isWin ? 'cmpcell--win' : ''}`} key={`${row.label}-${h.h3_id}`}>
                            {isWin && (
                              <motion.span
                                className="beacon"
                                initial={{ scaleX: 0 }}
                                animate={{ scaleX: 1 }}
                                transition={{ duration: 0.55, ease: EASE.css }}
                              />
                            )}
                            <span>{row.read(h)}</span>
                            {isWin && <em className="beacon__tag">BEST</em>}
                          </div>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </div>
            <p className="source">
              Source: GET /api/v1/compare. Marigold beacon marks the leading hexagon per metric across the selected shortlist.
            </p>
          </>
        )}
      </section>

      {/* Synchronized Mini SHAP & Catalyst Comparison on Paper */}
      {data && data.hexes.length >= 2 && (
        <section className="solid paper" data-scene="off">
          <Split text="What drives each price?" />
          <p className="lede">Top three TreeSHAP fair-value drivers and upcoming 2026–2029 catalysts compared side by side.</p>
          <div className="corridgrid">
            {data.hexes.map((h) => {
              const buckets = h.explainability?.shap_waterfall.buckets.slice(0, 4) ?? [];
              const maxAbs = Math.max(1, ...buckets.map((b) => Math.abs(b.delta_sqft)));
              const topCat = h.explainability?.catalyst_attribution.catalysts[0];
              return (
                <motion.article
                  key={h.h3_id}
                  className="corridcard"
                  initial={{ opacity: 0, y: 18 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0.4 }}
                  transition={SPRING}
                >
                  <header>
                    <h3>{h.summary.locality_label}</h3>
                    <span className="num">{fmtInr(h.summary.fair_q50_sqft)}</span>
                  </header>
                  <div className="minishap">
                    {buckets.map((b) => (
                      <div className="minishap__row" key={b.key}>
                        <span>{b.label}</span>
                        <div className="minishap__track">
                          <motion.span
                            className={b.delta_sqft >= 0 ? 'minishap__pos' : 'minishap__neg'}
                            initial={{ scaleX: 0 }}
                            whileInView={{ scaleX: Math.abs(b.delta_sqft) / maxAbs }}
                            viewport={{ once: true }}
                            transition={{ duration: 0.6, ease: EASE.css }}
                          />
                        </div>
                        <b className="num">{b.delta_sqft >= 0 ? '+' : '−'}₹{Math.abs(b.delta_sqft).toLocaleString('en-IN')}</b>
                      </div>
                    ))}
                  </div>
                  <p className="source">
                    Top catalyst: {topCat ? `${topCat.project_name} (${topCat.planned_open_q}, ${topCat.distance_km} km)` : 'Organic build-out only'}
                  </p>
                </motion.article>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}