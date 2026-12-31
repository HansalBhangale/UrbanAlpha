import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useState } from 'react';
import { Count, Split } from '../components/ui';
import {
  fmtCorridor,
  fmtInr,
  fmtPct,
  platformApi,
  type RecommendPayload,
  type RecommendResponse,
} from '../lib/platformApi';
import { EASE, SPRING, setStage } from '../lib/motion';
import { navigate, setMapFocus, toggleCompare, useCompareIds } from '../lib/router';
import { useRegionState } from '../lib/regionStore';

type HubKey = RecommendPayload['work_hub'];

const PRIORITIES: { id: RecommendPayload['priority']; label: string; hint: string }[] = [
  { id: 'balanced', label: 'Balanced', hint: '30% growth · 25% value · 20% livability · 15% safety · 10% commute' },
  { id: 'growth', label: 'Growth', hint: '50% 3Y implied upside & re-rating' },
  { id: 'value', label: 'Value', hint: '45% discount to E3 fair value today' },
  { id: 'livability', label: 'Livability', hint: '40% OSM civic & commercial ecosystem' },
  { id: 'low_risk', label: 'Low risk', hint: '40% low flood & RERA execution risk' },
];

export function MatchmakerPage() {
  const { regionId, activeRegion } = useRegionState();
  const WORK_HUBS: { id: string; label: string; at: [number, number] | null }[] = [
    { id: 'any', label: 'Any nearest hub', at: null },
    ...activeRegion.hubs.map((h) => ({ id: h.id, label: h.name, at: h.at })),
  ];
  const [form, setForm] = useState<RecommendPayload>({
    max_budget_lakhs: 110,
    include_closing_costs_in_budget: false,
    min_carpet_sqft: 700,
    work_hub: 'airoli',
    max_commute_min: 45,
    corridors: null,
    include_frontier: false,
    exclude_high_flood: true,
    max_rera_delay_pct: 40,
    priority: 'balanced',
    limit: 6,
  });
  const [res, setRes] = useState<RecommendResponse | null>(null);
  const [busy, setBusy] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [totalHexes, setTotalHexes] = useState<number | null>(null);
  const compareIds = useCompareIds();

  const activeHub = WORK_HUBS.find((h) => h.id === form.work_hub) ?? WORK_HUBS[0];
  const activePriority = PRIORITIES.find((p) => p.id === form.priority)!;

  useEffect(() => {
    setForm((f) => ({
      ...f,
      region: regionId,
      work_hub: (activeRegion.hubs[0]?.id ?? 'any') as HubKey,
      corridors: null,
    }));
    setTotalHexes(activeRegion.stats.hex_count);
  }, [regionId, activeRegion]);

  useEffect(() => {
    setStage({ scene: 'infra', project: null });
    return () => setMapFocus({ highlightIds: [], hubTarget: null, focusCenter: null, focusZoom: null, clickOpensDossier: false });
  }, []);

  useEffect(() => {
    let alive = true;
    platformApi.health()
      .then((h) => { if (alive) setTotalHexes(h.hex_count); })
      .catch(() => undefined);
    return () => { alive = false; };
  }, []);

  // Debounced live POST /api/v1/recommend + MapStage hub-arc synchronization
  useEffect(() => {
    let alive = true;
    const t = window.setTimeout(() => {
      setBusy(true);
      setErr(null);
      platformApi.recommend({ ...form, region: regionId })
        .then((data) => {
          if (!alive) return;
          setRes(data);
          setMapFocus({
            highlightIds: data.recommendations.map((r) => r.h3_id),
            hubTarget: activeHub.at,
            focusCenter: null,
            focusZoom: null,
            clickOpensDossier: true,
          });
        })
        .catch((e) => alive && setErr(e instanceof Error ? e.message : 'Matchmaker unavailable'))
        .finally(() => alive && setBusy(false));
    }, 180);
    return () => { alive = false; clearTimeout(t); };
  }, [form, activeHub.at, attempt, regionId]);

  const gridTotal = totalHexes ?? res?.pool_checked ?? 0;
  const scale = (n: number, min: number) => (gridTotal > 0 ? Math.max(min, (n / gridTotal) * 100) : 0);
  const poolPct = res ? scale(res.pool_checked, 4) : 60;
  const strictPct = res ? scale(res.strict_matches, res.strict_matches > 0 ? 4 : 0) : 12;
  const shownPct = res ? scale(res.recommendations.length, res.recommendations.length > 0 ? 4 : 0) : 6;

  return (
    <div className="page">
      {/* 1. Map-backed Matchmaker Hero (arcs connect matched cells to chosen job hub) */}
      <section className="pagehero onmap">
        <div className="panel pagehero__card pagehero__card--wide">
          <p className="eyebrow num">SUBURB MATCHMAKER · OSRM-DERIVED, CONGESTION-ADJUSTED DRIVE TIMES</p>
          <Split as="h1" text={gridTotal ? `Filter ${gridTotal} cells down to your shortlist.` : 'Filter the grid down to your shortlist.'} />
          <p className="lede">
            Set your rupee budget, minimum carpet area, office hub commute cap and risk tolerance. Matched hexagons light up on the map with live arcs to your workplace hub.
          </p>

          {/* M24 · Constraint Filter Funnel */}
          <div className="funnel" aria-live="polite">
            <div className="funnel__row">
              <span>{activeRegion.short_name} H3 grid</span>
              <div className="funnel__track"><span className="funnel__bar funnel__bar--slate" style={{ width: '100%' }} /></div>
              <b className="num">{gridTotal || '—'}</b>
            </div>
            <div className="funnel__row">
              <span>Segment pool</span>
              <div className="funnel__track">
                <motion.span className="funnel__bar funnel__bar--bone" animate={{ width: `${poolPct}%` }} transition={SPRING} />
              </div>
              <b className="num">{res?.pool_checked ?? '—'}</b>
            </div>
            <div className="funnel__row">
              <span>Strict matches</span>
              <div className="funnel__track">
                <motion.span className="funnel__bar funnel__bar--jade" animate={{ width: `${strictPct}%` }} transition={SPRING} />
              </div>
              <b className="num">{res?.strict_matches ?? '—'}</b>
            </div>
            <div className="funnel__row">
              <span>Top shortlist</span>
              <div className="funnel__track">
                <motion.span className="funnel__bar funnel__bar--marigold" animate={{ width: `${shownPct}%` }} transition={SPRING} />
              </div>
              <b className="num">{res?.recommendations.length ?? '—'}</b>
            </div>
          </div>

          <p className="source">
            Implied max rate: <span className="num">{res ? `${fmtInr(res.implied_max_price_sqft)}/sqft` : '—'}</span> · Commute metric: <span className="num">{res?.commute_metric_used ?? '—'}</span>.
          </p>
        </div>
      </section>

      {/* 2. Interactive Constraints + Ranked Shortlist (Ink) */}
      <section className="solid" data-scene="off">
        <div className="matchgrid">
          <form className="matchform" onSubmit={(e) => e.preventDefault()}>
            <h3>Your constraints</h3>

            <label>
              <span>Max budget: <b className="num">₹{form.max_budget_lakhs} L</b></span>
              <input
                type="range" min={35} max={350} step={5} value={form.max_budget_lakhs}
                onChange={(e) => setForm((f) => ({ ...f, max_budget_lakhs: Number(e.target.value) }))}
              />
            </label>

            <label>
              <span>Min carpet area: <b className="num">{form.min_carpet_sqft} sq.ft.</b></span>
              <input
                type="range" min={400} max={1800} step={50} value={form.min_carpet_sqft}
                onChange={(e) => setForm((f) => ({ ...f, min_carpet_sqft: Number(e.target.value) }))}
              />
            </label>

            <label>
              <span>Workplace hub</span>
              <select
                value={form.work_hub}
                onChange={(e) => setForm((f) => ({ ...f, work_hub: e.target.value as HubKey }))}
              >
                {WORK_HUBS.map((h) => <option key={h.id} value={h.id}>{h.label}</option>)}
              </select>
            </label>

            <label>
              <span>Max road commute: <b className="num">{form.max_commute_min} min</b></span>
              <input
                type="range" min={15} max={90} step={5} value={form.max_commute_min}
                onChange={(e) => setForm((f) => ({ ...f, max_commute_min: Number(e.target.value) }))}
              />
            </label>

            <label>
              <span>Max RERA delay rate: <b className="num">{form.max_rera_delay_pct}%</b></span>
              <input
                type="range" min={10} max={100} step={5} value={form.max_rera_delay_pct}
                onChange={(e) => setForm((f) => ({ ...f, max_rera_delay_pct: Number(e.target.value) }))}
              />
            </label>

            <div className="matchform__checks">
              <label className="check">
                <input
                  type="checkbox"
                  checked={form.exclude_high_flood}
                  onChange={(e) => setForm((f) => ({ ...f, exclude_high_flood: e.target.checked }))}
                />
                <span>Exclude HIGH_FLOOD cells</span>
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={form.include_closing_costs_in_budget}
                  onChange={(e) => setForm((f) => ({ ...f, include_closing_costs_in_budget: e.target.checked }))}
                />
                <span>Reserve ~7.5% closing costs inside budget</span>
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={form.include_frontier}
                  onChange={(e) => setForm((f) => ({ ...f, include_frontier: e.target.checked }))}
                />
                <span>Include unpriced frontier zones</span>
              </label>
            </div>

            <div>
              <span className="matchform__sub">Ranking priority</span>
              <div className="chips" role="group" aria-label="Ranking priority">
                {PRIORITIES.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    aria-pressed={form.priority === p.id}
                    onClick={() => setForm((f) => ({ ...f, priority: p.id }))}
                  >
                    {form.priority === p.id && <motion.i layoutId="mm-prio" transition={SPRING} />}
                    <span>{p.label}</span>
                  </button>
                ))}
              </div>
              <p className="source">{activePriority.hint}</p>
            </div>
          </form>

          <div className="matchresults" aria-busy={busy}>
            {err && (
              <p className="empty">
                Matchmaker error: {err}.{' '}
                <button type="button" className="link" onClick={() => setAttempt((a) => a + 1)}>Retry</button>
              </p>
            )}
            {res?.relaxed_fallback && (
              <p className="matchnotice num" role="status">
                <span className="tag tag--moderate num">RELAXED FALLBACK</span> Strict caps matched 0 cells; showing nearest relaxed matches.
              </p>
            )}
            {res?.note && <p className="matchnotice num">{res.note}</p>}
            {!err && !busy && res && res.recommendations.length === 0 && (
              <p className="empty">No cells fit these caps. Raise your budget or commute ceiling slightly.</p>
            )}

            <div className="matchcards">
              <AnimatePresence mode="popLayout">
                {res?.recommendations.map((rec, i) => {
                  const inCmp = compareIds.includes(rec.h3_id);
                  return (
                    <motion.article
                      key={rec.h3_id}
                      layout
                      initial={{ opacity: 0, x: 24 }}
                      animate={{ opacity: 1, x: 0 }}
                      exit={{ opacity: 0, x: -16 }}
                      transition={{ ...SPRING, delay: i * 0.04 }}
                      className="matchcard"
                      onMouseEnter={() => setMapFocus({ highlightIds: [rec.h3_id], hubTarget: activeHub.at })}
                      onMouseLeave={() => setMapFocus({ highlightIds: res.recommendations.map((r) => r.h3_id), hubTarget: activeHub.at })}
                    >
                      <header className="matchcard__head">
                        <div>
                          <span className="num matchcard__rank">#{String(i + 1).padStart(2, '0')} · {fmtCorridor(rec.corridor)}</span>
                          <h3>
                            <button className="rankrow__title" onClick={() => navigate(`/dossier/${rec.h3_id}`)}>
                              {rec.locality_label}
                            </button>
                          </h3>
                        </div>
                        <div className="matchcard__score">
                          <Count to={rec.match_score} digits={1} />
                          <small className="num">match / 100</small>
                        </div>
                      </header>

                      <div className="matchcard__bar">
                        <motion.span
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: Math.min(1, rec.match_score / 100) }}
                          transition={{ duration: 0.7, ease: EASE.css }}
                        />
                      </div>

                      <dl className="matchcard__dl">
                        <div><dt>Est. ticket</dt><dd className="num">₹{rec.est_ticket_lakhs.toFixed(1)} L</dd></div>
                        <div><dt>Fair q50</dt><dd className="num">{fmtInr(rec.fair_q50_sqft)}</dd></div>
                        <div><dt>Drive time</dt><dd className="num">{rec.hub_commute_min.toFixed(1)} min</dd></div>
                        <div><dt>3Y re-rating</dt><dd className="num">{fmtPct(rec.ooh_rerating_3y_pct)}</dd></div>
                      </dl>

                      <ul className="matchcard__reasons">
                        {rec.match_reasons.map((reason) => <li key={reason}>{reason}</li>)}
                      </ul>

                      <div className="row" style={{ marginTop: '0.9rem' }}>
                        <button className="btn btn--sm" onClick={() => navigate(`/dossier/${rec.h3_id}`)}>Open dossier</button>
                        <button
                          className={`btn btn--sm ${inCmp ? '' : 'btn--ghost'}`}
                          onClick={() => toggleCompare(rec.h3_id)}
                        >
                          {inCmp ? 'In compare' : '+ Compare'}
                        </button>
                      </div>
                    </motion.article>
                  );
                })}
              </AnimatePresence>
            </div>
            <p className="source">
              Source: POST /api/v1/recommend combining OSRM hub road travel times, E3 Fair Value, Boom v2.2 re-rating, OSM livability and MahaRERA delay filters.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}