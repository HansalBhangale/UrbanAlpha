import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Count, Split } from '../components/ui';
import {
  fmtCorridor,
  fmtInr,
  fmtLakh,
  fmtPct,
  platformApi,
  type DealCalcRequest,
  type DealCalcResponse,
  type HexDossierResponse,
  type QuarterlyPoint,
  type StressTestResponse,
} from '../lib/platformApi';
import { EASE, SPRING, gsap, reducedMotion, setStage, useGSAP } from '../lib/motion';
import { fetchRegions, getActiveRegionId, useRegionState } from '../lib/regionStore';
import { navigate, setMapFocus, toggleCompare, useCompareIds } from '../lib/router';

type HistMetric = 'price_per_sqft' | 'viirs_rad_mean' | 'ndbi_mean' | 'active_projects';

const HIST_TABS: { key: HistMetric; label: string; fmt: (v: number) => string }[] = [
  { key: 'price_per_sqft', label: 'Asking ₹/sqft', fmt: (v) => fmtInr(v) },
  { key: 'viirs_rad_mean', label: 'VIIRS nightlights', fmt: (v) => v.toFixed(1) },
  { key: 'ndbi_mean', label: 'NDBI built-up', fmt: (v) => v.toFixed(3) },
  { key: 'active_projects', label: 'MahaRERA active', fmt: (v) => String(Math.round(v)) },
];

/** M21 · 32-Quarter SVG Telemetry Chart with GSAP stroke draw & pointer scrub. */
function TelemetryChart({ history }: { history: QuarterlyPoint[] }) {
  const [metric, setMetric] = useState<HistMetric>('price_per_sqft');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const tab = HIST_TABS.find((t) => t.key === metric)!;
  const pts = useMemo(
    () =>
      history
        .map((row, idx) => ({ idx, quarter: row.quarter, val: row[metric] }))
        .filter((p): p is { idx: number; quarter: string; val: number } => typeof p.val === 'number' && !Number.isNaN(p.val)),
    [history, metric],
  );

  const W = 720;
  const H = 190;
  const padX = 24;
  const padY = 20;

  const { pathD, coords, minV, maxV } = useMemo(() => {
    if (!pts.length) return { pathD: '', coords: [], minV: 0, maxV: 1 };
    const vals = pts.map((p) => p.val);
    const mn = Math.min(...vals);
    const mx = Math.max(...vals);
    const span = mx - mn || 1;
    const total = Math.max(1, history.length - 1);
    const c = pts.map((p) => ({
      ...p,
      x: padX + (p.idx / total) * (W - padX * 2),
      y: H - padY - ((p.val - mn) / span) * (H - padY * 2),
    }));
    const d = c.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
    return { pathD: d, coords: c, minV: mn, maxV: mx };
  }, [pts, history.length]);

  useGSAP(() => {
    if (reducedMotion() || !svgRef.current) return;
    const line = svgRef.current.querySelector<SVGPathElement>('.tele__line');
    if (!line) return;
    const len = line.getTotalLength();
    gsap.fromTo(line, { strokeDasharray: len, strokeDashoffset: len }, { strokeDashoffset: 0, duration: 1.0, ease: EASE.out });
  }, { scope: svgRef, dependencies: [metric, pathD] });

  const activePt = hoverIdx !== null ? coords[hoverIdx] : coords[coords.length - 1];

  return (
    <div className="tele">
      <div className="tabs" role="tablist">
        {HIST_TABS.map((t) => (
          <button key={t.key} role="tab" aria-selected={metric === t.key} onClick={() => { setMetric(t.key); setHoverIdx(null); }}>
            {metric === t.key && <motion.i layoutId="tele-tab" transition={SPRING} />}
            <span>{t.label}</span>
          </button>
        ))}
      </div>
      {!coords.length ? (
        <p className="empty">No observations recorded for {tab.label} in this hexagon.</p>
      ) : (
        <>
          <div className="tele__read num">
            <span>{activePt?.quarter}</span>
            <strong>{activePt ? tab.fmt(activePt.val) : '—'}</strong>
            <small>Range {tab.fmt(minV)} – {tab.fmt(maxV)}</small>
          </div>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            className="tele__svg"
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const rx = ((e.clientX - r.left) / r.width) * W;
              let best = 0;
              let bestD = Infinity;
              coords.forEach((c, i) => {
                const d = Math.abs(c.x - rx);
                if (d < bestD) { bestD = d; best = i; }
              });
              setHoverIdx(best);
            }}
            onPointerLeave={() => setHoverIdx(null)}
          >
            <line x1={padX} y1={H - padY} x2={W - padX} y2={H - padY} className="tele__axis" />
            <path d={pathD} className="tele__line" />
            {activePt && (
              <>
                <line x1={activePt.x} y1={padY} x2={activePt.x} y2={H - padY} className="tele__cross" />
                <circle cx={activePt.x} cy={activePt.y} r="5" className="tele__dot" />
              </>
            )}
          </svg>
        </>
      )}
    </div>
  );
}

async function fetchTopHexForRegion(regionId: string): Promise<string | null> {
  const boom = await platformApi.boomScreener({ region: regionId, segment: 'LIQUID', limit: 1 });
  if (boom.opportunities[0]?.h3_id) return boom.opportunities[0].h3_id;
  const list = await platformApi.listHexes({ region: regionId, sort_by: 'next_boom_v2_score', limit: 1 });
  return list.items[0]?.h3_id ?? null;
}

export function DossierPage({ h3Id }: { h3Id: string | null }) {
  const { regionId, activeRegion, setRegion } = useRegionState();
  const prevRegionRef = useRef<string>(regionId);

  const [activeId, setActiveId] = useState<string | null>(h3Id);
  const [dossier, setDossier] = useState<HexDossierResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [dossierAttempt, setDossierAttempt] = useState(0);

  // M22 Stress-Test state
  const [delayed, setDelayed] = useState<string[]>([]);
  const [stress, setStress] = useState<StressTestResponse | null>(null);
  const [stressErr, setStressErr] = useState<string | null>(null);
  const [stressAttempt, setStressAttempt] = useState(0);

  // M23 Deal Calculator state
  const [dealIn, setDealIn] = useState<DealCalcRequest>({
    carpet_area_sqft: 750,
    quoted_price_sqft: null,
    buyer_type: 'male',
    property_status: 'ready',
    down_payment_pct: 20,
    loan_interest_rate_pct: 8.75,
    loan_tenure_years: 20,
    delay_projects: [],
  });
  const [dealOut, setDealOut] = useState<DealCalcResponse | null>(null);
  const [dealErr, setDealErr] = useState<string | null>(null);
  const [dealBusy, setDealBusy] = useState(false);
  const [dealAttempt, setDealAttempt] = useState(0);

  const compareIds = useCompareIds();

  // 1. Default to active region's top investable boom hex if opened at bare #/dossier
  useEffect(() => {
    if (h3Id) {
      setActiveId(h3Id);
      return;
    }
    let alive = true;
    fetchTopHexForRegion(regionId)
      .then((first) => {
        if (!alive || !first) return;
        setActiveId(first);
        navigate(`/dossier/${first}`);
      })
      .catch((e) => {
        if (!alive) return;
        setErr(e instanceof Error ? e.message : 'API offline');
        setLoading(false);
      });
    return () => { alive = false; };
  }, [h3Id, regionId, dossierAttempt]);

  // 2. When user manually switches region in navbar, jump to that region's top hex
  useEffect(() => {
    if (prevRegionRef.current === regionId) return;
    prevRegionRef.current = regionId;

    const currentHexRegion = (dossier?.summary as { region_id?: string } | undefined)?.region_id;
    if (currentHexRegion === regionId) return;

    let alive = true;
    setLoading(true);
    setErr(null);
    fetchTopHexForRegion(regionId)
      .then((first) => {
        if (!alive || !first) return;
        setActiveId(first);
        navigate(`/dossier/${first}`);
      })
      .catch((e) => {
        if (!alive) return;
        setErr(e instanceof Error ? e.message : 'Failed to switch region dossier');
        setLoading(false);
      });
    return () => { alive = false; };
  }, [regionId, dossier]);

  // 3. Fetch dossier, sync navbar region to direct hex links, & sync MapStage
  useEffect(() => {
    if (!activeId) return;
    let alive = true;
    setLoading(true);
    setErr(null);
    setDelayed([]);
    platformApi.dossier(activeId)
      .then((res) => {
        if (!alive) return;
        setDossier(res);

        const hexRegion = (res.summary as { region_id?: string }).region_id;
        if (hexRegion && hexRegion !== getActiveRegionId()) {
          void fetchRegions().then(() => {
            if (!alive) return;
            prevRegionRef.current = hexRegion;
            setRegion(hexRegion);
          });
        }

        setDealIn((prev) => ({
          ...prev,
          quoted_price_sqft: res.summary.obs_price_sqft ?? Math.round(res.summary.fair_q50_sqft),
          delay_projects: [],
        }));
        setStage({ scene: 'fair', selected: res.h3_id, project: null });
        setMapFocus({
          highlightIds: [res.h3_id],
          focusCenter: [res.summary.lon, res.summary.lat],
          focusZoom: 11.4,
          hubTarget: null,
          clickOpensDossier: true,
        });
      })
      .catch((e) => alive && setErr(e instanceof Error ? e.message : 'Failed to load dossier'))
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, [activeId, dossierAttempt, setRegion]);

  // Live LOPO stress test whenever delayed projects toggle
  useEffect(() => {
    if (!activeId) return;
    let alive = true;
    setStressErr(null);
    platformApi.stressTest(activeId, delayed)
      .then((r) => {
        if (!alive) return;
        setStress(r);
        setStressErr(null);
      })
      .catch((e) => {
        if (!alive) return;
        setStress(null);
        setStressErr(e instanceof Error ? e.message : 'Stress test failed');
      });
    return () => { alive = false; };
  }, [activeId, delayed, stressAttempt]);

  // Live FY 2026-27 Deal Calculator (debounced 180ms)
  useEffect(() => {
    if (!activeId || !dossier) return;
    let alive = true;
    const t = window.setTimeout(() => {
      setDealBusy(true);
      setDealErr(null);
      platformApi.dealCalc(activeId, { ...dealIn, delay_projects: delayed })
        .then((r) => {
          if (!alive) return;
          setDealOut(r);
          setDealErr(null);
        })
        .catch((e) => {
          if (!alive) return;
          setDealOut(null);
          setDealErr(e instanceof Error ? e.message : 'Deal calculator failed');
        })
        .finally(() => { if (alive) setDealBusy(false); });
    }, 180);
    return () => { alive = false; clearTimeout(t); };
  }, [activeId, dossier, dealIn, delayed, dealAttempt]);

  const toggleDelay = (pid: string) =>
    setDelayed((cur) => (cur.includes(pid) ? cur.filter((x) => x !== pid) : [...cur, pid]));

  const hexRegionId = (dossier?.summary as { region_id?: string } | undefined)?.region_id ?? regionId;

  // Scope stress-test project chips to the active hex's Maharashtra region
  const regionOpeningProjects = useMemo(() => {
    if (!stress) return [];
    const all = stress.available_opening_projects as Array<
      StressTestResponse['available_opening_projects'][number] & { region_id?: string }
    >;
    return all.filter((p) => !p.region_id || p.region_id === hexRegionId);
  }, [stress, hexRegionId]);

  // M20 Waterfall step geometry
  const waterfallSteps = useMemo(() => {
    const wf = dossier?.explainability?.shap_waterfall;
    if (!wf) return null;
    let running = wf.base_mmr_sqft;
    const steps = wf.buckets.map((b) => {
      const start = running;
      running += b.delta_sqft;
      return { ...b, start, end: running };
    });
    const allVals = [wf.base_mmr_sqft, wf.fair_q50_sqft, ...steps.flatMap((s) => [s.start, s.end])];
    const min = Math.min(...allVals) * 0.92;
    const max = Math.max(...allVals) * 1.06;
    const span = max - min || 1;
    const pctPos = (v: number) => ((v - min) / span) * 100;
    return { wf, steps, pctPos };
  }, [dossier]);

  if (err) {
    return (
      <section className="solid page">
        <Split as="h1" text="Dossier unavailable." />
        <p className="empty">
          {err}. Start FastAPI on port 8000 and refresh.{' '}
          <button type="button" className="link" onClick={() => setDossierAttempt((a) => a + 1)}>Retry</button>
        </p>
      </section>
    );
  }

  if (loading || !dossier) {
    return (
      <section className="solid page">
        <p className="empty num">Loading micro-market dossier…</p>
      </section>
    );
  }

  const s = dossier.summary;
  const exp = dossier.explainability;
  const inCmp = compareIds.includes(dossier.h3_id);
  const maleSd = (s as { stamp_duty_male_pct?: number }).stamp_duty_male_pct ?? activeRegion.stamp_duty.default_male_pct;
  const femaleSd = Math.max(0, maleSd - activeRegion.stamp_duty.female_rebate_pct);

  return (
    <div className="page">
      {/* 1. Map-backed Dossier Hero (shows live ST-GATv2 spillover arcs on MapStage) */}
      <section className="pagehero onmap">
        <div className="panel pagehero__card pagehero__card--wide">
          <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
            <span className="eyebrow num">
              {activeRegion.short_name} · {fmtCorridor(s.corridor)} · {s.market_segment} · {s.h3_id}
            </span>
            <span className={`tag tag--${s.flood_risk_flag.toLowerCase()} num`}>{s.flood_risk_flag}</span>
          </div>
          <Split as="h1" text={s.locality_label} />
          {exp?.auto_thesis && <p className="lede">{exp.auto_thesis}</p>}

          <dl className="readout">
            <div><dt>Observed ask</dt><dd className="num">{fmtInr(s.obs_price_sqft)}</dd></div>
            <div><dt>E3 fair q50</dt><dd><Count key={s.h3_id} to={s.fair_q50_sqft} prefix="₹" /></dd></div>
            <div><dt>2029 estimate</dt><dd><Count key={`${s.h3_id}-p`} to={s.proj_2029_sqft} prefix="₹" /></dd></div>
            <div><dt>3Y re-rating</dt><dd className="num">{fmtPct(s.ooh_rerating_3y_pct)}</dd></div>
            <div><dt>80% CQR band</dt><dd className="num">{fmtInr(s.fair_q10_sqft)}–{fmtInr(s.fair_q90_sqft)}</dd></div>
          </dl>

          <div className="row" style={{ marginTop: '1.25rem' }}>
            <button className="btn btn--sm" onClick={() => toggleCompare(dossier.h3_id)}>
              {inCmp ? 'In compare tray' : '+ Add to compare'}
            </button>
            <button className="btn btn--sm btn--ghost" onClick={() => navigate('/screener')}>← Back to screener</button>
          </div>
          <p className="source">
            ST-GATv2 spillover arcs on the map link this cell to its top 3 learned spatial neighbours. Tier: {s.investment_tier}.
          </p>
        </div>
      </section>

      {/* 2. M20 Grouped TreeSHAP Price Waterfall + M21 32-Quarter History (Paper) */}
      <section className="solid paper" data-scene="off">
        <div className="twocol">
          <div>
            <Split text="Why this fair value?" />
            <p className="lede">5-fold Out-of-Hex CatBoost TreeSHAP grouped into physical drivers plus ST-GATv2 spatial spillover, reconciling to the exact rupee.</p>
            {waterfallSteps && (
              <div className="waterfall">
                <div className="wf-row">
                  <span className="wf-row__label">{activeRegion.short_name} baseline</span>
                  <div className="wf-row__track">
                    <span className="wf-row__mark" style={{ left: `${waterfallSteps.pctPos(waterfallSteps.wf.base_mmr_sqft)}%` }} />
                  </div>
                  <span className="num wf-row__val">{fmtInr(waterfallSteps.wf.base_mmr_sqft)}</span>
                </div>
                {waterfallSteps.steps.map((b, i) => {
                  const left = waterfallSteps.pctPos(Math.min(b.start, b.end));
                  const width = Math.max(1.2, Math.abs(waterfallSteps.pctPos(b.end) - waterfallSteps.pctPos(b.start)));
                  const tone = b.key === 'spatial_spillover' ? 'marigold' : b.delta_sqft >= 0 ? 'jade' : 'vermilion';
                  return (
                    <div className="wf-row" key={b.key}>
                      <span className="wf-row__label">{b.label}</span>
                      <div className="wf-row__track">
                        <motion.span
                          className={`wf-bar wf-bar--${tone}`}
                          style={{ left: `${left}%`, width: `${width}%`, transformOrigin: b.delta_sqft >= 0 ? 'left' : 'right' }}
                          initial={{ scaleX: 0 }}
                          whileInView={{ scaleX: 1 }}
                          viewport={{ once: true, amount: 0.5 }}
                          transition={{ duration: 0.7, delay: i * 0.06, ease: EASE.css }}
                        />
                      </div>
                      <span className="num wf-row__val">
                        {b.delta_sqft >= 0 ? '+' : '−'}₹{Math.abs(b.delta_sqft).toLocaleString('en-IN')}
                      </span>
                    </div>
                  );
                })}
                <div className="wf-row wf-row--total">
                  <span className="wf-row__label">Reconciled E3 fair q50</span>
                  <div className="wf-row__track">
                    <span className="wf-row__mark wf-row__mark--final" style={{ left: `${waterfallSteps.pctPos(waterfallSteps.wf.fair_q50_sqft)}%` }} />
                  </div>
                  <span className="num wf-row__val">{fmtInr(waterfallSteps.wf.fair_q50_sqft)}</span>
                </div>
              </div>
            )}
            <p className="source">Zero listing prices entered the model. Base + 7 buckets = exact fair_q50_sqft.</p>
          </div>

          <div>
            <Split text="32 quarters of ground reality." />
            <p className="lede">Hover or drag across the timeline from 2019Q1 to 2026Q4 to inspect satellite build-out, nightlights and RERA supply.</p>
            <TelemetryChart history={dossier.quarterly_history} />
            <p className="source">Source: maharashtra_panel.parquet quarterly time-series for {dossier.h3_id}.</p>
          </div>
        </div>
      </section>

      {/* 3. M22 Per-Project Catalyst Attribution & Delay Stress-Test (Ink) */}
      <section className="solid" data-scene="off">
        <Split text="What if a project slips past 2029?" />
        <p className="lede">Toggle upcoming 2026–2029 {activeRegion.short_name} projects below to simulate delayed openings and separate organic build-out from transit lift.</p>

        {stressErr && (
          <p className="empty">
            Stress test unavailable ({stressErr}).{' '}
            <button type="button" className="link" onClick={() => setStressAttempt((a) => a + 1)}>Retry</button>
          </p>
        )}

        {stress && (
          <div className="stress">
            <div className="stress__beam">
              <div className="stress__stat">
                <span>Baseline 2029</span>
                <strong className="num">{fmtInr(stress.baseline.proj_2029_sqft)}</strong>
                <small className="num">{fmtPct(stress.baseline.rerating_3y_pct)} · −{stress.baseline.sched_commute_gain_min.toFixed(1)} min</small>
              </div>
              <div className="stress__stat stress__stat--stressed">
                <span>Stressed 2029 ({delayed.length} delayed)</span>
                <AnimatePresence mode="wait">
                  <motion.strong
                    key={stress.stressed.proj_2029_sqft}
                    className="num"
                    initial={{ y: 14, opacity: 0 }}
                    animate={{ y: 0, opacity: 1 }}
                    exit={{ y: -14, opacity: 0 }}
                    transition={SPRING}
                  >
                    {fmtInr(stress.stressed.proj_2029_sqft)}
                  </motion.strong>
                </AnimatePresence>
                <small className="num">
                  {fmtPct(stress.stressed.rerating_3y_pct)} ({stress.impact.rerating_delta_pp >= 0 ? '+' : ''}{stress.impact.rerating_delta_pp.toFixed(2)} pp)
                </small>
              </div>
              <div className="stress__stat">
                <span>Organic-only floor</span>
                <strong className="num">
                  {exp ? fmtPct(exp.catalyst_attribution.physical_only_rerating_3y_pct) : '—'}
                </strong>
                <small className="num">
                  {regionOpeningProjects.length > 0
                    ? `If all ${regionOpeningProjects.length} ${activeRegion.short_name} projects slip past 2029`
                    : 'Organic build-out only'}
                </small>
              </div>
            </div>

            {/* M22 · Spring Needle Track */}
            <div className="needle">
              <div className="needle__track">
                <motion.div
                  className="needle__fill"
                  animate={{
                    width: `${Math.min(100, Math.max(4, (stress.stressed.rerating_3y_pct / Math.max(25, stress.baseline.rerating_3y_pct)) * 100))}%`,
                  }}
                  transition={SPRING}
                />
              </div>
            </div>

            <div className="chips" role="group" aria-label="Delay upcoming projects">
              {regionOpeningProjects.map((p) => {
                const isDel = delayed.includes(p.project_id);
                return (
                  <button
                    key={p.project_id}
                    aria-pressed={isDel}
                    onClick={() => toggleDelay(p.project_id)}
                    className={isDel ? 'chip--delayed' : ''}
                  >
                    {isDel && <motion.i layoutId={`del-${p.project_id}`} transition={SPRING} />}
                    <span>{isDel ? 'Delayed: ' : ''}{p.project_id.replace(/_/g, ' ')} ({p.planned_open_q})</span>
                  </button>
                );
              })}
              {delayed.length > 0 && (
                <button className="link num" onClick={() => setDelayed([])}>Reset all</button>
              )}
            </div>
          </div>
        )}

        {exp && exp.catalyst_attribution.catalysts.length > 0 && (
          <div className="catgrid">
            {exp.catalyst_attribution.catalysts.map((c) => {
              const isDel = delayed.includes(c.project_id);
              return (
                <article key={c.project_id} className={`catcard ${isDel ? 'catcard--dim' : ''}`}>
                  <header>
                    <strong>{c.project_name}</strong>
                    <span className="num">Planned {c.planned_open_q}</span>
                  </header>
                  <p className="num">
                    Nearest: {c.nearest_station} ({c.distance_km} km) · Saves {c.commute_saved_min} min · LOPO {fmtPct(c.rerating_contrib_pct)}
                  </p>
                </article>
              );
            })}
          </div>
        )}
        <p className="source">
          Leave-one-project-out (LOPO) causal schedule replay. Where multiple projects overlap in one corridor, delaying a single line leaves surviving projects carrying part of the −30% hub commute cap.
        </p>
      </section>

      {/* 4. M23 FY 2026-27 Maharashtra Deal, EMI & 3-Year Net IRR Calculator (Paper) */}
      <section className="solid paper" data-scene="off">
        <Split text="Test a real deal in rupees." />
        <p className="lede">
          Applies FY 2026–27 Maharashtra statutory closing costs for {activeRegion.display_name}, current floating loan EMI vs. local rent, and 3-year Net IRR across four exit scenarios.
        </p>

        <div className="dealgrid">
          <form className="dealform" onSubmit={(e) => e.preventDefault()}>
            <label>
              <span>Carpet area (sq.ft.)</span>
              <input
                type="number" min={200} max={10000} step={25} value={dealIn.carpet_area_sqft}
                onChange={(e) => setDealIn((d) => ({ ...d, carpet_area_sqft: Number(e.target.value) || 650 }))}
              />
            </label>
            <label>
              <span>Seller quote (₹/sq.ft.)</span>
              <input
                type="number" min={2000} max={100000} step={250} value={dealIn.quoted_price_sqft ?? ''}
                onChange={(e) => setDealIn((d) => ({ ...d, quoted_price_sqft: Number(e.target.value) || null }))}
              />
            </label>
            <label>
              <span>Buyer registration</span>
              <select
                value={dealIn.buyer_type}
                onChange={(e) => setDealIn((d) => ({ ...d, buyer_type: e.target.value as DealCalcRequest['buyer_type'] }))}
              >
                <option value="male">Male ({maleSd}% stamp duty)</option>
                <option value="female_sole">Female sole ({femaleSd}% stamp duty)</option>
                <option value="joint_mf">Joint M+F ({maleSd}% stamp duty)</option>
                <option value="joint_ff">Joint F+F ({femaleSd}% stamp duty)</option>
              </select>
            </label>
            <label>
              <span>Property status</span>
              <select
                value={dealIn.property_status}
                onChange={(e) => setDealIn((d) => ({ ...d, property_status: e.target.value as DealCalcRequest['property_status'] }))}
              >
                <option value="ready">Ready with OC (0% GST)</option>
                <option value="under_construction">Under construction (1% or 5% GST)</option>
              </select>
            </label>
            <label>
              <span>Down payment ({dealIn.down_payment_pct}%)</span>
              <input
                type="range" min={10} max={100} step={5} value={dealIn.down_payment_pct}
                onChange={(e) => setDealIn((d) => ({ ...d, down_payment_pct: Number(e.target.value) }))}
              />
            </label>
            <label>
              <span>Loan rate ({dealIn.loan_interest_rate_pct}% p.a.)</span>
              <input
                type="range" min={6.5} max={12.5} step={0.25} value={dealIn.loan_interest_rate_pct}
                onChange={(e) => setDealIn((d) => ({ ...d, loan_interest_rate_pct: Number(e.target.value) }))}
              />
            </label>
          </form>

          {dealErr && (
            <p className="empty">
              Deal calculator unavailable ({dealErr}).{' '}
              <button type="button" className="link" onClick={() => setDealAttempt((a) => a + 1)}>Retry</button>
            </p>
          )}

          {dealOut && (
            <div className="dealout" aria-busy={dealBusy}>
              <div className="dealout__head">
                <span className={`tag tag--${dealOut.pricing_verdict.verdict === 'STRONG_DEAL' ? 'low' : dealOut.pricing_verdict.verdict === 'FAIR_PRICE' ? 'moderate' : 'high_flood'} num`}>
                  {dealOut.pricing_verdict.verdict.replace(/_/g, ' ')}
                </span>
                <span className="num">
                  {dealOut.pricing_verdict.overpay_or_discount_inr >= 0 ? 'Overpay ' : 'Discount '}
                  {fmtLakh(Math.abs(dealOut.pricing_verdict.overpay_or_discount_inr))} ({fmtPct(dealOut.pricing_verdict.overpay_or_discount_pct)}) vs. fair q50
                </span>
              </div>

              {/* M23 · Stacked Acquisition Cost Bar */}
              <div className="ledgerbar">
                {[
                  { k: 'Agreement', v: dealOut.cost_breakdown_inr.agreement_value, cls: 'ink' },
                  { k: `Stamp ${dealOut.cost_breakdown_inr.stamp_duty_pct}%`, v: dealOut.cost_breakdown_inr.stamp_duty, cls: 'marigold' },
                  { k: 'Reg', v: dealOut.cost_breakdown_inr.registration_fee, cls: 'jade' },
                  { k: `GST ${dealOut.cost_breakdown_inr.gst_pct}%`, v: dealOut.cost_breakdown_inr.gst, cls: 'vermilion' },
                ].map((seg) =>
                  seg.v > 0 ? (
                    <motion.span
                      key={seg.k}
                      layout
                      className={`ledgerbar__seg ledgerbar__seg--${seg.cls}`}
                      style={{ flexGrow: seg.v }}
                      title={`${seg.k}: ${fmtLakh(seg.v)}`}
                    />
                  ) : null,
                )}
              </div>

              <dl className="readout readout--paper">
                <div><dt>All-in cost</dt><dd className="num">{fmtLakh(dealOut.cost_breakdown_inr.all_in_acquisition_cost)}</dd></div>
                <div><dt>Upfront cash</dt><dd className="num">{fmtLakh(dealOut.financing_and_cashflow.upfront_cash_needed_inr)}</dd></div>
                <div><dt>Monthly EMI</dt><dd className="num">{fmtInr(dealOut.financing_and_cashflow.monthly_emi_inr)}</dd></div>
                <div><dt>Est. net rent</dt><dd className="num">{fmtInr(dealOut.financing_and_cashflow.est_net_monthly_rent_inr)}/mo</dd></div>
              </dl>

              {/* M23 · 4-Scenario Diverging IRR Bars */}
              <h3>3-year Net IRR scenarios (levered)</h3>
              <div className="irrlist">
                {dealOut.scenarios_3y.map((sc) => {
                  const irr = sc.levered_irr_3y_pct ?? 0;
                  const mag = Math.min(50, Math.abs(irr) * 1.1);
                  const pos = irr >= 0;
                  return (
                    <div className="irrrow" key={sc.scenario}>
                      <div>
                        <strong>{sc.scenario.replace(/_/g, ' ')}</strong>
                        <small>{sc.description}</small>
                      </div>
                      <div className="irrbar">
                        <span className="irrbar__zero" />
                        <motion.span
                          className={`irrbar__fill ${pos ? 'irrbar__fill--pos' : 'irrbar__fill--neg'}`}
                          style={{ left: pos ? '50%' : `${50 - mag}%`, width: `${mag}%`, transformOrigin: pos ? 'left' : 'right' }}
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 1 }}
                          transition={SPRING}
                        />
                      </div>
                      <span className="num">
                        {sc.levered_irr_3y_pct !== null ? fmtPct(sc.levered_irr_3y_pct) : '—'}
                        <small> (unlev {sc.unlevered_irr_3y_pct !== null ? fmtPct(sc.unlevered_irr_3y_pct) : '—'})</small>
                      </span>
                    </div>
                  );
                })}
              </div>
              <p className="source">{dealOut.assumptions.jurisdiction_tax_rule}. Net rent applies a {dealOut.assumptions.net_rent_haircut_pct}% maintenance & vacancy haircut. Not financial advice.</p>
            </div>
          )}
        </div>
      </section>

      {/* 5. Physical Comps & ST-GATv2 Neighbors (Ink) */}
      <section className="solid" data-scene="off">
        <div className="twocol">
          <div>
            <Split text="Physically similar markets." />
            <p className="lede">Closest observed liquid hexagons by cosine similarity across the standardized physical and satellite feature vector.</p>
            <div className="complist">
              {exp?.physical_comps.map((c) => (
                <article className="compcard" key={c.h3_id}>
                  <div>
                    <button className="rankrow__title" onClick={() => navigate(`/dossier/${c.h3_id}`)}>{c.locality_label}</button>
                    <small className="num">{fmtCorridor(c.corridor)} · {c.distance_km} km away</small>
                  </div>
                  <div className="num">
                    <strong>{c.similarity_pct.toFixed(1)}% match</strong>
                    <small>Ask {fmtInr(c.obs_price_sqft)} · Fair {fmtInr(c.fair_q50_sqft)}</small>
                  </div>
                </article>
              ))}
            </div>
            <p className="source">Source: GET /api/v1/hex/{'{h3_id}'} explainability.physical_comps — cosine similarity on standardized physical and satellite features, excluding the focal hexagon.</p>
          </div>

          <div>
            <Split text="ST-GATv2 spatial anchors." />
            <p className="lede">Top three transit-graph neighbours carrying the highest learned attention weight for this cell.</p>
            <div className="complist">
              {dossier.gatv2_spatial_spillovers.map((nb) => (
                <article className="compcard" key={nb.neighbor_h3}>
                  <div>
                    <button className="rankrow__title" onClick={() => navigate(`/dossier/${nb.neighbor_h3}`)}>
                      {nb.neighbor_locality ?? nb.neighbor_h3}
                    </button>
                    <small className="num">Rank #{nb.neighbor_rank} · {nb.neighbor_h3}</small>
                  </div>
                  <div className="num">
                    <strong>{(nb.attention_weight * 100).toFixed(1)}% weight</strong>
                  </div>
                </article>
              ))}
            </div>
            <p className="source">Source: ST-GATv2 attention weights for 2026Q3 — top three learned transit-graph neighbours per hexagon.</p>
          </div>
        </div>
      </section>
    </div>
  );
}