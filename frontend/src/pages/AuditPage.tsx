import { AnimatePresence, motion } from 'motion/react';
import { useCallback, useEffect, useState } from 'react';
import { Count, Split } from '../components/ui';
import {
  platformApi,
  type BenchmarksResponse,
  type HealthResponse,
  type MonitoringResponse,
} from '../lib/platformApi';
import { EASE, SPRING, setStage } from '../lib/motion';

type BenchTab =
  | 'boom_v2_mitigated_4y_backtest'
  | 'phase4_gatv2_head_to_head'
  | 'phase2_tabular_avm'
  | 'phase5_causal_uplift'
  | 'phase5_causal_cate_by_corridor';

const BENCH_TABS: { key: BenchTab; label: string; note: string }[] = [
  { key: 'boom_v2_mitigated_4y_backtest', label: 'Boom v2.2 4Y backtest', note: 'Blind 2022Q3 → 2026Q3 Out-of-Hex Trees backtest proving zero-bounce re-rating.' },
  { key: 'phase4_gatv2_head_to_head', label: 'Phase 4 ST-GATv2 vs E3', note: 'Out-of-sample comparison across CatBoost, ST-GATv2, and the E3 ensemble.' },
  { key: 'phase2_tabular_avm', label: 'Phase 2 tabular AVM', note: 'Pure-physical baseline models and infrastructure ablation (A5 vs A4).' },
  { key: 'phase5_causal_uplift', label: 'Phase 5 DML causal', note: 'Hex-clustered orthogonal DML treatment effects and unpriced-risk p-values.' },
  { key: 'phase5_causal_cate_by_corridor', label: 'Corridor CATE', note: 'Heterogeneous price uplift per −10 min commute reduction by corridor.' },
];

function fmtCell(v: number | string | boolean | null | undefined): string {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'boolean') return v ? 'PASS' : 'FAIL';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(4).replace(/\.?0+$/, '');
  return String(v);
}

export function AuditPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mon, setMon] = useState<MonitoringResponse | null>(null);
  const [bench, setBench] = useState<BenchmarksResponse | null>(null);
  const [tab, setTab] = useState<BenchTab>('boom_v2_mitigated_4y_backtest');
  const [err, setErr] = useState<string | null>(null);

  // Token-gated zero-downtime hot reload
  const [token, setToken] = useState('');
  const [reloadMsg, setReloadMsg] = useState<string | null>(null);
  const [reloading, setReloading] = useState(false);

  const loadAll = useCallback(() => {
    setErr(null);
    Promise.all([platformApi.health(), platformApi.monitoring(), platformApi.benchmarks()])
      .then(([h, m, b]) => {
        setHealth(h);
        setMon(m);
        setBench(b);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : 'Audit endpoints unavailable'));
  }, []);

  useEffect(() => {
    setStage({ scene: 'off', project: null });
    loadAll();
  }, [loadAll]);

  const triggerReload = async () => {
    setReloading(true);
    setReloadMsg(null);
    try {
      const r = await platformApi.reloadAdmin(token.trim());
      setReloadMsg(`Reloaded ${r.hex_count} hexagons (${r.active_release_id}) at ${new Date(r.reloaded_at_utc).toLocaleTimeString()}`);
      loadAll();
    } catch (e) {
      setReloadMsg(`Reload rejected: ${e instanceof Error ? e.message : 'error'}`);
    } finally {
      setReloading(false);
    }
  };

  const gates = Object.entries(mon?.active_release?.gates_passed ?? {});
  const artifacts = Object.entries(health?.artifacts ?? {});
  const cov = mon?.live_snapshot_health?.live_cqr_cov80 ?? null;
  const covPos = cov !== null ? Math.min(100, Math.max(0, ((cov - 0.65) / 0.30) * 100)) : 50;

  const activeRows = bench ? bench[tab] : [];
  const activeCols = activeRows.length ? Object.keys(activeRows[0]) : [];
  const activeMeta = BENCH_TABS.find((t) => t.key === tab)!;

  return (
    <div className="page">
      {/* 1. Release Freshness, M26 Gate Sequence & CQR Band Gauge (Ink) */}
      <section className="solid" data-scene="off" style={{ paddingTop: '7.5rem' }}>
        <p className="eyebrow num">MODEL AUDIT & CONTINUOUS RETRAINING · API v{health?.version ?? '2.2.0'}</p>
        <Split as="h1" text="Every number audited. Every release gated." />
        <p className="lede">
          Live snapshot health, automated promotion gates (accuracy, CQR coverage, zero-bounce kill-test, contract tests), and full out-of-sample benchmark CSVs served straight from the backend.
        </p>

        {err && (
          <p className="empty">
            Audit unavailable ({err}). Start FastAPI on port 8000.{' '}
            <button className="btn btn--sm" onClick={loadAll}>Retry</button>
          </p>
        )}

        {mon && (
          <>
            <dl className="readout" style={{ marginTop: '2rem' }}>
              <div>
                <dt>Active release</dt>
                <dd className="num" style={{ fontSize: '1.15rem' }}>{mon.active_release.release_id}</dd>
              </div>
              <div>
                <dt>Live OOH MdAPE</dt>
                <dd>
                  {mon.live_snapshot_health.live_ooh_mdape_pct !== null
                    ? <Count to={mon.live_snapshot_health.live_ooh_mdape_pct} digits={2} suffix="%" />
                    : '—'}
                </dd>
              </div>
              <div>
                <dt>Live CQR Cov@80%</dt>
                <dd>
                  {cov !== null ? <Count to={cov * 100} digits={1} suffix="%" /> : '—'}
                </dd>
              </div>
              <div>
                <dt>Observed / Total grid</dt>
                <dd className="num">
                  {mon.live_snapshot_health.observed_liquid_hexes} / {mon.live_snapshot_health.total_hexes}
                </dd>
              </div>
            </dl>

            {/* M26 · CQR 80% Calibration Band Gauge ([75%, 88%] target zone) */}
            <div className="gauge">
              <div className="gauge__head num">
                <span>CQR 80% Coverage Gate</span>
                <span>Target band: 75% – 88% · Live: {cov !== null ? `${(cov * 100).toFixed(2)}%` : '—'}</span>
              </div>
              <div className="gauge__track">
                <span className="gauge__band" style={{ left: '33.3%', width: '43.3%' }} />
                <motion.span
                  className="gauge__needle"
                  initial={{ left: '0%' }}
                  animate={{ left: `${covPos}%` }}
                  transition={SPRING}
                />
              </div>
              <div className="gauge__ticks num">
                <span>65%</span><span>75% gate</span><span>80% ideal</span><span>88% gate</span><span>95%</span>
              </div>
            </div>

            {/* M26 · Sequential Promotion Gates + Artifact Status */}
            <div className="twocol" style={{ marginTop: '2.5rem' }}>
              <div>
                <h3>Promotion gate ledger</h3>
                {gates.length === 0 ? (
                  <p className="empty">Run `retrain_and_promote.py --skip-train` to record release gates.</p>
                ) : (
                  <ul className="gatelist">
                    {gates.map(([name, ok], i) => (
                      <motion.li
                        key={name}
                        initial={{ opacity: 0, x: -16 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ ...SPRING, delay: i * 0.06 }}
                      >
                        <span className="num">{name}</span>
                        <b className={`tag num ${ok ? 'tag--low' : 'tag--high_flood'}`}>{ok ? 'PASS' : 'BLOCK'}</b>
                      </motion.li>
                    ))}
                  </ul>
                )}
              </div>

              <div>
                <h3>Loaded serving artifacts & hot reload</h3>
                <ul className="gatelist">
                  {artifacts.map(([name, loaded]) => (
                    <li key={name}>
                      <span className="num">{name}</span>
                      <b className={`tag num ${loaded ? 'tag--low' : 'tag--high_flood'}`}>{loaded ? 'LOADED' : 'MISSING'}</b>
                    </li>
                  ))}
                </ul>

                <div className="reloadbox">
                  <input
                    type="password"
                    value={token}
                    onChange={(e) => setToken(e.target.value)}
                    aria-label="X-Admin-Token"
                    placeholder="X-Admin-Token"
                  />
                  <button className="btn btn--sm" disabled={reloading || !token.trim()} onClick={triggerReload}>
                    {reloading ? 'Reloading…' : 'Hot reload artifacts'}
                  </button>
                </div>
                {reloadMsg && <p className="source">{reloadMsg}</p>}
              </div>
            </div>
            <p className="source">
              Source: GET /health, GET /api/v1/monitoring/status, POST /api/v1/admin/reload. Last reloaded UTC: {mon.last_reloaded_utc}.
            </p>
          </>
        )}
      </section>

      {/* 2. Full Live Benchmark CSV Inspector (Paper) */}
      <section className="solid paper" data-scene="off">
        <Split text="Inspect the raw benchmark tables." />
        <p className="lede">Served directly from `artifacts/benchmarks/*.csv`—nothing hardcoded or rounded away.</p>

        <div className="tabs" role="tablist">
          {BENCH_TABS.map((t) => (
            <button key={t.key} role="tab" aria-selected={tab === t.key} onClick={() => setTab(t.key)}>
              {tab === t.key && <motion.i layoutId="aud-tab" transition={SPRING} />}
              <span>{t.label}</span>
            </button>
          ))}
        </div>

        <AnimatePresence mode="wait">
          <motion.div
            key={tab}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -12 }}
            transition={{ duration: 0.25, ease: EASE.css }}
          >
            <p className="source" style={{ marginBottom: '1rem' }}>{activeMeta.note}</p>
            {activeRows.length === 0 ? (
              <p className="empty">No rows available for this benchmark table.</p>
            ) : (
              <div className="datatable-wrap">
                <table className="datatable num">
                  <thead>
                    <tr>{activeCols.map((c) => <th key={c}>{c}</th>)}</tr>
                  </thead>
                  <tbody>
                    {activeRows.map((row, rIdx) => (
                      <tr key={rIdx}>
                        {activeCols.map((c) => <td key={c}>{fmtCell(row[c])}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </motion.div>
        </AnimatePresence>
      </section>

      {/* 3. Continuous Retraining Drift Log (Ink) */}
      <section className="solid" data-scene="off">
        <Split text="Continuous retraining drift log." />
        <p className="lede">Append-only audit trail recorded on every run of `src/pipelines/retrain_and_promote.py`.</p>
        {!mon || mon.drift_log_recent.length === 0 ? (
          <p className="empty">No drift log entries yet.</p>
        ) : (
          <div className="datatable-wrap">
            <table className="datatable datatable--dark num">
              <thead>
                <tr>{Object.keys(mon.drift_log_recent[0]).map((c) => <th key={c}>{c}</th>)}</tr>
              </thead>
              <tbody>
                {mon.drift_log_recent.map((row, i) => (
                  <tr key={i}>
                    {Object.keys(mon.drift_log_recent[0]).map((c) => <td key={c}>{fmtCell(row[c])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="source">Source: artifacts/monitoring/drift_log.csv served via GET /api/v1/monitoring/status.</p>
      </section>
    </div>
  );
}