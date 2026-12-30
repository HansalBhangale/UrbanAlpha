/** Scroll chapters that drive the persistent map: intelligence, valuation, future, network, risk. */
import { AnimatePresence, motion } from 'motion/react';
import { useMemo, useRef, useState } from 'react';
import { Count, Split } from '../components/ui';
import { CORRIDORS, PROJECTS } from '../data/facts';
import { inr, type Dataset, type Hex } from '../lib/api';
import { EASE, SPRING, ScrollTrigger, setStage, useGSAP, useStage, type RiskLayer, type Scene } from '../lib/motion';

const Legend = ({ items }: { items: [string, string][] }) => (
  <ul className="legend">{items.map(([c, l]) => <li key={l}><i style={{ background: `var(--${c})` }} />{l}</li>)}</ul>
);

const CHAPTERS: { scene: Scene; title: string; body: string; legend: [string, string][] }[] = [
  { scene: 'fair', title: 'What is it worth today?', body: 'Each hexagon is coloured by the gap between model fair value and the asking price. Hover to read it. Click to open its range below.', legend: [['jade', 'Asking below fair value'], ['slate', 'Close to fair, or unpriced'], ['vermilion', 'Asking above fair value']] },
  { scene: 'infra', title: 'What is being built around it?', body: 'Fourteen metro, road, sea-link and airport projects, with six job hubs. Alignments drawn here are schematic.', legend: [['marigold', 'Metro'], ['jade', 'Expressway'], ['bone', 'Sea link, airport, hubs']] },
  { scene: 'growth', title: 'Where could it re-rate by 2029?', body: 'Height and colour follow the Boom Engine’s 3-year re-rating. Treat it as a ranking aid, not a price promise.', legend: [['marigold', 'Higher modelled re-rating'], ['slate', 'Flat or no estimate']] },
  { scene: 'risk', title: 'What is the pitch leaving out?', body: 'Flood exposure rises out of the same grid. Grey means this view has no hexagon-level value to show.', legend: [['vermilion', 'Flood exposure'], ['slate', 'No value']] },
];

export function Intelligence({ data }: { data: Dataset }) {
  const ref = useRef<HTMLElement>(null);
  const { scene } = useStage();
  useGSAP(() => {
    ref.current!.querySelectorAll<HTMLElement>('.chapter').forEach((el) => {
      const enter = () => setStage({ scene: el.dataset.chapter as Scene, risk: 'flood' });
      ScrollTrigger.create({ trigger: el, start: 'top 55%', end: 'bottom 55%', onEnter: enter, onEnterBack: enter });
    });
  }, { scope: ref });
  return (
    <section className="story onmap" id="intelligence" ref={ref}>
      <ol className="rail" aria-hidden="true">{CHAPTERS.map((c) => <li key={c.scene} className={scene === c.scene ? 'on' : ''} />)}</ol>
      {CHAPTERS.map((c) => (
        <div className="chapter" key={c.scene} data-chapter={c.scene}>
          <motion.div className="panel chapter__card" initial={{ opacity: 0, x: -50 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ amount: 0.5 }} transition={SPRING}>
            <h2>{c.title}</h2>
            <p>{c.body}</p>
            <Legend items={c.legend} />
            {data.status === 'snapshot' && <p className="source">Schematic corridor medians. Start the API for hexagon values.</p>}
          </motion.div>
        </div>
      ))}
    </section>
  );
}

/** M9 · Range draw: q10–q90 band opens from the midpoint, markers slide into place. */
export function Valuation({ data }: { data: Dataset }) {
  const { selected } = useStage();
  const priced = useMemo(() => data.hexes.filter((h) => h.obs !== null && h.q50 !== null), [data.hexes]);
  const corridorOptions = useMemo(() => [...new Map(priced.map((h) => [h.corridor, h])).values()], [priced]);
  const hex: Hex | undefined = priced.find((h) => h.h3_id === selected) ?? corridorOptions.find((h) => h.corridor === 'Thane') ?? priced[0];

  const values = hex ? [hex.q10, hex.q50, hex.q90, hex.obs].filter((v): v is number => v !== null) : [];
  const lo = Math.min(...values) * 0.9;
  const hi = Math.max(...values) * 1.1;
  const at = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const verdict = !hex || hex.gap === null ? '' : hex.gap >= 8 ? 'Undervalued' : hex.gap <= -10 ? 'Rich' : 'Within the fair zone';

  return (
    <section className="solid" id="valuation" data-scene="off">
      <Split text="A range, not a single magic number." />
      <p className="lede">The fair-value engine estimates a low, middle and high rate per square foot. It does not guarantee a transaction price.</p>
      {!hex ? <p className="empty">{data.status === 'loading' ? 'Loading valuations…' : 'No priced hexagons to show.'}</p> : (<>
        <div className="chips" role="group" aria-label="Choose a corridor">
          {corridorOptions.map((o) => (
            <button key={o.corridor} aria-pressed={hex.corridor === o.corridor} onClick={() => setStage({ selected: o.h3_id })}>
              {hex.corridor === o.corridor && <motion.i layoutId="chip" transition={SPRING} />}<span>{o.corridor}</span>
            </button>
          ))}
        </div>
        <motion.div className="range" key={hex.h3_id} initial="a" whileInView="b" viewport={{ once: true, amount: 0.6 }}>
          <div className="range__axis">
            {hex.q10 !== null && hex.q90 !== null && (
              <motion.div className="range__band" style={{ left: at(hex.q10), width: `calc(${at(hex.q90)} - ${at(hex.q10)})` }}
                variants={{ a: { scaleX: 0 }, b: { scaleX: 1 } }} transition={{ duration: 0.9, ease: EASE.css }} />
            )}
            {([['Fair midpoint', hex.q50, 'mid'], ['Asking', hex.obs, 'ask']] as const).map(([label, v, cls], i) => v !== null && (
              <motion.div key={cls} className={`range__mark range__mark--${cls}`} variants={{ a: { left: '0%', opacity: 0 }, b: { left: at(v), opacity: 1 } }} transition={{ ...SPRING, delay: 0.3 + i * 0.35 }}>
                <span>{label}<b className="num">{inr(v)}</b></span>
              </motion.div>
            ))}
          </div>
        </motion.div>
        <dl className="readout">
          <div><dt>Low (q10)</dt><dd className="num">{inr(hex.q10)}</dd></div>
          <div><dt>High (q90)</dt><dd className="num">{inr(hex.q90)}</dd></div>
          <div><dt>Value gap</dt><dd><Count key={hex.h3_id} to={hex.gap ?? 0} digits={1} suffix="%" prefix={(hex.gap ?? 0) > 0 ? '+' : ''} /></dd></div>
          <div><dt>Reading</dt><dd><AnimatePresence mode="wait"><motion.span key={verdict + hex.h3_id} initial={{ y: 20, opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: -20, opacity: 0 }}>{verdict}</motion.span></AnimatePresence></dd></div>
        </dl>
        <p className="source">{data.status === 'live' ? `${hex.label} · ${hex.h3_id}` : `${hex.corridor} corridor median from README. The q10–q90 band appears when the API is running.`}</p>
      </>)}
    </section>
  );
}

const YEARS = [2026, 2027, 2028, 2029];

export function Future() {
  const ref = useRef<HTMLElement>(null);
  const { year } = useStage();
  useGSAP(() => {
    ScrollTrigger.create({
      trigger: ref.current, start: 'top 50%', end: 'bottom bottom',
      onToggle: (s) => { if (s.isActive) setStage({ scene: 'future' }); },
      onUpdate: (s) => setStage({ year: YEARS[Math.min(3, Math.floor(s.progress * 4))] }),
    });
  }, { scope: ref });
  const opening = PROJECTS.filter((p) => p.year === year);
  return (
    <section className="future onmap" id="future" ref={ref}>
      <div className="future__pin">
        <div className="panel">
          <h2>2026 to 2029</h2>
          <div className="odometer" aria-live="polite">
            <AnimatePresence mode="popLayout"><motion.span key={year} initial={{ y: '100%' }} animate={{ y: 0 }} exit={{ y: '-100%' }} transition={SPRING}>{year}</motion.span></AnimatePresence>
          </div>
          <div className="years">
            {YEARS.map((y) => <span key={y} className={y <= year ? 'on' : ''}>{y}</span>)}
          </div>
          <h3>Planned to open this year</h3>
          <ul className="milestones">
            {!opening.length && <li>No openings scheduled in this year among the 14 tracked projects.</li>}
            <AnimatePresence mode="popLayout">
              {opening.map((p, i) => (
                <motion.li key={p.id} layout initial={{ opacity: 0, x: -24 }} animate={{ opacity: 1, x: 0, transition: { delay: i * 0.08 } }} exit={{ opacity: 0 }}>
                  {p.name}<b className="num">{p.planned}</b>
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
          <p className="source">Dates are planned schedules, not confirmed openings. The model forecasts the 2029 end point only, so earlier years keep today’s fair value.</p>
        </div>
        <div className="panel commute">
          <h3>Modelled average commute gain</h3>
          {[...CORRIDORS].sort((a, b) => b.commuteGain - a.commuteGain).map((c) => (
            <div className="bar" key={c.name}>
              <span>{c.name}</span>
              <i><motion.b animate={{ scaleX: (c.commuteGain / 9.49) * ((year - 2026) / 3) }} transition={SPRING} /></i>
              <em className="num">{c.commuteGain.toFixed(1)} min</em>
            </div>
          ))}
          <p className="source">End-of-horizon corridor figures. Bar growth is illustrative.</p>
        </div>
      </div>
    </section>
  );
}

export function Network() {
  const ref = useRef<HTMLElement>(null);
  const { project } = useStage();
  useGSAP(() => {
    ScrollTrigger.create({
      trigger: ref.current, start: 'top 50%', end: 'bottom 50%',
      onToggle: (s) => setStage(s.isActive ? { scene: 'network' } : { project: null }),
    });
  }, { scope: ref });
  return (
    <section className="network onmap" id="infrastructure" ref={ref}>
      <div className="panel">
        <Split text="Trace a project" />
        <p>Select one. Cells within about 3 km of its schematic line light up. This shows proximity, not modelled price impact.</p>
        <ul className="projects" data-lenis-prevent>
          {PROJECTS.map((p) => (
            <li key={p.id}>
              <button aria-pressed={project === p.id} onClick={() => setStage({ project: project === p.id ? null : p.id, scene: 'network' })}>
                {project === p.id && <motion.i layoutId="proj" transition={SPRING} />}
                <span>{p.name}<small>{p.mode} · {p.planned}</small></span>
              </button>
            </li>
          ))}
        </ul>
        <p className="source">Source: 14 tracked MMR infrastructure projects. Map alignments come from FastAPI GET /api/v1/infrastructure/geojson when live, otherwise schematic facts.ts paths. Dates are planned, not confirmed openings.</p>
      </div>
    </section>
  );
}

const RISKS: { id: RiskLayer; name: string; body: string; field: keyof Hex }[] = [
  { id: 'flood', name: 'Monsoon flood', body: 'Terrain and water-history index. 0.50 and above is flagged high.', field: 'flood' },
  { id: 'delay', name: 'Builder delay', body: 'Share of MahaRERA projects that filed extensions.', field: 'delay' },
  { id: 'liquidity', name: 'Liquidity', body: 'Risk of being slow to sell, read with supply pressure.', field: 'liquidity' },
];

export function Risk({ data }: { data: Dataset }) {
  const ref = useRef<HTMLElement>(null);
  const { risk } = useStage();
  const [touched, setTouched] = useState(false);
  useGSAP(() => {
    ScrollTrigger.create({ trigger: ref.current, start: 'top 50%', end: 'bottom 50%', onToggle: (s) => s.isActive && setStage({ scene: 'risk' }) });
  }, { scope: ref });
  const active = RISKS.find((r) => r.id === risk)!;
  const worst = data.hexes
    .filter((h) => typeof h[active.field] === 'number')
    .sort((a, b) => (b[active.field] as number) - (a[active.field] as number))
    .slice(0, 5);
  return (
    <section className="riskzone onmap" id="risk" ref={ref}>
      <div className="panel">
        <Split text="Read the risk file" />
        <div className="tabs" role="tablist">
          {RISKS.map((r) => (
            <button key={r.id} role="tab" aria-selected={risk === r.id} onClick={() => { setTouched(true); setStage({ risk: r.id }); }}>
              {risk === r.id && <motion.i layoutId="risk" transition={SPRING} />}<span>{r.name}</span>
            </button>
          ))}
        </div>
        <motion.div key={risk} className="scan" initial={touched ? { clipPath: 'inset(0 0 100% 0)' } : false} animate={{ clipPath: 'inset(0 0 0% 0)' }} transition={{ duration: 0.7, ease: EASE.css }}>
          <p>{active.body}</p>
          {worst.length ? (
            <ol>{worst.map((h) => (
              <li key={h.h3_id}><button className="link" onClick={() => setStage({ selected: h.h3_id })}>{h.label}</button><b className="num">{(h[active.field] as number).toFixed(2)}</b></li>
            ))}</ol>
          ) : <p className="empty">No hexagon-level values for this layer. {data.status === 'live' ? 'The hexes response does not include this field.' : 'Start the API to see them.'}</p>}
        </motion.div>
        <p className="source">Estimated price effect of flood exposure p=0.98, delay p=0.91: no measurable discount.</p>
      </div>
    </section>
  );
}
