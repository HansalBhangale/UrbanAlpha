/** Methodology pipeline, price firewall, benchmarks and closing scene. */
import { AnimatePresence, motion } from 'motion/react';
import { useRef, useState } from 'react';
import { Count, Magnetic, Split, Tilt } from '../components/ui';
import { BENCH, TIERS } from '../data/facts';
import { EASE, SPRING, ScrollTrigger, gsap, reducedMotion, setStage, useGSAP } from '../lib/motion';

const STEPS = [
  { name: 'Physical data', body: 'Sentinel-2 imagery, night lights, OSM amenities, OSRM drive times, MahaRERA records, terrain.' },
  { name: 'Spatial panel', body: '209 H3 cells across 32 quarters: 6,688 rows joined by a changing transit graph.' },
  { name: 'Fair-value engine', body: 'CatBoost quantiles blended 50/50 with ST-GATv2, then hex-grouped conformal calibration.' },
  { name: 'Boom engine', body: 'Replay scheduled openings known at the time, then re-rate with trees that never trained on that hex.' },
  { name: 'Intelligence', body: 'Orthogonal DML for causal effects, flood and liquidity flags, one tier per hexagon.' },
];

export function Methodology() {
  const ref = useRef<HTMLElement>(null);
  const [open, setOpen] = useState(0);
  useGSAP(() => {
    if (reducedMotion()) return;
    // M11 · spine draws with scroll
    gsap.from('.pipe__spine', { scaleY: 0, transformOrigin: 'top', ease: 'none', scrollTrigger: { trigger: '.pipe', start: 'top 70%', end: 'bottom 60%', scrub: true } });
    // M12 · firewall: features pass into the model, prices strike the wall and fall back
    const tl = gsap.timeline({ repeat: -1, paused: true });
    tl.fromTo('.fw-feature', { attr: { cx: 40 }, opacity: 1 }, { attr: { cx: 470 }, duration: 2.2, ease: 'power1.inOut', stagger: { each: 0.35, repeat: 1 } }, 0)
      .fromTo('.fw-price', { attr: { cx: 760 }, opacity: 1 }, { attr: { cx: 588 }, duration: 1.3, ease: 'power2.in', stagger: 0.5 }, 0)
      .to('.fw-price', { attr: { cx: 660 }, opacity: 0, duration: 0.7, ease: 'power2.out', stagger: 0.5 }, 1.3)
      .to('.fw-wall', { fill: 'var(--marigold)', duration: 0.15, yoyo: true, repeat: 1, repeatDelay: 0.1 }, 1.3);
    ScrollTrigger.create({ trigger: '.firewall', start: 'top 90%', end: 'bottom 10%', onToggle: (s) => (s.isActive ? tl.play() : tl.pause()) });
  }, { scope: ref });

  return (
    <section className="solid paper" id="methodology" ref={ref} data-scene="off">
      <Split text="From pixels and roads to a price range." />
      <ol className="pipe">
        <div className="pipe__spine" />
        {STEPS.map((s, i) => (
          <motion.li key={s.name} initial={{ opacity: 0, x: 40 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ once: true, amount: 0.8 }} transition={SPRING}>
            <button aria-expanded={open === i} onClick={() => setOpen(i)} onPointerEnter={() => setOpen(i)}>{s.name}</button>
            <AnimatePresence initial={false}>
              {open === i && <motion.p initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.45, ease: EASE.css }}>{s.body}</motion.p>}
            </AnimatePresence>
          </motion.li>
        ))}
      </ol>
      <h3>Listing prices stay on the far side of the wall</h3>
      <p>Physical signals feed the model. Listing prices are used only as training targets and for checking the answers.</p>
      <svg className="firewall" viewBox="0 0 800 220" role="img" aria-label="Physical features flow into the model. Listing prices are blocked at a wall and used only for evaluation.">
        <path className="fw-lane" d="M30 110H470M590 110H770" />
        {[0, 1, 2, 3, 4].map((i) => <circle key={i} className="fw-feature" cx={40 + i * 80} cy={110 + ((i % 3) - 1) * 24} r="8" />)}
        {[0, 1, 2].map((i) => <circle key={i} className="fw-price" cx={640 + i * 50} cy={86 + i * 24} r="8" />)}
        <rect x="470" y="70" width="90" height="80" className="fw-model" /><text x="515" y="115" textAnchor="middle" className="fw-on">model</text>
        <rect x="568" y="20" width="12" height="180" className="fw-wall" />
        <text x="30" y="40">physical features</text><text x="770" y="40" textAnchor="end">listing prices</text>
      </svg>
    </section>
  );
}

type Key = keyof typeof BENCH;

export function Benchmarks() {
  const [key, setKey] = useState<Key>('spatial');
  const set = BENCH[key];
  return (
    <section className="solid" id="benchmarks" data-scene="off">
      <Split text="Tested four ways. Reported separately." />
      <div className="tabs" role="tablist">
        {(Object.keys(BENCH) as Key[]).map((k) => (
          <button key={k} role="tab" aria-selected={key === k} onClick={() => setKey(k)}>
            {key === k && <motion.i layoutId="bench" transition={SPRING} />}<span>{BENCH[k].tab}</span>
          </button>
        ))}
      </div>
      <AnimatePresence mode="wait">
        <motion.div key={key} initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -24 }} transition={{ duration: 0.3 }}>
          <p className="lede">{set.note}</p>
          <div className="metrics">
            {set.metrics.map((m, i) => (
              <Tilt className="metric" key={m.label}>
                <strong><Count to={m.value} digits={m.digits} suffix={m.suffix} /></strong>
                <span>{m.label}</span>
                <i><motion.b initial={{ scaleX: 0 }} whileInView={{ scaleX: m.fill }} viewport={{ once: true }} transition={{ duration: 1.2, delay: i * 0.1, ease: EASE.css }} /></i>
              </Tilt>
            ))}
          </div>
        </motion.div>
      </AnimatePresence>
      <h3>How the 209 cells split today</h3>
      <div className="tiers">
        {TIERS.map((t, i) => (
          <motion.div key={t.name} style={{ flexGrow: t.n }} initial={{ scaleY: 0 }} whileInView={{ scaleY: 1 }} viewport={{ once: true }} whileHover={{ flexGrow: t.n + 50 }} transition={{ ...SPRING, delay: i * 0.07 }} tabIndex={0}>
            <b className="num">{t.n}</b><span>{t.name}</span>
          </motion.div>
        ))}
      </div>
    </section>
  );
}

export function Closing() {
  const ref = useRef<HTMLElement>(null);
  useGSAP(() => {
    ScrollTrigger.create({ trigger: ref.current, start: 'top 75%', onEnter: () => setStage({ scene: 'cta', project: null }), onEnterBack: () => setStage({ scene: 'cta' }) });
  }, { scope: ref });
  return (
    <section className="closing onmap" ref={ref}>
      <Split text="Stop guessing. Start analysing." />
      <p className="lede">Discover where MMR is growing, what properties are worth and which risks the market overlooks.</p>
      <Magnetic href="#intelligence">Explore UrbanAlpha</Magnetic>
      <p className="source">A neighbourhood-level research tool, not financial advice. It does not replace a site visit, building inspection or title check. Built for 3 to 4 year holds in outer MMR.</p>
    </section>
  );
}
