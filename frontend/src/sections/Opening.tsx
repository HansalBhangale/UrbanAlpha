import { motion } from 'motion/react';
import { useRef } from 'react';
import { Count, Magnetic, Split, Tilt } from '../components/ui';
import { CORRIDORS, STATS } from '../data/facts';
import type { Dataset } from '../lib/api';
import { SPRING_SOFT, gsap, reducedMotion, useGSAP } from '../lib/motion';

export function Hero({ data, retry }: { data: Dataset; retry: () => void }) {
  const ref = useRef<HTMLElement>(null);
  useGSAP(() => {
    if (reducedMotion()) return;
    gsap.from('.hero__fade', { opacity: 0, y: 24, duration: 0.9, stagger: 0.12, delay: 1.5, ease: 'expo.out' });
    gsap.to('.hero__copy', { yPercent: -18, opacity: 0, ease: 'none', scrollTrigger: { trigger: ref.current, start: 'top top', end: 'bottom 30%', scrub: true } });
  }, { scope: ref });

  return (
    <section className="hero onmap" ref={ref} data-scene="hero" id="top">
      <div className="hero__copy">
        <Split as="h1" delay={0.6} text="Find the next growth corridor before the market does." />
        <p className="hero__fade lede">An independent real-estate intelligence engine uncovering fair value, future growth and hidden risks across the Mumbai Metropolitan Region.</p>
        <div className="hero__fade row">
          <Magnetic href="#intelligence">Explore UrbanAlpha</Magnetic>
          <Magnetic href="#methodology" ghost>Discover the methodology</Magnetic>
        </div>
      </div>
      <motion.div className="hero__stats" initial={{ opacity: 0, x: 60 }} animate={{ opacity: 1, x: 0 }} transition={{ ...SPRING_SOFT, delay: 2 }}>
        <Tilt className="panel">
          {STATS.map((s) => (
            <div className="stat" key={s.label}><strong><Count to={s.value} /></strong><span>{s.label}</span></div>
          ))}
        </Tilt>
        <p className="source" role="status">
          {data.status === 'loading' && 'Connecting to the API…'}
          {data.status === 'live' && <><b className="dot dot--live" />Live API · {data.hexes.length} hexagons</>}
          {data.status === 'snapshot' && <><b className="dot" />API offline. Schematic grid with README corridor medians. <button className="link" onClick={retry}>Retry</button></>}
        </p>
      </motion.div>
      <div className="ticker" aria-hidden="true">
        <div>
          {[...CORRIDORS, ...CORRIDORS].map((c, i) => (
            <span key={i}>{c.name} <em className="num">+{c.rerate.toFixed(1)}%</em> median 3-year re-rating, model estimate</span>
          ))}
        </div>
      </div>
    </section>
  );
}

const PROBLEMS = [
  { n: 'Asking prices run hot', body: 'Portals average what sellers ask. One ambitious launch can drag a whole neighbourhood’s apparent value upward.', art: 'bars' },
  { n: '“Metro coming soon”', body: 'Announcements enter the sales pitch years before anything opens. In our causal estimates, the measurable jump comes with opening.', art: 'line' },
  { n: 'Risk nobody discounts', body: 'Flood-prone and delay-prone pockets show no meaningful asking-price discount compared with safer ones.', art: 'wave' },
] as const;

function Art({ kind }: { kind: 'bars' | 'line' | 'wave' }) {
  return (
    <svg viewBox="0 0 320 150" className="art" aria-hidden="true">
      {kind === 'bars' && [40, 55, 48, 62, 130, 50].map((h, i) => (
        <rect key={i} className="grow" x={12 + i * 50} y={145 - h} width="34" height={h} fill={i === 4 ? 'var(--vermilion)' : 'var(--slate)'} />
      ))}
      {kind === 'line' && (<>
        <path className="draw" d="M8 130 C40 60 70 55 100 70 S180 95 230 88 L232 40 L312 34" />
        <path className="draw draw--dim" d="M100 10v135M230 10v135" />
        <text x="104" y="20">announced</text><text x="236" y="20">open</text>
      </>)}
      {kind === 'wave' && (<>
        {[20, 70, 120, 170, 220, 270].map((x, i) => <rect key={x} x={x} y={60 - (i % 3) * 14} width="30" height={90 + (i % 3) * 14} fill="var(--slate)" />)}
        <path className="flood" d="M0 112 q20 -10 40 0 t40 0 t40 0 t40 0 t40 0 t40 0 t40 0 t40 0 V150 H0Z" />
      </>)}
    </svg>
  );
}

/** M7 · Pinned horizontal story (desktop). Stacks vertically on mobile and reduced motion. */
export function Problem() {
  const ref = useRef<HTMLElement>(null);
  useGSAP(() => {
    const mm = gsap.matchMedia();
    mm.add('(min-width: 801px) and (prefers-reduced-motion: no-preference)', () => {
      const track = ref.current!.querySelector<HTMLElement>('.track')!;
      const distance = () => track.scrollWidth - window.innerWidth;
      const slide = gsap.to(track, {
        x: () => -distance(), ease: 'none',
        scrollTrigger: { trigger: ref.current, pin: true, scrub: 0.6, end: () => `+=${distance()}`, invalidateOnRefresh: true },
      });
      gsap.utils.toArray<HTMLElement>('.problem').forEach((card) => {
        const at = { trigger: card, containerAnimation: slide, start: 'left 85%', end: 'left 35%', scrub: true };
        const grow = card.querySelectorAll('.grow');
        if (grow.length) gsap.from(grow, { scaleY: 0, transformOrigin: 'bottom', stagger: 0.1, scrollTrigger: at });
        const draw = card.querySelectorAll('.draw:not(.draw--dim)');
        if (draw.length) gsap.fromTo(draw, { strokeDasharray: 600, strokeDashoffset: 600 }, { strokeDashoffset: 0, scrollTrigger: at });
        const flood = card.querySelector('.flood');
        if (flood) gsap.from(flood, { y: 60, scrollTrigger: at });
      });
    });
  }, { scope: ref });

  return (
    <section className="solid paper problems" ref={ref} data-scene="off">
      <div className="track">
        <div className="problem problem--intro">
          <Split text="Three things a listing will not tell you." />
          <p>Scroll to walk through them.</p>
        </div>
        {PROBLEMS.map((p) => (
          <article className="problem" key={p.n}>
            <Art kind={p.art} />
            <h3>{p.n}</h3>
            <p>{p.body}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
