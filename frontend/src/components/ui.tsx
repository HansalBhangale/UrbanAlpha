import { animate, motion, useInView, useMotionValue, useSpring } from 'motion/react';
import { useEffect, useRef, type ReactNode } from 'react';
import { EASE, SPRING, gsap, reducedMotion, useGSAP } from '../lib/motion';

/** M1 · Mask reveal: each word rises from behind a clipping edge. */
export function Split({ text, as: Tag = 'h2', delay = 0 }: { text: string; as?: 'h1' | 'h2' | 'h3'; delay?: number }) {
  const ref = useRef<HTMLHeadingElement>(null);
  useGSAP(() => {
    if (reducedMotion()) return;
    gsap.from(ref.current!.querySelectorAll('.w > span'), {
      yPercent: 115, rotate: 4, duration: 0.9, ease: EASE.out, stagger: 0.055, delay,
      scrollTrigger: { trigger: ref.current, start: 'top 85%' },
    });
  }, { scope: ref });
  return (
    <Tag ref={ref} aria-label={text}>
      {text.split(' ').map((w, i) => (
        <span className="w" key={i} aria-hidden="true"><span>{w}&nbsp;</span></span>
      ))}
    </Tag>
  );
}

/** M2 · Count-up, fires once when visible. */
export function Count({ to, digits = 0, prefix = '', suffix = '' }: { to: number; digits?: number; prefix?: string; suffix?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const seen = useInView(ref, { once: true });
  useEffect(() => {
    if (!seen) return;
    const write = (v: number) => {
      if (ref.current) ref.current.textContent = prefix + v.toLocaleString('en-IN', { minimumFractionDigits: digits, maximumFractionDigits: digits }) + suffix;
    };
    if (reducedMotion()) { write(to); return; }
    const a = animate(0, to, { duration: 1.4, ease: EASE.css, onUpdate: write });
    return () => a.stop();
  }, [seen, to, digits, prefix, suffix]);
  return <span ref={ref} className="num">{prefix}0{suffix}</span>;
}

/** M3 · Magnetic button: leans toward the pointer and springs back. */
export function Magnetic({ children, href, ghost }: { children: ReactNode; href: string; ghost?: boolean }) {
  const x = useSpring(useMotionValue(0), SPRING);
  const y = useSpring(useMotionValue(0), SPRING);
  return (
    <motion.a
      href={href} className={ghost ? 'btn btn--ghost' : 'btn'} style={{ x, y }} whileTap={{ scale: 0.96 }}
      onPointerMove={(e) => {
        if (e.pointerType !== 'mouse' || reducedMotion()) return;
        const r = e.currentTarget.getBoundingClientRect();
        x.set((e.clientX - r.left - r.width / 2) * 0.25);
        y.set((e.clientY - r.top - r.height / 2) * 0.35);
      }}
      onPointerLeave={() => { x.set(0); y.set(0); }}
    >
      <span className="btn__label" data-text={typeof children === 'string' ? children : undefined}><span>{children}</span></span>
    </motion.a>
  );
}

/** M4 · 3D tilt, at most 7 degrees. */
export function Tilt({ children, className = '' }: { children: ReactNode; className?: string }) {
  const rx = useSpring(useMotionValue(0), SPRING);
  const ry = useSpring(useMotionValue(0), SPRING);
  return (
    <motion.div
      className={`tilt ${className}`} style={{ rotateX: rx, rotateY: ry, transformPerspective: 900 }}
      onPointerMove={(e) => {
        if (e.pointerType !== 'mouse' || reducedMotion()) return;
        const r = e.currentTarget.getBoundingClientRect();
        ry.set(((e.clientX - r.left) / r.width - 0.5) * 14);
        rx.set(-((e.clientY - r.top) / r.height - 0.5) * 14);
      }}
      onPointerLeave={() => { rx.set(0); ry.set(0); }}
    >
      {children}
    </motion.div>
  );
}

/** M5 · Hexagon reticle that trails the pointer. */
export function Cursor() {
  const reduced = reducedMotion();
  const x = useMotionValue(-100);
  const y = useMotionValue(-100);
  const sx = useSpring(x, { stiffness: 500, damping: 40 });
  const sy = useSpring(y, { stiffness: 500, damping: 40 });
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (reduced) return;
    const move = (e: PointerEvent) => {
      x.set(e.clientX - 17); y.set(e.clientY - 17);
      ref.current?.classList.toggle('is-hot', !!(e.target as Element).closest('a,button,input'));
    };
    window.addEventListener('pointermove', move);
    return () => window.removeEventListener('pointermove', move);
  }, [x, y, reduced]);
  if (reduced) return null;
  return (
    <motion.div className="cursor" ref={ref} style={{ x: sx, y: sy }} aria-hidden="true">
      <svg viewBox="0 0 34 34"><path d="M17 2 30 9.5v15L17 32 4 24.5v-15Z" /></svg>
    </motion.div>
  );
}
