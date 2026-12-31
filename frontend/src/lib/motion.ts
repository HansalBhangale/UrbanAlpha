import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { useGSAP } from '@gsap/react';
import { useSyncExternalStore } from 'react';

gsap.registerPlugin(ScrollTrigger, useGSAP);

/** Motion tokens. design.md documents these; change both together. */
export const EASE = { out: 'expo.out', inOut: 'power3.inOut', css: [0.16, 1, 0.3, 1] as const };
export const DUR = { micro: 0.18, ui: 0.45, reveal: 0.9, camera: 2.2 };
export const SPRING = { type: 'spring', stiffness: 260, damping: 26 } as const;
export const SPRING_SOFT = { type: 'spring', stiffness: 120, damping: 20 } as const;

export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const isMobile = () => window.matchMedia('(max-width: 800px)').matches;

/** What the single persistent map is currently showing. */
/** What the single persistent map is currently showing. */
export type Scene =
  | 'hero'
  | 'fair'
  | 'infra'
  | 'growth'
  | 'risk'
  | 'future'
  | 'network'
  | 'discovery'
  | 'cta'
  | 'off';
export type RiskLayer = 'flood' | 'delay' | 'liquidity';

export interface Stage {
  scene: Scene;
  year: number;
  project: string | null;
  risk: RiskLayer;
  selected: string | null;
}

let stage: Stage = { scene: 'hero', year: 2026, project: null, risk: 'flood', selected: null };
const listeners = new Set<() => void>();

export function setStage(patch: Partial<Stage>) {
  if (Object.entries(patch).every(([k, v]) => stage[k as keyof Stage] === v)) return;
  stage = { ...stage, ...patch };
  listeners.forEach((l) => l());
}

export const useStage = () =>
  useSyncExternalStore(
    (l) => { listeners.add(l); return () => { listeners.delete(l); }; },
    () => stage,
  );

export { gsap, ScrollTrigger, useGSAP };
