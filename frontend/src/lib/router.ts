import { useSyncExternalStore } from 'react';

export type PageId = 'home' | 'screener' | 'dossier' | 'matchmaker' | 'compare' | 'audit' | 'discovery';

export interface RouteState {
  page: PageId;
  param: string | null;
  query: URLSearchParams;
}

export interface MapFocus {
  highlightIds: string[];
  focusCenter: [number, number] | null;
  focusZoom: number | null;
  hubTarget: [number, number] | null;
  clickOpensDossier: boolean;
}

function parseHash(): RouteState {
  const raw = window.location.hash.replace(/^#/, '');
  if (!raw || !raw.startsWith('/')) {
    return { page: 'home', param: null, query: new URLSearchParams() };
  }
  const [pathPart, queryPart = ''] = raw.split('?');
  const segs = pathPart.split('/').filter(Boolean);
  const head = segs[0] ?? '';
  const query = new URLSearchParams(queryPart);
  if (head === 'screener' || head === 'dossier' || head === 'matchmaker' || head === 'compare' || head === 'audit' || head === 'discovery') {
    return { page: head, param: segs[1] ? decodeURIComponent(segs[1]) : null, query };
  }
  return { page: 'home', param: null, query };
}

let route: RouteState = parseHash();
const routeSubs = new Set<() => void>();

function syncRoute() {
  route = parseHash();
  routeSubs.forEach((fn) => fn());
}

window.addEventListener('hashchange', syncRoute);

export function navigate(path: string) {
  const next = path.startsWith('#') ? path : `#${path}`;
  if (window.location.hash === next) return;
  window.location.hash = next;
}

export function useRoute(): RouteState {
  return useSyncExternalStore(
    (cb) => {
      routeSubs.add(cb);
      return () => routeSubs.delete(cb);
    },
    () => route,
  );
}

/* Global Compare Tray (2 to 5 H3 IDs) */
let compareIds: string[] = [];
const cmpSubs = new Set<() => void>();

export function toggleCompare(h3Id: string) {
  if (compareIds.includes(h3Id)) {
    compareIds = compareIds.filter((id) => id !== h3Id);
  } else if (compareIds.length < 5) {
    compareIds = [...compareIds, h3Id];
  }
  cmpSubs.forEach((fn) => fn());
}

export function setCompareIds(ids: string[]) {
  compareIds = [...new Set(ids)].slice(0, 5);
  cmpSubs.forEach((fn) => fn());
}

export function useCompareIds(): string[] {
  return useSyncExternalStore(
    (cb) => {
      cmpSubs.add(cb);
      return () => cmpSubs.delete(cb);
    },
    () => compareIds,
  );
}

/* Map Focus bridge: lets workspace pages highlight hexes / fly camera without editing motion.ts */
let mapFocus: MapFocus = {
  highlightIds: [],
  focusCenter: null,
  focusZoom: null,
  hubTarget: null,
  clickOpensDossier: false,
};
const focusSubs = new Set<() => void>();

export function setMapFocus(patch: Partial<MapFocus>) {
  mapFocus = { ...mapFocus, ...patch };
  focusSubs.forEach((fn) => fn());
}

export function resetMapFocus() {
  setMapFocus({ highlightIds: [], focusCenter: null, focusZoom: null, hubTarget: null, clickOpensDossier: false });
}

export function useMapFocus(): MapFocus {
  return useSyncExternalStore(
    (cb) => {
      focusSubs.add(cb);
      return () => focusSubs.delete(cb);
    },
    () => mapFocus,
  );
}