/**
 * The one WebGL map behind the whole app. Sections and pages never touch WebGL;
 * they call setStage() / setMapFocus() and this component updates camera + layers.
 */
import 'maplibre-gl/dist/maplibre-gl.css';
import { useEffect, useRef, useState } from 'react';
import * as maplibregl from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import { MapLibreOverlay } from '@deck.gl/maplibre';
import { PathLayer, ScatterplotLayer, TextLayer, ArcLayer } from '@deck.gl/layers';
import { H3HexagonLayer } from '@deck.gl/geo-layers';
import type { PickingInfo } from '@deck.gl/core';
import { CORRIDORS, HUBS, PROJECTS, type Project } from '../data/facts';
import { fetchSpillovers, inr, pct, type Dataset, type Hex } from '../lib/api';
import { platformApi } from '../lib/platformApi';
import { isMobile, reducedMotion, setStage, useStage, type Scene, type Stage } from '../lib/motion';
import { navigate, useMapFocus } from '../lib/router';
import { useRegionState } from '../lib/regionStore';
import {
  useDiscoveryMapState,
  type DiscoveryHexFeatureProps,
} from '../lib/discoveryApi';
maplibregl.setWorkerUrl(workerUrl);

type RGB = [number, number, number];
type RGBA = [number, number, number, number];

const C = {
  ink: [14, 20, 17] as RGB,
  bone: [236, 233, 222] as RGB,
  marigold: [255, 176, 0] as RGB,
  jade: [47, 191, 143] as RGB,
  vermilion: [232, 74, 47] as RGB,
  slate: [88, 104, 94] as RGB,
};

const CAMERA: Record<Exclude<Scene, 'off'>, { center: [number, number]; zoom: number; pitch: number; bearing: number }> = {
  hero: { center: [72.99, 19.17], zoom: 9.9, pitch: 52, bearing: -18 },
  fair: { center: [73.0, 19.17], zoom: 10.1, pitch: 30, bearing: 0 },
  infra: { center: [72.97, 19.13], zoom: 10.2, pitch: 48, bearing: 16 },
  growth: { center: [73.04, 19.2], zoom: 10.0, pitch: 60, bearing: -28 },
  risk: { center: [72.96, 19.2], zoom: 10.0, pitch: 20, bearing: 0 },
  future: { center: [73.02, 19.14], zoom: 10.0, pitch: 56, bearing: 24 },
  network: { center: [72.98, 19.14], zoom: 10.1, pitch: 40, bearing: -8 },
  discovery: { center: [76.45, 19.25], zoom: 6.25, pitch: 38, bearing: -6 },
  cta: { center: [72.99, 19.17], zoom: 9.6, pitch: 55, bearing: 30 },
};

/** Basemap palette documented in design.md §2 (no blue/purple). */
const BASEMAP = {
  background: '#0E1411',
  water: '#0A2723',
  green: '#131F17',
  roads: '#34423A',
  rail: '#55665B',
} as const;

const STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: { omt: { type: 'vector', url: 'https://tiles.openfreemap.org/planet' } },
  layers: [
    { id: 'bg', type: 'background', paint: { 'background-color': BASEMAP.background } },
    { id: 'water', type: 'fill', source: 'omt', 'source-layer': 'water', paint: { 'fill-color': BASEMAP.water } },
    { id: 'green', type: 'fill', source: 'omt', 'source-layer': 'landcover', paint: { 'fill-color': BASEMAP.green } },
    { id: 'roads', type: 'line', source: 'omt', 'source-layer': 'transportation', filter: ['in', ['get', 'class'], ['literal', ['motorway', 'trunk', 'primary', 'secondary']]], paint: { 'line-color': BASEMAP.roads, 'line-width': 0.8 } },
    { id: 'rail', type: 'line', source: 'omt', 'source-layer': 'transportation', filter: ['==', ['get', 'class'], 'rail'], paint: { 'line-color': BASEMAP.rail, 'line-width': 0.7, 'line-dasharray': [3, 2] } },
  ],
};

const mix = (a: RGB, b: RGB, t: number): RGB =>
  a.map((v, i) => Math.round(v + (b[i] - v) * Math.min(1, Math.max(0, t)))) as RGB;

function look(h: Hex, s: Stage): { color: RGB; alpha: number; height: number } {
  const flat = { color: C.slate, alpha: 125, height: 80 };
  switch (s.scene) {
    case 'hero':
    case 'cta':
    case 'growth': {
      if (h.rerate === null) return flat;
      const t = h.rerate / 22;
      return { color: mix(C.slate, C.marigold, t), alpha: 205, height: 200 + Math.max(0, h.rerate) * (s.scene === 'growth' ? 240 : 130) };
    }
    case 'fair': {
      if (h.gap === null) return flat;
      const color = h.gap >= 0 ? mix(C.slate, C.jade, h.gap / 10) : mix(C.slate, C.vermilion, -h.gap / 10);
      return { color, alpha: 195, height: 120 + Math.abs(h.gap) * 60 };
    }
    case 'future': {
      const value = s.year >= 2029 ? h.proj : h.q50;
      if (value === null) return flat;
      const t = s.year >= 2029 ? (h.rerate ?? 0) / 22 : 0;
      return { color: mix(C.slate, C.marigold, t), alpha: 200, height: value * 0.3 };
    }
    case 'risk': {
      const v = s.risk === 'flood' ? h.flood : s.risk === 'delay' ? h.delay : h.liquidity;
      if (v === null) return flat;
      return { color: mix(C.slate, s.risk === 'flood' ? C.vermilion : C.marigold, v / 0.6), alpha: 90 + v * 160, height: 100 + v * 4200 };
    }
    default:
      return flat;
  }
}

const near = (h: Hex, p: Project) =>
  p.path.some(([lng, lat]) => Math.hypot((h.center[0] - lng) * 105, (h.center[1] - lat) * 111) < 3);

function along(path: [number, number][], t: number): [number, number] {
  const n = path.length - 1;
  if (n <= 0) return path[0];
  const i = Math.min(n - 1, Math.floor(t * n));
  const f = t * n - i;
  return [path[i][0] + (path[i + 1][0] - path[i][0]) * f, path[i][1] + (path[i + 1][1] - path[i][1]) * f];
}

export default function MapStage({ data }: { data: Dataset }) {
  const { regionId, activeRegion } = useRegionState();
  const stage = useStage();
  const focus = useMapFocus();
  const disc = useDiscoveryMapState();
  const host = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const overlay = useRef<MapLibreOverlay | null>(null);
  const reveal = useRef(reducedMotion() ? 1 : 0);
  const [failed, setFailed] = useState(false);
  const [spill, setSpill] = useState<string[]>([]);
  const [liveProjects, setLiveProjects] = useState<Project[] | null>(null);

  // Pull real 14-corridor GeoJSON alignments from FastAPI when online
  useEffect(() => {
    if (data.status !== 'live') return;
    platformApi.infraGeo({ region: regionId })
      .then((fc) => {
        const mapped: Project[] = fc.features
          .filter((f) => f.properties.feature_type === 'corridor' && f.geometry.type === 'LineString')
          .map((f) => {
            const planned = f.properties.planned_open_q ?? '2029Q4';
            const modeLow = f.properties.mode.toLowerCase();
            return {
              id: f.properties.project_id,
              name: f.properties.project_name,
              mode: modeLow.includes('metro') ? 'Metro' : modeLow.includes('express') ? 'Expressway' : 'Other',
              planned,
              year: parseInt(planned.slice(0, 4), 10) || 2029,
              path: f.geometry.type === 'LineString' ? f.geometry.coordinates : [],
            } as Project;
          });
        setLiveProjects(mapped);
      })
      .catch(() => undefined);
  }, [data.status, regionId]);

  useEffect(() => {
    if (!host.current) return;
    try {
      const m = new maplibregl.Map({
        container: host.current, style: STYLE,
        center: [72.9, 19.0], zoom: 7.6, pitch: 0,
        attributionControl: false, scrollZoom: false, dragPan: !isMobile(), touchZoomRotate: false,
      });
      m.addControl(new maplibregl.AttributionControl({ compact: true, customAttribution: '© OpenStreetMap · OpenFreeMap' }));
      const o = new MapLibreOverlay({ interleaved: false, layers: [] });
      m.addControl(o);
      map.current = m;
      overlay.current = o;
      return () => { m.remove(); map.current = null; overlay.current = null; };
    } catch (e) {
      console.error(e);
      setFailed(true);
    }
  }, []);

  // Camera flight for scene OR workspace focusCenter
  useEffect(() => {
    const m = map.current;
    if (!m || stage.scene === 'off') return;
    const cam = CAMERA[stage.scene];
    const mobile = isMobile();
    const isStatewide = stage.scene === 'discovery';
    const useMmrPreset = regionId === 'mmr' || isStatewide;
    const regCam = activeRegion.camera;
    const center = focus.focusCenter ?? (useMmrPreset ? cam.center : regCam.center);
    const baseZoom = useMmrPreset ? cam.zoom : regCam.zoom;
    const zoom = (focus.focusZoom ?? baseZoom) - (mobile ? 0.7 : 0);
    const pitch = useMmrPreset ? cam.pitch : regCam.pitch;
    const bearing = useMmrPreset ? cam.bearing : regCam.bearing;
    const target = { center, zoom, pitch: mobile ? Math.min(pitch, 25) : pitch, bearing };
    const w = window.innerWidth;
    const side = stage.scene === 'risk' ? 'right' : stage.scene === 'cta' || stage.scene === 'future' ? null : 'left';
    const padding = { top: 0, bottom: mobile ? window.innerHeight * 0.35 : 0, left: 0, right: 0 };
    if (isStatewide && !mobile) {
      padding.left = disc.inspectMode ? Math.min(340, w * 0.24) : Math.min(560, w * 0.38);
      padding.top = 64;
    } else if (side && !mobile) {
      padding[side] = w * (stage.scene === 'hero' ? 0.32 : 0.28);
    }
    if (reducedMotion()) m.jumpTo({ ...target, padding });
    else m.flyTo({ ...target, padding, duration: focus.focusCenter ? 1400 : stage.scene === 'hero' ? 2400 : 1800, curve: 1.3, essential: false });
  }, [stage.scene, focus.focusCenter, focus.focusZoom, regionId, activeRegion, disc.inspectMode]);

  useEffect(() => {
    setSpill([]);
    if (!stage.selected || data.status !== 'live') return;
    let alive = true;
    fetchSpillovers(stage.selected).then((ids) => alive && setSpill(ids)).catch(() => undefined);
    return () => { alive = false; };
  }, [stage.selected, data.status]);

  useEffect(() => {
    if (!overlay.current) return;
    const still = reducedMotion();
    const mobile = isMobile();
    const start = performance.now();
    const allProjects = liveProjects ?? PROJECTS;
    const project = allProjects.find((p) => p.id === stage.project);
    const selected = data.hexes.find((h) => h.h3_id === stage.selected);
    const hlSet = new Set(focus.highlightIds);
    const hasHighlights = hlSet.size > 0;
    const showRoutes = stage.scene === 'infra' || stage.scene === 'network' || stage.scene === 'future' || stage.scene === 'hero';
    const routes = allProjects.filter((p) => stage.scene !== 'future' || p.year <= stage.year);

    if (stage.scene === 'discovery') {
      const hasSel = Boolean(disc.selectedClusterId);
      const discHover = ({ object, x, y }: PickingInfo<DiscoveryHexFeatureProps>) => {
        const el = tip.current;
        if (!el) return;
        if (!object) { el.style.opacity = '0'; return; }
        const probTxt = object.prob_2026_2030 !== null ? `${(object.prob_2026_2030 * 100).toFixed(1)}%` : 'no data';
        const catTxt = object.catalyst_uplift_pp !== null ? `+${object.catalyst_uplift_pp.toFixed(1)}pp` : '—';
        const builtTxt = object.dw_built_2026 !== null ? `${(object.dw_built_2026 * 100).toFixed(1)}%` : 'no data';
        el.style.opacity = '1';
        el.style.transform = `translate(${x + 14}px, ${y + 14}px)`;
        el.textContent =
          `${object.cluster_name ?? object.h3_res6}\n` +
          `${object.district} · ${object.archetype}\n` +
          `2026–30 prob ${probTxt}  Catalyst ${catTxt}\n` +
          `2026 built ${builtTxt}  ${object.is_net_new_cluster ? 'Net-new' : 'Expansion'}`;
      };

      const dKey = [disc.selectedClusterId ?? '', disc.hexes.length, disc.inspectMode];
      overlay.current?.setProps({
        layers: [
          new H3HexagonLayer<DiscoveryHexFeatureProps>({
            id: 'discovery-res6',
            data: disc.hexes,
            getHexagon: (h) => h.h3_res6,
            coverage: 0.88,
            extruded: !mobile,
            pickable: true,
            autoHighlight: true,
            highlightColor: [...C.bone, 110] as RGBA,
            getFillColor: (h) => {
              if (h.prob_2026_2030 === null) return [...C.slate, 120] as RGBA;
              const t = Math.min(1, Math.max(0, (h.prob_2026_2030 - 0.35) / 0.55));
              const isSel = hasSel && h.cluster_id === disc.selectedClusterId;
              const col = isSel ? C.marigold : mix(C.slate, C.marigold, t);
              const alpha = hasSel ? (isSel ? 245 : 70) : 215;
              return [...col, alpha] as RGBA;
            },
            getElevation: (h) => {
              const p = h.prob_2026_2030 ?? 0;
              const isSel = hasSel && h.cluster_id === disc.selectedClusterId;
              const scale = disc.inspectMode ? 0.45 : 0.65;
              return (1200 + p * 11000) * scale * (isSel ? 1.45 : 1);
            },
            updateTriggers: { getFillColor: dKey, getElevation: dKey },
            transitions: still ? {} : { getFillColor: 900, getElevation: 1100 },
            onHover: discHover,
            onClick: ({ object }) => {
              if (!object?.cluster_id) return;
              navigate(`/discovery/${encodeURIComponent(object.cluster_id)}`);
            },
          }),
          new TextLayer<{ name: string; at: [number, number] }>({
            id: 'discovery-label',
            data: !mobile && disc.selectedLabel ? [disc.selectedLabel] : [],
            getPosition: (d) => d.at,
            getText: (d) => d.name,
            characterSet: 'auto',
            getSize: 12,
            getPixelOffset: [0, -28],
            getColor: [...C.bone, 255] as RGBA,
            fontFamily: 'IBM Plex Mono, monospace',
            background: true,
            getBackgroundColor: [...C.ink, 230] as RGBA,
            backgroundPadding: [8, 4],
            parameters: { depthCompare: 'always' },
          }),
        ],
      });
      return;
    }

    const hover = ({ object, x, y }: PickingInfo<Hex>) => {
      const el = tip.current;
      if (!el) return;
      if (!object) { el.style.opacity = '0'; return; }
      el.style.opacity = '1';
      el.style.transform = `translate(${x + 14}px, ${y + 14}px)`;
      el.textContent = `${object.label}\nFair ${inr(object.q50)}  Ask ${inr(object.obs)}\nGap ${pct(object.gap)}  3-yr ${pct(object.rerate)}`;
    };

    const apply = (now: number) => {
      if (stage.scene === 'off' || document.hidden) return;
      if (data.hexes.length) reveal.current = still ? 1 : Math.min(1, reveal.current + 0.012);
      const t = still ? 0.5 : Math.max(0, now - start) / 1000;
      const [waveLng, waveLat] = activeRegion.camera.center;
      const wave = (h: Hex) => {
        if (reveal.current >= 0.999) return 1;
        const d = Math.hypot(h.center[0] - waveLng, h.center[1] - waveLat);
        return Math.min(1, Math.max(0, (reveal.current * 1.5 - d * 1.8) * 2.4));
      };
      const dim = (h: Hex) => {
        if (stage.scene === 'network' && project) return near(h, project) ? 1 : 0.18;
        if (hasHighlights) return hlSet.has(h.h3_id) ? 1 : 0.24;
        return 1;
      };
      const key = [stage.scene, stage.year, stage.risk, stage.project, stage.selected, focus.highlightIds.join(','), reveal.current];

      overlay.current?.setProps({
        layers: [
          new H3HexagonLayer<Hex>({
            id: 'hex', data: data.hexes, getHexagon: (h) => h.h3_id,
            coverage: 0.86, extruded: !mobile, pickable: stage.scene !== 'cta', autoHighlight: true,
            highlightColor: [...C.bone, 90] as RGBA,
            getFillColor: (h) => {
              if (hasHighlights && hlSet.has(h.h3_id) && focus.hubTarget) return [...C.marigold, 235] as RGBA;
              if (stage.scene === 'network' && project && near(h, project)) return [...C.marigold, 210 * wave(h)] as RGBA;
              const l = look(h, stage);
              return [...l.color, l.alpha * wave(h) * dim(h)] as RGBA;
            },
            getElevation: (h) => {
              const boost = h.h3_id === stage.selected || (hasHighlights && hlSet.has(h.h3_id)) ? 1.7 : 1;
              return look(h, stage).height * wave(h) * boost;
            },
            updateTriggers: { getFillColor: key, getElevation: key },
            transitions: still || reveal.current < 1 ? {} : { getFillColor: 900, getElevation: 1100 },
            onHover: hover,
            onClick: ({ object }) => {
              if (!object) { setStage({ selected: null }); return; }
              setStage({ selected: object.h3_id });
              if (focus.clickOpensDossier) navigate(`/dossier/${object.h3_id}`);
            },
          }),
          new PathLayer<Project>({
            id: 'routes', data: showRoutes ? routes : [], getPath: (p) => p.path,
            getColor: (p) => [...(p.mode === 'Metro' ? C.marigold : p.mode === 'Expressway' ? C.jade : C.bone), project && p.id !== project.id ? 60 : 230] as RGBA,
            getWidth: (p) => (p.id === stage.project ? 5 : 2.5), widthUnits: 'pixels', capRounded: true, jointRounded: true,
            updateTriggers: { getColor: stage.project, getWidth: stage.project },
          }),
          new ScatterplotLayer<{ at: [number, number] }>({
            id: 'particles',
            data: showRoutes && !mobile && !still ? routes.flatMap((p, i) => [0, 0.33, 0.66].map((o) => ({ at: along(p.path, (t * 0.22 + o + i * 0.13) % 1) }))) : [],
            getPosition: (d) => d.at, getRadius: 3, radiusUnits: 'pixels', getFillColor: [...C.bone, 255] as RGBA,
          }),
          new ScatterplotLayer<(typeof HUBS)[number]>({
            id: 'hubs', data: HUBS, getPosition: (h) => h.at, stroked: true, filled: false,
            getRadius: 6 + ((t * 8) % 12), radiusUnits: 'pixels', lineWidthUnits: 'pixels', getLineWidth: 1.5,
            getLineColor: [...C.bone, 255 - ((t * 8) % 12) * 18] as RGBA, updateTriggers: { getRadius: t },
          }),
          new ArcLayer<(typeof HUBS)[number]>({
            id: 'arcs', data: stage.scene === 'infra' ? HUBS : [], getSourcePosition: () => [72.975, 19.215],
            getTargetPosition: (h) => h.at, getSourceColor: [...C.marigold, 200] as RGBA, getTargetColor: [...C.bone, 120] as RGBA, getWidth: 1.5,
          }),
          new ArcLayer<Hex>({
            id: 'match-arcs',
            data: focus.hubTarget && hasHighlights ? data.hexes.filter((h) => hlSet.has(h.h3_id)) : [],
            getSourcePosition: (h) => h.center,
            getTargetPosition: () => focus.hubTarget ?? [0, 0],
            getSourceColor: [...C.marigold, 240] as RGBA,
            getTargetColor: [...C.bone, 200] as RGBA,
            getWidth: 2.5,
          }),
          new ArcLayer<Hex>({
            id: 'spill', data: selected && stage.scene === 'fair' ? data.hexes.filter((h) => spill.includes(h.h3_id)) : [],
            getSourcePosition: () => selected?.center ?? [0, 0], getTargetPosition: (h) => h.center,
            getSourceColor: [...C.bone, 255] as RGBA, getTargetColor: [...C.marigold, 255] as RGBA, getWidth: 3,
          }),
          new TextLayer<{ name: string; at: [number, number] }>({
            id: 'labels',
            data: mobile || reveal.current < 0.8 ? [] : stage.scene === 'infra' || stage.scene === 'network'
              ? HUBS : CORRIDORS.map((c) => ({ name: c.name, at: [c.lng, c.lat] as [number, number] })),
            getPosition: (d) => d.at, getText: (d) => d.name, characterSet: 'auto', getSize: 12,
            getColor: [...C.bone, 255] as RGBA, fontFamily: 'IBM Plex Mono, monospace',
            background: true, getBackgroundColor: [...C.ink, 215] as RGBA, backgroundPadding: [6, 3],
            parameters: { depthCompare: 'always' },
          }),
        ],
      });
    };

    if (still) {
      apply(start);
      return;
    }
    let frame = 0;
    let last = 0;
    const draw = (now: number) => {
      frame = requestAnimationFrame(draw);
      if (now - last < 33) return;
      last = now;
      apply(now);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [data, stage, spill, focus, liveProjects, regionId, activeRegion, disc]);

  return (
    <div
      className={`mapstage mapstage--${stage.scene}`}
      style={{ visibility: stage.scene === 'off' ? 'hidden' : 'visible' }}
      role="region"
      aria-label="Interactive map of hexagonal neighbourhoods across the Mumbai Metropolitan Region"
    >
      <div ref={host} className="mapstage__canvas" />
      <div ref={tip} className="maptip" role="status" aria-live="polite" />
      {failed && <p className="mapstage__fail">This browser could not start WebGL, so the map is unavailable.</p>}
    </div>
  );
}