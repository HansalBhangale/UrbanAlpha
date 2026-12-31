import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Count, Magnetic, Split } from '../components/ui';
import {
  discoveryApi,
  fmtNodeCode,
  resetDiscoveryMapState,
  setDiscoveryMapState,
  type DiscoveredCluster,
  type DiscoveryClusterDetailResponse,
  type DiscoveryHexFeatureProps,
  type DiscoverySort,
  type DiscoverySummaryResponse,
  type DiscoveryTier,
  type DistrictRollup,
} from '../lib/discoveryApi';
import { EASE, SPRING, SPRING_SOFT, reducedMotion, setStage } from '../lib/motion';
import { navigate, resetMapFocus, setMapFocus } from '../lib/router';
import { useRegionState } from '../lib/regionStore';

type ProofTab = 'landmarks' | 'drivers';

const TIERS: { id: DiscoveryTier; label: string; note: string }[] = [
  {
    id: 'all',
    label: 'All tiers',
    note: 'Both early greenfield pockets and active metro spillover belts across all 36 Maharashtra districts.',
  },
  {
    id: 'greenfield_frontier',
    label: 'Greenfield frontier',
    note: 'Early-stage land (2026 built-up below 22%) showing pre-takeoff nightlight, clearing, and corridor momentum.',
  },
  {
    id: 'active_expansion',
    label: 'Active expansion',
    note: 'Mid-density growth rings (22%–55% built-up) absorbing immediate industrial and residential spillover.',
  },
];

const SORTS: { id: DiscoverySort; label: string }[] = [
  { id: 'rank', label: 'Prominence' },
  { id: 'prob', label: 'Takeoff prob' },
  { id: 'catalyst', label: 'Catalyst uplift' },
  { id: 'area', label: 'Footprint' },
];

const fmtPct = (v: number | null | undefined, digits = 1): string =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(digits)}%`;

const fmtNum = (v: number | null | undefined, digits = 2): string =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : v.toFixed(digits);

interface RegionDistrictFilter {
  value: string;
  label: string;
  isMulti: boolean;
}

function regionToDistrictFilter(regionId: string): RegionDistrictFilter {
  const key = regionId.toLowerCase();
  if (key.includes('mmr') || key.includes('mumbai')) {
    return {
      value: 'Mumbai,Thane,Raigad,Palghar',
      label: 'MMR (Mumbai · Thane · Raigad · Palghar)',
      isMulti: true,
    };
  }
  if (key.includes('pune') || key.includes('pmr')) {
    return { value: 'Pune', label: 'Pune', isMulti: false };
  }
  if (key.includes('nagpur') || key.includes('nmr')) {
    return { value: 'Nagpur', label: 'Nagpur', isMulti: false };
  }
  if (key.includes('nashik')) {
    return { value: 'Nashik', label: 'Nashik', isMulti: false };
  }
  if (key.includes('sambhaji') || key.includes('aurangabad') || key.includes('csn')) {
    return { value: 'Chhatrapati Sambhajinagar', label: 'Chhatrapati Sambhajinagar', isMulti: false };
  }
  return { value: '', label: 'All 36 districts', isMulti: false };
}

export function DiscoveryPage({ initialClusterId }: { initialClusterId: string | null }) {
  const [summary, setSummary] = useState<DiscoverySummaryResponse | null>(null);
  const [clusters, setClusters] = useState<DiscoveredCluster[]>([]);
  const [hexes, setHexes] = useState<DiscoveryHexFeatureProps[]>([]);
  const [districts, setDistricts] = useState<DistrictRollup[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(initialClusterId);
  const [selectedDetail, setSelectedDetail] = useState<DiscoveryClusterDetailResponse | null>(null);

  const { regionId, activeRegion } = useRegionState();
  const regionFilter = useMemo(() => regionToDistrictFilter(regionId), [regionId]);
  const skipInitialRegionSync = useRef(Boolean(initialClusterId));

  // Filters (pre-filtered to active navbar region unless deep-linked to a specific cluster)
  const [tier, setTier] = useState<DiscoveryTier>('all');
  const [netNewOnly, setNetNewOnly] = useState(false);
  const [archetype, setArchetype] = useState('');
  const [district, setDistrict] = useState(() => (initialClusterId ? '' : regionFilter.value));
  const [sortBy, setSortBy] = useState<DiscoverySort>('rank');
  const [showAll, setShowAll] = useState(false);
  const [proofTab, setProofTab] = useState<ProofTab>('landmarks');
  const [inspectMode, setInspectMode] = useState(false);
  const [mapZoom, setMapZoom] = useState(9.0);

  // Network state
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  const activeTier = TIERS.find((t) => t.id === tier)!;

  // Activate single-WebGL statewide discovery scene
  useEffect(() => {
    setStage({ scene: 'discovery', project: null, selected: null });
    return () => {
      resetDiscoveryMapState();
      resetMapFocus();
    };
  }, []);

  // Sync Discovery filter & map camera whenever the top-nav Region Switcher changes
  useEffect(() => {
    if (skipInitialRegionSync.current) {
      skipInitialRegionSync.current = false;
      return;
    }
    setDistrict(regionFilter.value);
    setSelectedId(null);
    if (regionFilter.value) {
      setMapFocus({
        focusCenter: activeRegion.camera.center,
        focusZoom: 8.3,
      });
    } else {
      resetMapFocus();
    }
  }, [regionId, regionFilter.value, activeRegion]);

  // Sync URL hash parameter (/discovery/MH-GF-001)
  useEffect(() => {
    if (initialClusterId) {
      setSelectedId(initialClusterId);
    }
  }, [initialClusterId]);

  // Fetch statewide summary & 36-district rollup
  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErr(null);

    Promise.all([discoveryApi.summary(), discoveryApi.districts()])
      .then(([sum, dist]) => {
        if (!alive) return;
        setSummary(sum);
        setDistricts(dist.districts);
      })
      .catch((e) => {
        if (!alive) return;
        setErr(e instanceof Error ? e.message : 'Discovery API is offline.');
      })
      .finally(() => {
        if (alive) setLoading(false);
      });

    return () => {
      alive = false;
    };
  }, [attempt]);

  // Fetch filtered clusters & Res-6 hexes
  useEffect(() => {
    let alive = true;
    Promise.all([
      discoveryApi.clusters({
        tier,
        net_new_only: netNewOnly,
        archetype: archetype || undefined,
        district: district || undefined,
        sort_by: sortBy,
        limit: 150,
      }),
      discoveryApi.geojson({
        tier,
        clustered_only: true,
        net_new_only: netNewOnly,
        district: district || undefined,
        limit: 600,
      }),
    ])
      .then(([cluRes, gjRes]) => {
        if (!alive) return;
        setClusters(cluRes.clusters);
        setHexes(gjRes.features.map((f) => f.properties));
        setErr(null);
      })
      .catch((e) => {
        if (!alive) return;
        setErr(e instanceof Error ? e.message : 'Could not load statewide discovery layers.');
      });

    return () => {
      alive = false;
    };
  }, [tier, netNewOnly, archetype, district, sortBy, attempt]);

  // Keep dossier synced to the active filter set (switch to top match if current selection is filtered out)
  useEffect(() => {
    if (clusters.length === 0) {
      setSelectedId(null);
      return;
    }
    const stillVisible = selectedId && clusters.some((c) => c.cluster_id === selectedId);
    if (!stillVisible) {
      setSelectedId(clusters[0].cluster_id);
    }
  }, [clusters, selectedId]);

  // Fetch per-hex cluster drill-down
  useEffect(() => {
    if (!selectedId) {
      setSelectedDetail(null);
      return;
    }
    let alive = true;
    discoveryApi
      .clusterDetail(selectedId)
      .then((det) => {
        if (!alive) return;
        setSelectedDetail(det);
      })
      .catch(() => {
        if (!alive) return;
        setSelectedDetail(null);
      });
    return () => {
      alive = false;
    };
  }, [selectedId]);

  // Client-side archetype filter for the Res-6 hex layer + push into MapStage
  const visibleHexes = useMemo(() => {
    if (!archetype) return hexes;
    const needle = archetype.toLowerCase();
    return hexes.filter((h) => String(h.archetype ?? '').toLowerCase().includes(needle));
  }, [hexes, archetype]);

  const selectedCluster = useMemo(
    () =>
      clusters.find((c) => c.cluster_id === selectedId) ??
      selectedDetail?.cluster ??
      null,
    [clusters, selectedId, selectedDetail],
  );

  const selectedIndex = useMemo(
    () => clusters.findIndex((c) => c.cluster_id === selectedId),
    [clusters, selectedId],
  );

  useEffect(() => {
    setDiscoveryMapState({
      hexes: visibleHexes,
      selectedClusterId: selectedId,
      selectedLabel: selectedCluster
        ? {
            name: `${selectedCluster.name} · ${fmtPct(selectedCluster.mean_prob_2026_2030)}`,
            at: [selectedCluster.centroid_lon, selectedCluster.centroid_lat],
          }
        : null,
      inspectMode,
    });
  }, [visibleHexes, selectedId, selectedCluster, inspectMode]);

  const focusClusterOnMap = (clu: DiscoveredCluster, scrollToTop: boolean) => {
    const nextZoom = 9.0;
    setSelectedId(clu.cluster_id);
    setInspectMode(true);
    setMapZoom(nextZoom);
    navigate(`/discovery/${encodeURIComponent(clu.cluster_id)}`);
    setMapFocus({
      focusCenter: [clu.centroid_lon, clu.centroid_lat],
      focusZoom: nextZoom,
    });
    if (scrollToTop) {
      window.scrollTo({ top: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
    }
  };

  const stepCluster = (delta: -1 | 1) => {
    if (clusters.length === 0) return;
    const baseIdx = selectedIndex >= 0 ? selectedIndex : 0;
    const nextIdx = (baseIdx + delta + clusters.length) % clusters.length;
    focusClusterOnMap(clusters[nextIdx], false);
  };

  const nudgeZoom = (delta: number) => {
    const next = Math.min(11.5, Math.max(6.2, Number((mapZoom + delta).toFixed(1))));
    setMapZoom(next);
    if (selectedCluster) {
      setMapFocus({
        focusCenter: [selectedCluster.centroid_lon, selectedCluster.centroid_lat],
        focusZoom: next,
      });
    } else {
      setMapFocus({ focusZoom: next });
    }
  };

  const inspectClusterDossier = (clu: DiscoveredCluster) => {
    setSelectedId(clu.cluster_id);
    navigate(`/discovery/${encodeURIComponent(clu.cluster_id)}`);
    setMapFocus({
      focusCenter: [clu.centroid_lon, clu.centroid_lat],
      focusZoom: 8.7,
    });
    document
      .getElementById('disc-dossier')
      ?.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth' });
  };

  const handleResetView = () => {
    setTier('all');
    setNetNewOnly(false);
    setArchetype('');
    setDistrict('');
    setSortBy('rank');
    setSelectedId(null);
    setInspectMode(false);
    setMapZoom(6.25);
    resetMapFocus();
    navigate('/discovery');
    window.scrollTo({ top: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  };

  const btAll = summary?.backtest.statewide_all;
  const btGf = summary?.backtest.greenfield_frontier_only;
  const netNewTotal =
    (summary?.counts.greenfield_net_new ?? 0) + (summary?.counts.expansion_net_new ?? 0);
  const shownClusters = showAll ? clusters : clusters.slice(0, 24);
  const still = reducedMotion();

  return (
    <div className="page">
      {/* 1. ONMAP HERO — switches between slimmer overview card & unobstructed Map Inspect Dock */}
      <section className={`onmap pagehero ${inspectMode ? 'pagehero--inspect' : ''}`}>
        <AnimatePresence mode="wait">
          {inspectMode ? (
            <motion.div
              key="disc-dock"
              className="panel disc-dock"
              initial={still ? false : { opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              exit={still ? undefined : { opacity: 0, y: 12 }}
              transition={SPRING_SOFT}
            >
              <div className="disc-dock__head">
                <p className="eyebrow num" style={{ margin: 0 }}>
                  MAP INSPECT · {selectedCluster?.cluster_id ?? 'STATEWIDE'}
                  {selectedIndex >= 0 ? ` (${selectedIndex + 1}/${clusters.length})` : ''}
                </p>
                <button
                  type="button"
                  className="link num"
                  style={{ fontSize: '0.75rem' }}
                  onClick={() => setInspectMode(false)}
                >
                  Show overview
                </button>
              </div>

              {selectedCluster ? (
                <>
                  <h2 className="disc-dock__title">{selectedCluster.name}</h2>
                  <p className="source" style={{ marginTop: '0.25rem' }}>
                    {selectedCluster.district} · {selectedCluster.archetype}
                  </p>

                  <dl className="disc-dock__stats">
                    <div>
                      <dt>2026–30 prob</dt>
                      <dd className="num" style={{ color: 'var(--marigold)' }}>
                        {fmtPct(selectedCluster.mean_prob_2026_2030)}
                      </dd>
                    </div>
                    <div>
                      <dt>Catalyst</dt>
                      <dd className="num" style={{ color: 'var(--jade)' }}>
                        +{selectedCluster.mean_catalyst_uplift_pp.toFixed(1)}pp
                      </dd>
                    </div>
                    <div>
                      <dt>Built 2026</dt>
                      <dd className="num">{fmtPct(selectedCluster.mean_dw_built_2026)}</dd>
                    </div>
                    <div>
                      <dt>Footprint</dt>
                      <dd className="num">{Math.round(selectedCluster.area_km2)} km²</dd>
                    </div>
                  </dl>
                </>
              ) : (
                <p className="source">Drag to pan across Maharashtra. Click any Res-6 column to inspect.</p>
              )}

              <div className="disc-dock__bar">
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  style={{ color: 'var(--bone)' }}
                  onClick={() => stepCluster(-1)}
                  disabled={clusters.length <= 1}
                >
                  ← Prev
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  style={{ color: 'var(--bone)' }}
                  onClick={() => stepCluster(1)}
                  disabled={clusters.length <= 1}
                >
                  Next →
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm num"
                  style={{ color: 'var(--bone)' }}
                  onClick={() => nudgeZoom(0.9)}
                  aria-label="Zoom in"
                >
                  +
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm num"
                  style={{ color: 'var(--bone)' }}
                  onClick={() => nudgeZoom(-0.9)}
                  aria-label="Zoom out"
                >
                  −
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  style={{ color: 'var(--bone)' }}
                  onClick={() => {
                    setMapZoom(6.25);
                    resetMapFocus();
                  }}
                >
                  Statewide
                </button>
              </div>

              <div className="row" style={{ marginTop: '0.85rem' }}>
                <button
                  type="button"
                  className="btn btn--sm"
                  onClick={() =>
                    document
                      .getElementById('disc-dossier')
                      ?.scrollIntoView({ behavior: still ? 'auto' : 'smooth' })
                  }
                >
                  Open dossier ↓
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  style={{ color: 'var(--bone)' }}
                  onClick={() =>
                    document
                      .getElementById('disc-clusters')
                      ?.scrollIntoView({ behavior: still ? 'auto' : 'smooth' })
                  }
                >
                  All clusters ↓
                </button>
              </div>

              <p className="source">
                Drag canvas to pan · hover any hex for telemetry · click any column to switch cluster.
              </p>
            </motion.div>
          ) : (
            <motion.div
              key="disc-intro"
              className="panel pagehero__card disc-hero-card"
              initial={still ? false : { opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={still ? undefined : { opacity: 0, y: -10 }}
              transition={SPRING_SOFT}
            >
              <p className="eyebrow num">
                STATEWIDE DISCOVERY RADAR · 36 MAHARASHTRA DISTRICTS · 8,841 H3 RES-6 CELLS
              </p>
              <Split text="Where the next cluster forms." as="h1" />
              <p className="lede">
                An unbiased statewide scan with no hardcoded corridors and no listing prices.
                Six-fold Leave-District-Out trees read satellite build-up, nighttime radiance,
                terrain slope, and expressway gravity to locate 2026–2030 physical takeoffs.
              </p>

              {/* M8 sliding tier selector */}
              <div className="chips" role="tablist" aria-label="Discovery tier">
                {TIERS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    aria-selected={tier === t.id}
                    onClick={() => setTier(t.id)}
                  >
                    {tier === t.id && <motion.i layoutId="disc-tier" transition={SPRING} />}
                    <span>{t.label}</span>
                  </button>
                ))}
              </div>

              <p className="source">{activeTier.note}</p>

              {/* Legend: colour never carries meaning alone */}
              <ul className="legend">
                <li>
                  <i style={{ background: 'var(--slate)' }} />
                  Lower emergence probability (or missing telemetry)
                </li>
                <li>
                  <i style={{ background: 'var(--marigold)' }} />
                  High 2026–2030 takeoff probability · column height &amp; active cluster selection
                </li>
                <li>
                  <i style={{ background: 'var(--jade)' }} />
                  Monotonic pipeline-catalyst uplift (+pp) &amp; net-new unmapped cluster flag
                </li>
              </ul>

              <div className="row" style={{ marginTop: '1.5rem' }}>
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    setInspectMode(true);
                    if (selectedCluster) {
                      setMapZoom(9.0);
                      setMapFocus({
                        focusCenter: [selectedCluster.centroid_lon, selectedCluster.centroid_lat],
                        focusZoom: 9.0,
                      });
                    }
                  }}
                >
                  <span className="btn__label" data-text="Explore full map">
                    <span>Explore full map</span>
                  </span>
                </button>
                <button
                  type="button"
                  className="btn btn--ghost"
                  onClick={() =>
                    document
                      .getElementById('disc-clusters')
                      ?.scrollIntoView({ behavior: still ? 'auto' : 'smooth' })
                  }
                >
                  <span className="btn__label" data-text="Inspect cluster table">
                    <span>Inspect cluster table</span>
                  </span>
                </button>
                <button type="button" className="btn btn--ghost" onClick={handleResetView}>
                  <span className="btn__label" data-text="Reset Maharashtra view">
                    <span>Reset Maharashtra view</span>
                  </span>
                </button>
                <Magnetic href="#/screener" ghost>
                  Open 5-region screener
                </Magnetic>
              </div>

              {err && (
                <div className="disc-offline" role="alert">
                  <p className="num">API offline or discovery artifacts unavailable: {err}</p>
                  <button
                    type="button"
                    className="btn btn--sm"
                    onClick={() => setAttempt((a) => a + 1)}
                  >
                    Retry
                  </button>
                </div>
              )}

              <p className="source">
                Showing <span className="num">{visibleHexes.length}</span> clustered H3 Res-6 hexes
                (~36.1 km² each). Forecasts are model estimates from 2019–2026 Dynamic World, VIIRS,
                and SRTM telemetry; planned highway dates are planned, not guaranteed.
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </section>

      {/* 2. SOLID INK — Backtest KPI strip & filterable M18 cluster leaderboard */}
      <section className="solid" id="disc-clusters">
        <p className="eyebrow num">MODEL SCORECARD &amp; 2026–2030 LEADERBOARD</p>
        <Split text="Ranked across all 36 districts." />

        <div className="metrics" style={{ marginTop: '2rem', marginBottom: '3rem' }}>
          <div className="metric">
            <strong className="num">
              {btAll ? <Count to={btAll.roc_auc} digits={3} /> : '—'}
            </strong>
            <span>Statewide ROC-AUC under 6-fold Leave-District-Out CV (no district leakage)</span>
            <i>
              <motion.b
                initial={{ scaleX: 0 }}
                whileInView={{ scaleX: btAll ? btAll.roc_auc : 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.9, ease: EASE.css }}
              />
            </i>
          </div>

          <div className="metric">
            <strong className="num">
              {btAll ? <Count to={btAll.precision_at_50 * 100} digits={1} suffix="%" /> : '—'}
            </strong>
            <span>
              Precision@50 statewide ({btAll ? `${btAll.lift_at_50}×` : '—'} lift over 5.0% base
              rate)
            </span>
            <i>
              <motion.b
                initial={{ scaleX: 0 }}
                whileInView={{ scaleX: btAll ? btAll.precision_at_50 : 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.9, ease: EASE.css }}
              />
            </i>
          </div>

          <div className="metric">
            <strong className="num">
              {btGf ? <Count to={btGf.lift_at_50} digits={1} suffix="×" /> : '—'}
            </strong>
            <span>
              Greenfield Lift@50 on dormant land (built-up &lt; 22%, ROC-AUC{' '}
              {btGf ? fmtNum(btGf.roc_auc, 3) : '—'})
            </span>
            <i>
              <motion.b
                initial={{ scaleX: 0 }}
                whileInView={{ scaleX: btGf ? btGf.roc_auc : 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.9, ease: EASE.css }}
              />
            </i>
          </div>

          <div className="metric">
            <strong className="num">
              {summary ? <Count to={netNewTotal} digits={0} /> : '—'}
            </strong>
            <span>
              Net-new clusters outside the 5 mapped metros (of{' '}
              {summary?.counts.clusters_total ?? '—'} auto-clustered zones)
            </span>
            <i>
              <motion.b
                initial={{ scaleX: 0 }}
                whileInView={{
                  scaleX: summary ? netNewTotal / Math.max(1, summary.counts.clusters_total) : 0,
                }}
                viewport={{ once: true }}
                transition={{ duration: 0.9, ease: EASE.css }}
              />
            </i>
          </div>
        </div>

        {/* Filter toolbar */}
        <div className="toolbar">
          <div className="tabs" role="tablist" aria-label="Sort clusters" style={{ margin: 0 }}>
            {SORTS.map((s) => (
              <button
                key={s.id}
                type="button"
                role="tab"
                aria-selected={sortBy === s.id}
                onClick={() => setSortBy(s.id)}
              >
                {sortBy === s.id && <motion.i layoutId="disc-sort" transition={SPRING} />}
                <span>{s.label}</span>
              </button>
            ))}
          </div>

          <div className="disc-filters">
            <label className="check">
              <input
                type="checkbox"
                checked={netNewOnly}
                onChange={(e) => setNetNewOnly(e.target.checked)}
              />
              <span>Net-new outside 5 metros</span>
            </label>

            <select
              className="disc-select"
              value={archetype}
              onChange={(e) => setArchetype(e.target.value)}
              aria-label="Filter by archetype"
            >
              <option value="">All archetypes</option>
              {(summary?.filters.archetypes ?? []).map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>

            <select
              className="disc-select"
              value={district}
              onChange={(e) => {
                const next = e.target.value;
                setDistrict(next);
                if (!next) {
                  resetMapFocus();
                } else if (next === regionFilter.value) {
                  setMapFocus({
                    focusCenter: activeRegion.camera.center,
                    focusZoom: 8.3,
                  });
                } else {
                  const match = districts.find((d) => d.district === next);
                  if (match?.centroid_lon && match?.centroid_lat) {
                    setMapFocus({
                      focusCenter: [match.centroid_lon, match.centroid_lat],
                      focusZoom: 8.2,
                    });
                  }
                }
              }}
              aria-label="Filter by district"
            >
              <option value="">All 36 districts (Statewide)</option>
              {regionFilter.isMulti && (
                <option value={regionFilter.value}>{regionFilter.label}</option>
              )}
              {(summary?.filters.districts ?? []).map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* M18 spring-reordering cluster leaderboard */}
        <div className="ranklist">
          <div className="rankrow rankrow--head disc-row">
            <span>#</span>
            <span>Cluster &amp; District</span>
            <span>Tier / Scope</span>
            <span>2026–30 Prob &amp; Catalyst</span>
            <span>Built 2026</span>
            <span>Footprint</span>
            <span>Actions</span>
          </div>

          <AnimatePresence initial={false}>
            {shownClusters.map((c, idx) => {
              const isSel = selectedId === c.cluster_id;
              const basePct = Math.min(100, Math.max(0, c.mean_prob_base * 100));
              const upliftPct = Math.min(100 - basePct, Math.max(0, c.mean_catalyst_uplift_pp));
              return (
                <motion.div
                  key={c.cluster_id}
                  layout={!still}
                  initial={still ? false : { opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={still ? undefined : { opacity: 0 }}
                  transition={SPRING}
                  className={`rankrow disc-row ${isSel ? 'disc-row--sel' : ''}`}
                >
                  <span className="rankrow__idx num">{String(idx + 1).padStart(2, '0')}</span>

                  <div className="rankrow__loc">
                    <button
                      type="button"
                      className="rankrow__title"
                      onClick={() => inspectClusterDossier(c)}
                    >
                      {c.name}
                    </button>
                    <small className="num">
                      {c.district} · {c.archetype}
                    </small>
                  </div>

                  <div className="disc-tags">
                    <span className={`tag num ${c.is_net_new_cluster ? 'tag--low' : 'tag--moderate'}`}>
                      {c.is_net_new_cluster ? 'NET-NEW' : 'EXPAND'}
                    </span>
                    <span className="tag num">
                      {c.tier === 'greenfield_frontier' ? 'GREENFIELD' : 'EXPANSION'}
                    </span>
                  </div>

                  {/* M19-style split bar: marigold base probability + jade catalyst uplift */}
                  <div className="splitbar">
                    <div className="splitbar__track">
                      <motion.span
                        className="splitbar__marigold"
                        style={{ width: `${basePct}%` }}
                        initial={{ scaleX: 0 }}
                        animate={{ scaleX: 1 }}
                        transition={{ duration: 0.45, ease: EASE.css }}
                      />
                      {upliftPct > 0 && (
                        <motion.span
                          className="splitbar__jade"
                          style={{ width: `${Math.max(2, upliftPct * 2)}%` }}
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 1 }}
                          transition={{ duration: 0.45, ease: EASE.css }}
                        />
                      )}
                    </div>
                    <small className="num">
                      {fmtPct(c.mean_prob_2026_2030)} mean (max {fmtPct(c.max_prob_2026_2030)}
                      {c.mean_catalyst_uplift_pp > 0
                        ? ` · +${c.mean_catalyst_uplift_pp.toFixed(1)}pp cat`
                        : ''}
                      )
                    </small>
                  </div>

                  <span className="num">{fmtPct(c.mean_dw_built_2026)}</span>

                  <span className="num">
                    {c.n_hexes} hex ({Math.round(c.area_km2)} km²)
                  </span>

                  <div className="rankrow__act">
                    <button
                      type="button"
                      className="btn btn--sm"
                      onClick={() => inspectClusterDossier(c)}
                    >
                      Dossier
                    </button>
                    <button
                      type="button"
                      className="btn btn--ghost btn--sm"
                      style={{ color: 'var(--bone)' }}
                      onClick={() => focusClusterOnMap(c, true)}
                    >
                      Map
                    </button>
                  </div>
                </motion.div>
              );
            })}
          </AnimatePresence>

          {!loading && clusters.length === 0 && (
            <p className="empty">No clusters match the active filters. Reset filters to view all 127 zones.</p>
          )}
        </div>

        {clusters.length > 24 && (
          <div style={{ marginTop: '1.25rem' }}>
            <button
              type="button"
              className="btn btn--ghost"
              onClick={() => setShowAll((v) => !v)}
            >
              <span
                className="btn__label"
                data-text={showAll ? 'Show top 24' : `Show all ${clusters.length} matched clusters`}
              >
                <span>
                  {showAll ? 'Show top 24' : `Show all ${clusters.length} matched clusters`}
                </span>
              </span>
            </button>
          </div>
        )}

        <p className="source">
          Source: UrbanAlpha Phase 3 v2.1 monotonic CatBoost + HistGradientBoosting ensemble
          (2-ring local-peak watershed clustering, ~15–18 km radius per peak). Showing{' '}
          <span className="num">{shownClusters.length}</span> of{' '}
          <span className="num">{clusters.length}</span> matched clusters.
        </p>
      </section>

      {/* 3. SOLID PAPER — Selected Cluster Dossier & 36-District Rollup */}
      <section className="solid paper" id="disc-dossier">
        {selectedDetail ? (
          <>
            <div className="toolbar">
              <div>
                <p className="eyebrow num" style={{ color: 'var(--marigold-ink)' }}>
                  CLUSTER DOSSIER · {selectedDetail.cluster.cluster_id} ·{' '}
                  {selectedDetail.cluster.district.toUpperCase()}
                </p>
                <Split text={selectedDetail.cluster.name} />
              </div>
              <div className="row">
                <button
                  type="button"
                  className="btn"
                  onClick={() => focusClusterOnMap(selectedDetail.cluster, true)}
                >
                  <span className="btn__label" data-text="Fly map to cluster">
                    <span>Fly map to cluster</span>
                  </span>
                </button>
                <button
                  type="button"
                  className="btn btn--ghost"
                  onClick={() =>
                    document
                      .getElementById('disc-clusters')
                      ?.scrollIntoView({ behavior: still ? 'auto' : 'smooth' })
                  }
                >
                  <span className="btn__label" data-text="Back to clusters">
                    <span>Back to clusters</span>
                  </span>
                </button>
              </div>
            </div>

            <dl className="readout readout--paper disc-readout">
              <div>
                <dt>Mean / peak 2026–30 prob</dt>
                <dd className="num">
                  {fmtPct(selectedDetail.cluster.mean_prob_2026_2030)} /{' '}
                  {fmtPct(selectedDetail.cluster.max_prob_2026_2030)}
                </dd>
              </div>
              <div>
                <dt>Monotonic catalyst uplift</dt>
                <dd className="num" style={{ color: 'var(--jade-ink)' }}>
                  +{selectedDetail.cluster.mean_catalyst_uplift_pp.toFixed(2)}pp
                </dd>
              </div>
              <div>
                <dt>Nearest pipeline catalyst</dt>
                <dd className="num">
                  {fmtNodeCode(selectedDetail.cluster.nearest_pipeline_node)} (
                  {selectedDetail.cluster.dist_pipeline_km} km)
                </dd>
              </div>
              <div>
                <dt>Nearest MIDC / SEZ</dt>
                <dd className="num">
                  {fmtNodeCode(selectedDetail.cluster.nearest_midc_node)} (
                  {selectedDetail.cluster.dist_midc_km} km)
                </dd>
              </div>
              <div>
                <dt>Footprint &amp; 2026 built-up</dt>
                <dd className="num">
                  {selectedDetail.cluster.area_km2} km² ·{' '}
                  {fmtPct(selectedDetail.cluster.mean_dw_built_2026)}
                </dd>
              </div>
            </dl>

            <h3>Member H3 Res-6 cells ({selectedDetail.cells.length})</h3>
            <div className="datatable-wrap">
              <table className="datatable">
                <thead>
                  <tr>
                    <th>H3 Res-6</th>
                    <th>District</th>
                    <th>2026–30 Prob</th>
                    <th>Base Prob</th>
                    <th>Catalyst</th>
                    <th>Built 2021 → 2026</th>
                    <th>VIIRS 2021 → 2026</th>
                    <th>Developable</th>
                    <th>Slope</th>
                    <th>Core dist</th>
                  </tr>
                </thead>
                <tbody>
                  {selectedDetail.cells.map((cell) => (
                    <tr key={cell.h3_res6}>
                      <td className="num">
                        {cell.h3_res6}
                        {cell.is_peak ? ' ★' : ''}
                      </td>
                      <td>{cell.district}</td>
                      <td className="num" style={{ fontWeight: 600 }}>
                        {fmtPct(cell.prob_2026_2030)}
                      </td>
                      <td className="num">{fmtPct(cell.prob_2026_2030_base)}</td>
                      <td className="num" style={{ color: 'var(--jade-ink)' }}>
                        +{fmtNum(cell.catalyst_uplift_pp, 2)}pp
                      </td>
                      <td className="num">
                        {fmtPct(cell.dw_built_2021)} → {fmtPct(cell.dw_built_2026)}
                      </td>
                      <td className="num">
                        {fmtNum(cell.viirs_2021, 1)} → {fmtNum(cell.viirs_2026, 1)}
                      </td>
                      <td className="num">{fmtPct(cell.developable_frac, 0)}</td>
                      <td className="num">{fmtNum(cell.slope_mean, 1)}°</td>
                      <td className="num">{fmtNum(cell.dist_urban_core_km, 1)} km</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="source">
              ★ marks the watershed local-peak hex. Dynamic World built-up fraction and VIIRS
              nighttime radiance are dry-season (Jan–May) 500 m GEE reductions.
            </p>
          </>
        ) : (
          <p className="empty">Select any cluster above to inspect its member Res-6 cells.</p>
        )}

        <h3 style={{ marginTop: '4rem' }}>All 36 Maharashtra districts</h3>
        <p className="source" style={{ marginTop: '0.25rem', marginBottom: '1rem' }}>
          Click any district row to filter the cluster table and fly the map to its centroid.
        </p>
        <div className="datatable-wrap">
          <table className="datatable">
            <thead>
              <tr>
                <th>District</th>
                <th>Clusters</th>
                <th>Net-new</th>
                <th>Greenfield</th>
                <th>Expansion</th>
                <th>Top-5 mean prob</th>
                <th>Max catalyst</th>
                <th>Leading cluster</th>
              </tr>
            </thead>
            <tbody>
              {districts.map((d) => (
                <tr
                  key={d.district}
                  className="disc-clickrow"
                  onClick={() => {
                    setDistrict(d.district);
                    if (d.centroid_lon && d.centroid_lat) {
                      setMapFocus({
                        focusCenter: [d.centroid_lon, d.centroid_lat],
                        focusZoom: 8.2,
                      });
                    }
                    document
                      .getElementById('disc-clusters')
                      ?.scrollIntoView({ behavior: still ? 'auto' : 'smooth' });
                  }}
                >
                  <td style={{ fontWeight: 600 }}>{d.district}</td>
                  <td className="num">{d.n_clusters}</td>
                  <td className="num" style={{ color: 'var(--jade-ink)' }}>
                    {d.n_net_new_clusters}
                  </td>
                  <td className="num">{d.n_greenfield_clusters}</td>
                  <td className="num">{d.n_expansion_clusters}</td>
                  <td className="num">{fmtPct(d.top5_mean_prob)}</td>
                  <td className="num">+{fmtNum(d.max_catalyst_uplift_pp, 1)}pp</td>
                  <td>{d.top_cluster_name ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="source">
          Source: 8,003 developable H3 Res-6 hexes (≥25% flat non-forest/water land, 2026 built-up
          ≤55%) aggregated across FAO GAUL 2025 Level-2 Maharashtra boundaries.
        </p>
      </section>

      {/* 4. SOLID INK — Blind Historical Proof & Feature Drivers */}
      <section className="solid">
        <p className="eyebrow num">EMPIRICAL VALIDATION · ZERO DISTRICT LEAKAGE</p>
        <Split text="Tested blind on held-out districts." />
        <p className="lede">
          Every model fold trains strictly on 2019–2021 satellite history and predicts 2021–2025
          physical takeoffs on six completely unseen districts.
        </p>

        {/* M8 sliding proof tabs */}
        <div className="tabs" role="tablist" aria-label="Validation views">
          <button
            type="button"
            role="tab"
            aria-selected={proofTab === 'landmarks'}
            onClick={() => setProofTab('landmarks')}
          >
            {proofTab === 'landmarks' && <motion.i layoutId="disc-proof" transition={SPRING} />}
            <span>Blind landmark recovery (2021–2025)</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={proofTab === 'drivers'}
            onClick={() => setProofTab('drivers')}
          >
            {proofTab === 'drivers' && <motion.i layoutId="disc-proof" transition={SPRING} />}
            <span>Emergence drivers (CatBoost)</span>
          </button>
        </div>

        {proofTab === 'landmarks' && summary && (
          <div className="datatable-wrap datatable--dark">
            <table className="datatable">
              <thead>
                <tr>
                  <th>Historical boom landmark</th>
                  <th>Held-out district</th>
                  <th>Pre-2021 OOF prob</th>
                  <th>Statewide rank</th>
                  <th>Actual 2021–2025 takeoff</th>
                </tr>
              </thead>
              <tbody>
                {summary.backtest.blind_landmark_recovery.map((lm) => (
                  <tr key={lm.landmark}>
                    <td style={{ fontWeight: 600 }}>{lm.landmark}</td>
                    <td>{lm.district}</td>
                    <td className="num" style={{ color: 'var(--marigold)' }}>
                      {fmtPct(lm.ring1_peak_oof_prob)}
                    </td>
                    <td className="num">
                      {lm.ring1_peak_statewide_pct !== null
                        ? `Top ${(100 - lm.ring1_peak_statewide_pct).toFixed(1)}%`
                        : '—'}
                    </td>
                    <td>
                      <span
                        className={`tag num ${
                          lm.actual_21_25_takeoff_in_ring ? 'tag--low' : 'tag--moderate'
                        }`}
                      >
                        {lm.actual_21_25_takeoff_in_ring ? 'CONFIRMED' : 'STEADY'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {proofTab === 'drivers' && summary && (
          <div className="disc-drivers">
            {summary.backtest.feature_importance.map((item) => {
              const maxImp = summary.backtest.feature_importance[0]?.importance_pct || 20;
              const ratio = Math.min(1, item.importance_pct / maxImp);
              return (
                <div key={item.feature} className="bar disc-driver-bar">
                  <span className="num">{item.feature}</span>
                  <i>
                    <motion.b
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: ratio }}
                      transition={{ duration: 0.65, ease: EASE.css }}
                    />
                  </i>
                  <span className="num" style={{ textAlign: 'right' }}>
                    {item.importance_pct.toFixed(2)}%
                  </span>
                </div>
              );
            })}
          </div>
        )}

        <p className="source">
          Source: 6-fold StratifiedGroupKFold (grouped by district) on 8,000 eligible cells (400
          ground-truth takeoffs, 5.0% base rate). Monotonic constraints enforce non-negative
          infrastructure uplift (observed min{' '}
          <span className="num">
            +{summary?.backtest.catalyst_monotonicity_check.min_raw_uplift_pp.toFixed(2) ?? '0.00'}pp
          </span>
          , max{' '}
          <span className="num">
            +{summary?.backtest.catalyst_monotonicity_check.max_raw_uplift_pp.toFixed(2) ?? '—'}pp
          </span>
          ). Model estimates only; not investment advice or return promises.
        </p>
      </section>
    </div>
  );
}