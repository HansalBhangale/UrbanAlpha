import { AnimatePresence, motion, useScroll, useSpring } from 'motion/react';
import { useEffect, useState } from 'react';
import { fmtCorridor, fmtInr, platformApi, type SearchHit } from '../lib/platformApi';
import { SPRING } from '../lib/motion';
import { useRegionState } from '../lib/regionStore';
import { navigate, useCompareIds, useRoute, type PageId } from '../lib/router';
import { RegionSwitcher } from './RegionSwitcher';

const NAV_PAGES: { page: PageId; path: string; label: string }[] = [
  { page: 'home', path: '/', label: 'Story' },
  { page: 'screener', path: '/screener', label: 'Screener' },
  { page: 'discovery', path: '/discovery', label: 'Discovery' },
  { page: 'dossier', path: '/dossier', label: 'Dossier' },
  { page: 'matchmaker', path: '/matchmaker', label: 'Matchmaker' },
  { page: 'compare', path: '/compare', label: 'Compare' },
  { page: 'audit', path: '/audit', label: 'Audit' },
];

export function Nav() {
  const route = useRoute();
  const compareIds = useCompareIds();
  const { regionId, activeRegion } = useRegionState();
  const [solid, setSolid] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [q, setQ] = useState('');
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [searchErr, setSearchErr] = useState<string | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const { scrollYProgress } = useScroll();
  const bar = useSpring(scrollYProgress, { stiffness: 200, damping: 40 });

  useEffect(() => {
    const onScroll = () => setSolid(window.scrollY > 40);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (q.trim().length < 2) {
      setHits([]);
      setSearchErr(null);
      return;
    }
    let alive = true;
    const t = window.setTimeout(() => {
      platformApi.search(q.trim(), 6, regionId)
        .then((r) => {
          if (!alive) return;
          setHits(r.results);
          setSearchErr(null);
        })
        .catch((e) => {
          if (!alive) return;
          setHits([]);
          setSearchErr(e instanceof Error ? e.message : 'Search unavailable');
        });
    }, 150);
    return () => { alive = false; clearTimeout(t); };
  }, [q, regionId]);

  const pickHit = (h: SearchHit) => {
    setQ('');
    setHits([]);
    setSearchOpen(false);
    navigate(`/dossier/${h.h3_id}`);
  };

  return (
    <header className={solid || route.page !== 'home' ? 'nav nav--solid' : 'nav'}>
      <a href="#/" className="logo">
        <svg viewBox="0 0 34 34" aria-hidden="true">
          <motion.path d="M17 2 30 9.5v15L17 32 4 24.5v-15Z" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.4 }} />
          <motion.path d="m10 22 5-7 4 4 6-8" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.8, delay: 1 }} />
        </svg>
        UrbanAlpha
      </a>

      <nav aria-label="Primary">
        {NAV_PAGES.map((p) => (
          <a key={p.page} href={`#${p.path}`} aria-current={route.page === p.page ? 'page' : undefined}>
            {p.label}
            {p.page === 'compare' && compareIds.length > 0 && <b className="nav__badge num">{compareIds.length}</b>}
            {route.page === p.page && <motion.i layoutId="navmark" transition={SPRING} />}
          </a>
        ))}
      </nav>

      <div className="nav__tools">
        <RegionSwitcher compact />

        <div className="navsearch" onKeyDown={(e) => e.key === 'Escape' && setSearchOpen(false)}>
          <input
            type="search"
            placeholder={`Search ${activeRegion.short_name}…`}
            aria-label={`Search ${activeRegion.display_name} locality, corridor or H3 ID`}
            value={q}
            onFocus={() => setSearchOpen(true)}
            onBlur={() => window.setTimeout(() => setSearchOpen(false), 180)}
            onChange={(e) => { setQ(e.target.value); setSearchOpen(true); }}
          />
          <AnimatePresence>
            {searchOpen && (hits.length > 0 || searchErr) && (
              <motion.ul
                className="navsearch__list"
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.18 }}
              >
                {searchErr && !hits.length ? (
                  <li className="navsearch__err" role="status">Search error: {searchErr}</li>
                ) : hits.map((h) => (
                  <li key={h.h3_id}>
                    <button type="button" onClick={() => pickHit(h)} onMouseDown={(e) => e.preventDefault()}>
                      <span>{h.locality_label}<small>{fmtCorridor(h.corridor)}</small></span>
                      <b className="num">{fmtInr(h.fair_q50_sqft)}</b>
                    </button>
                  </li>
                ))}
              </motion.ul>
            )}
          </AnimatePresence>
        </div>

        <div className="nav__drop" onPointerLeave={() => setMenuOpen(false)} onKeyDown={(e) => e.key === 'Escape' && setMenuOpen(false)}>
          <button className="btn btn--sm" aria-expanded={menuOpen} onClick={() => setMenuOpen((o) => !o)}>Menu</button>
          <AnimatePresence>
            {menuOpen && (
              <motion.ul initial="hide" animate="show" exit="hide" variants={{ show: { opacity: 1, y: 0, transition: { staggerChildren: 0.05 } }, hide: { opacity: 0, y: -8 } }}>
                {NAV_PAGES.map((p) => (
                  <motion.li key={p.page} variants={{ show: { opacity: 1, x: 0 }, hide: { opacity: 0, x: -10 } }}>
                    <a href={`#${p.path}`} onClick={() => setMenuOpen(false)}>{p.label}</a>
                  </motion.li>
                ))}
              </motion.ul>
            )}
          </AnimatePresence>
        </div>
      </div>

      <motion.div className="nav__progress" style={{ scaleX: bar }} />
    </header>
  );
}