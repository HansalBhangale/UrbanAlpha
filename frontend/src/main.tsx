import { StrictMode, Suspense, lazy, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import Lenis from 'lenis';
import 'lenis/dist/lenis.css';
import '@fontsource-variable/bricolage-grotesque';
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import './styles.css';
import { Nav } from './components/Nav';
import { Cursor } from './components/ui';
import { Hero, Problem } from './sections/Opening';
import { Future, Intelligence, Network, Risk, Valuation } from './sections/MapStory';
import { Benchmarks, Closing, Methodology } from './sections/Proof';
import { ScreenerPage } from './pages/ScreenerPage';
import { DossierPage } from './pages/DossierPage';
import { MatchmakerPage } from './pages/MatchmakerPage';
import { ComparePage } from './pages/ComparePage';
import { AuditPage } from './pages/AuditPage';
import { useDataset } from './lib/api';
import { EASE, ScrollTrigger, gsap, reducedMotion, setStage } from './lib/motion';
import { resetMapFocus, useRoute } from './lib/router';
import { DiscoveryPage } from './pages/DiscoveryPage';
const MapStage = lazy(() => import('./map/MapStage'));

function useSmoothScroll(routeKey: string) {
  useEffect(() => {
    if (reducedMotion()) {
      window.scrollTo(0, 0);
      return;
    }
    const lenis = new Lenis({ anchors: false, lerp: 0.1 });
    lenis.scrollTo(0, { immediate: true });
    lenis.on('scroll', ScrollTrigger.update);
    const tick = (t: number) => lenis.raf(t * 1000);
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);
    return () => { gsap.ticker.remove(tick); lenis.destroy(); };
  }, [routeKey]);
}

function useSceneVisibility(ready: boolean, routeKey: string) {
  useEffect(() => {
    window.scrollTo(0, 0);
    const triggers = [...document.querySelectorAll<HTMLElement>('[data-scene]')].map((el) => {
      const scene = el.dataset.scene as 'hero' | 'off';
      const enter = () => setStage({ scene });
      return ScrollTrigger.create({
        trigger: el, start: scene === 'off' ? 'top top' : 'top center', end: 'bottom bottom',
        onEnter: enter, onEnterBack: enter,
      });
    });
    ScrollTrigger.sort();
    ScrollTrigger.refresh();
    return () => triggers.forEach((t) => t.kill());
  }, [ready, routeKey]);
}

function App() {
  const data = useDataset();
  const route = useRoute();
  const ready = data.status !== 'loading';
  const routeKey =
    route.page === 'discovery' ? 'discovery' : `${route.page}:${route.param ?? ''}`;

  useSmoothScroll(routeKey);
  useSceneVisibility(ready, routeKey);

  useEffect(() => {
    if (route.page === 'home') {
      resetMapFocus();
      setStage({ scene: 'hero', project: null });
    }
  }, [route.page]);

  return (
    <MotionConfig reducedMotion="user">
      <AnimatePresence>
        {!ready && (
          <motion.div className="loader" exit={{ clipPath: 'inset(0 0 100% 0)' }} transition={{ duration: 0.8, ease: EASE.css }}>
            <svg viewBox="0 0 34 34"><motion.path d="M17 2 30 9.5v15L17 32 4 24.5v-15Z" animate={reducedMotion() ? { pathLength: 1 } : { pathLength: [0, 1, 0] }} transition={reducedMotion() ? { duration: 0 } : { duration: 1.6, repeat: Infinity }} /></svg>
            <p>Loading the grid</p>
          </motion.div>
        )}
      </AnimatePresence>
      <Suspense fallback={null}><MapStage data={data} /></Suspense>
      <Nav />
      <main>
        <AnimatePresence mode="wait">
          <motion.div
            key={routeKey}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -12 }}
            transition={{ duration: 0.28, ease: EASE.css }}
          >
            {route.page === 'home' && (
              <>
                <Hero data={data} retry={data.retry} />
                <Problem />
                <Intelligence data={data} />
                <Valuation data={data} />
                <Future />
                <Network />
                <Risk data={data} />
                <Methodology />
                <Benchmarks />
                <Closing />
              </>
            )}
            {route.page === 'screener' && <ScreenerPage />}
            {route.page === 'discovery' && <DiscoveryPage initialClusterId={route.param} />}
            {route.page === 'dossier' && <DossierPage h3Id={route.param} />}
            {route.page === 'matchmaker' && <MatchmakerPage />}
            {route.page === 'compare' && <ComparePage />}
            {route.page === 'audit' && <AuditPage />}
          </motion.div>
        </AnimatePresence>
      </main>
      <Cursor />
    </MotionConfig>
  );
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);