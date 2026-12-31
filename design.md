# UrbanAlpha design system

The reference for every UrbanAlpha page. If code and this file disagree, fix one of them in the same commit.

## 1. Idea

A survey instrument for land: dark map, ink and bone surfaces, one signal colour. The map is the main character. Every animation must explain data, show cause, or confirm an action.

**Never:** blue or purple, gradients, glow borders, blobs, pill-shaped cards, stock or AI illustration, invented statistics.

## 2. Colour (tokens in `src/styles.css`)

| Token | Hex | Meaning |
|---|---|---|
| `--ink` | `#0E1411` | Page and map background |
| `--ink-2` | `#16201B` | Data tiles |
| `--bone` | `#ECE9DE` | Text, tooltips, hubs |
| `--paper` | `#E4E2D6` | Explanatory light sections |
| `--slate` | `#58685E` | Neutral or **no data** |
| `--mute` | `#9AA89F` | Secondary text on ink |
| `--marigold` | `#FFB000` | The only accent: actions, growth, metro, selection |
| `--jade` | `#2FBF8F` | Below fair value, expressways |
| `--vermilion` | `#E84A2F` | Above fair value, flood, risk |
| `--ink-mute` | `#46544B` | Secondary text on paper |
| `--jade-ink` | `#13795A` | Positive bars and marks on paper |
| `--jade-ink-deep` | `#0E6B4D` | Low-risk tag text on paper |
| `--marigold-ink` | `#8C5F00` | Moderate-risk tag text on paper |

Rules: colour never carries meaning alone (add a legend or label). Missing values are slate, never zero. On marigold, text is ink. The map mirrors these values as RGB in `src/map/MapStage.tsx` (`C`).

MapLibre basemap palette (`BASEMAP` in `src/map/MapStage.tsx`): background `#0E1411` (`--ink`), water `#0A2723`, landcover `#131F17`, roads `#34423A`, rail `#55665B`. Vector tiles come from OpenFreeMap (`https://tiles.openfreemap.org/planet`), attribution © OpenStreetMap · OpenFreeMap.

## 3. Type

| Role | Face | Size |
|---|---|---|
| Display (h1–h3) | Bricolage Grotesque Variable 700, -0.02em, line-height 1.02 | h1 `clamp(2.6rem, 6.4vw, 6.4rem)`, h2 `clamp(2rem, 4.2vw, 4rem)`, h3 1.4rem |
| Body | IBM Plex Sans 400/600 | 1rem / 1.6, lede 1.15rem |
| Numbers, sources | IBM Plex Mono 400, tabular figures | `.num`, `.source` 0.75rem |

Sentence case. Headlines are plain claims or questions. Every data block has a `.source` line saying what it is and its limits.

## 4. Layout and shape

- Side padding `--pad: clamp(1.25rem, 6vw, 6rem)`; solid sections 8rem vertical (5rem on phones).
- Radius 2px on controls, 4px on panels. The hexagon is the only decorative shape.
- Borders 1px `--line`. `.panel` (86% ink, 14px blur) is only for copy laid over the map.
- Section types: `.onmap` (transparent, drives the map), `.solid` (ink), `.solid.paper` (light). Alternate so the eye rests.
- Breakpoint: 800px.

## 5. Motion tokens (`src/lib/motion.ts`)

| Token | Value | Use |
|---|---|---|
| `EASE.out` | `expo.out` / `cubic-bezier(.16,1,.3,1)` | Reveals |
| `EASE.inOut` | `power3.inOut` | Reversible moves |
| `DUR.micro / ui / reveal / camera` | 0.18 / 0.45 / 0.9 / 2.2 s | |
| `SPRING` | stiffness 260, damping 26 | Interaction |
| `SPRING_SOFT` | stiffness 120, damping 20 | Panel entrances |

Scroll-scrubbed animation uses `ease: 'none'`; the finger is the easing.

## 6. One owner per element

| Library | Owns |
|---|---|
| GSAP + ScrollTrigger | Anything tied to scroll: pins, scrubs, headline masks, SVG timelines, scene changes |
| Motion for React | Component state: hover, tap, springs, tabs, enter and exit, counters |
| MapLibre | Basemap and camera |
| deck.gl (`@deck.gl/maplibre`) | All geographic marks |
| Lenis | Scroll smoothing, clocked by the GSAP ticker |
| CSS | Endless loops only (ticker, live dot) and simple hovers |

Never let two libraries animate the same property of the same element.

## 7. Animation catalogue

Reuse these before inventing new ones. A new animation gets a new row.

| ID | Name | Spec | Where |
|---|---|---|---|
| M1 | Word mask reveal | words rise 115% with 4° rotation, 0.9s, stagger 55ms | `Split` |
| M2 | Count-up | 0 to value, 1.4s, once when visible | `Count` |
| M3 | Magnetic button + label roll | follows pointer 25–35%, spring back, tap 0.96; label rolls up | `Magnetic` |
| M4 | 3D tilt | max 7°, perspective 900, mouse only | `Tilt` |
| M5 | Hex cursor | trails pointer; turns 60° and grows over controls | `Cursor` |
| M6 | Loader and logo draw | path draws; loader wipes upward | `main.tsx`, `Nav` |
| M7 | Pinned horizontal story | pin + scrub 0.6; bars grow, line draws, water rises | `Problem` |
| M8 | Sliding indicator | shared `layoutId` marker | nav, chips, tabs, project list |
| M9 | Range draw | q10–q90 band scales open, markers spring in at 0.3s and 0.65s | `Valuation` |
| M10 | Year odometer | digits roll vertically; bars fill per year | `Future` |
| M11 | Pipeline spine | scrubbed scaleY; step body expands on hover or click | `Methodology` |
| M12 | Price firewall | features pass into the model; prices hit the wall, wall flashes, they fall back | `Methodology` |
| M13 | Risk scan | top-to-bottom clip wipe on layer change | `Risk` |
| M14 | Tier columns | grow from base, widen on hover, width proportional to count | `Benchmarks` |
| M15 | Dropdown stagger | items slide in 50ms apart; Escape closes | `Nav` |
| M16 | Scroll progress + ticker | spring bar; 60s marquee, pauses on hover | `Nav`, `Hero` |
| M17 | Chapter card and rail | card slides from left; active rail segment lengthens | `Intelligence` |
| M18 | Rank reorder cascade | `layout` spring reorder on screener lens / filter change | `ScreenerPage` |
| M19 | Dual upside split-bar | jade entry-gap + marigold 3Y re-rating bars scale from baseline | `ScreenerPage` |
| M20 | TreeSHAP step waterfall | 7 grouped buckets step cumulatively from MMR base to `fair_q50_sqft` | `DossierPage` |
| M21 | 32Q telemetry SVG draw | GSAP `strokeDashoffset` draw-on + pointer scrub crosshair | `DossierPage` |
| M22 | Delay stress needle | spring beam + odometer price snap across LOPO delayed projects | `DossierPage` |
| M23 | Cost ledger & diverging IRR | stacked FY 2026–27 tax bar + 4-scenario IRR bars diverging from 0% | `DossierPage` |
| M24 | Constraint filter funnel | 4-stage narrowing bar (`grid → pool → strict → shortlist`) + live hub arcs | `MatchmakerPage` |
| M25 | Winner beacon | per-metric marigold top bar & badge across 2–5 compared columns | `ComparePage` |
| M26 | Gate pass sequence & CQR gauge | staggered promotion-gate ticks + calibrated 75–88% coverage needle | `AuditPage` |
| M27 | Map inspect dock fold | intro card swaps with compact bottom-left dock (`SPRING_SOFT`); camera pads left to clear dock | `DiscoveryPage` |
| G1 | Hex reveal wave | cells rise outward from Thane | map |
| G2 | Scene fly-through | `flyTo` 2.2s (hero 4.2s), copy side kept clear with padding | map |
| G3 | Colour and height morph | fill 900ms, elevation 1100ms | map |
| G4 | Route particles | three dots per route, 30 fps | map |
| G5 | Hub pulse | expanding ring | map |
| G6 | Arcs | Thane to hubs; GATv2 neighbours of a selected cell | map |
| G7 | Proximity light-up | cells within 3 km of a selected project | map |

## 8. Map scenes

Sections never draw on the map. They call `setStage({ scene, year, risk, project, selected })`.

| Scene | Colour | Height |
|---|---|---|
| `hero`, `growth`, `cta` | slate to marigold by 3-year re-rating | re-rating |
| `fair` | jade / slate / vermilion by value gap | size of gap |
| `infra`, `network` | slate, routes and hubs on top | flat |
| `future` | today's fair value; 2029 adds projection | fair or projected value |
| `risk` | slate to vermilion or marigold | risk value |
| `discovery` | slate to marigold by 2026–30 takeoff prob; active cluster highlighted | height by prob, boosted on active cluster |
| `off` | map hidden, render loop idles | |

## 9. Accessibility and performance

- `prefers-reduced-motion`: no smooth scroll, pins, particles, cursor or camera flights; content is complete without them.
- Phones: flat hexes, lower pitch, no particles or labels, problem story stacks vertically.
- One WebGL context. Map code is lazy loaded. Scroll handlers write to the store only on change.
- Keyboard: real `button` and `a` elements, visible marigold focus ring.

## 10. Data honesty

- Numbers live in `src/data/facts.ts` (copied from the README) or come from the API.
- API offline: say so, show the schematic grid and corridor medians, offer Retry. Never fill in per-hex values.
- Label planned dates as planned, route lines as schematic, forecasts as model estimates. No return promises.

## 11. New page checklist

1. Tokens only, no new colours or fonts.
2. Pick section types; headline uses `Split`, figures use `Count`, actions use `Magnetic`.
3. Scroll work in `useGSAP` with scope (it cleans up); state work in Motion.
4. Add a `.source` line to data.
5. Check 390px, 1440px, reduced motion, API offline.
