<div align="center">

# UrbanAlpha

**An independent property-pricing, explainable 3-year growth tracker, and deal analyzer for the Mumbai Metropolitan Region (MMR).**

[![Version](https://img.shields.io/badge/version-2.2.0-0f766e?style=flat-square)](#api-v230-multi-region-endpoints)
[![Python](https://img.shields.io/badge/python-3.13%2B-3776ab?style=flat-square&logo=python&logoColor=white)](#quickstart-windows--powershell--uv)
[![FastAPI](https://img.shields.io/badge/FastAPI-17%20Endpoints%20%2B%20GeoJSON-009688?style=flat-square&logo=fastapi&logoColor=white)](#api-v230-multi-region-endpoints)
[![PyTorch](https://img.shields.io/badge/PyTorch-ST--GATv2-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](#3-current-fair-value-engine-e3--hex-grouped-cqr)
[![CatBoost](https://img.shields.io/badge/CatBoost%20%2B%20LightGBM-OOH%20Trees%20%2B%20SHAP-ffcc00?style=flat-square)](#4-boom-engine-v22-causal-replay--ooh-trees-counterfactual)
[![H3 Grid](https://img.shields.io/badge/H3%20Grid-209%20hexes%20%C3%97%2032Q-1e293b?style=flat-square)](#2-data-ingestion--spatial-panel-assembly)
[![Tests](https://img.shields.io/badge/pytest-19%2F19%20passing-16a34a?style=flat-square&logo=pytest&logoColor=white)](#verification-checklist)

[Website Gallery](#website-interface--visual-walkthrough) • [Geographic Coverage](#geographic-coverage-maharashtra--5-active-regions) • [Plain-English Accuracy](#how-well-does-it-work-in-plain-english) • [Architecture Diagrams](#system-architecture) • [Explainability & Deal Tools](#7-explainability-delay-stress-testing--decision-tools) • [Gated Retraining](#9-gated-continuous-retraining--zero-downtime-hot-reload) • [Benchmarks](#audited-benchmarks) • [Quickstart](#quickstart-windows--powershell--uv) • [API v2.3.0](#api-v230-multi-region-endpoints)

<br/>

![UrbanAlpha Story & 3D MMR WebGL Map](assets/screenshots/01_story_hero.png)

</div>

---

## Quick Navigation

| Track | Start Here |
| :--- | :--- |
| **New reader / Buyer / Investor** | [Website Gallery](#website-interface--visual-walkthrough) → [Geographic Coverage](#geographic-coverage-maharashtra--5-active-regions) → [The Problem](#the-problem-we-are-trying-to-solve) → [How Well Does It Work?](#how-well-does-it-work-in-plain-english) |
| **ML & Data-Science Reviewer** | [End-to-End Architecture](#1-end-to-end-system-architecture) → [E3 Fair-Value AVM](#3-current-fair-value-engine-e3--hex-grouped-cqr) → [Boom Engine v2.2](#4-boom-engine-v22-causal-replay--ooh-trees-counterfactual) → [Leakage Kill-Test](#6-the-leakage-kill-test-audit) → [Explainability](#7-explainability-delay-stress-testing--decision-tools) |
| **Backend / Frontend / MLOps Engineer** | [Gated Continuous Retraining](#9-gated-continuous-retraining--zero-downtime-hot-reload) → [Request Lifecycle](#10-fastapi-serving-layer--request-lifecycle) → [Repository Structure](#repository-structure) → [API v2.3.0](#api-v230-multi-region-endpoints) |

---

## Geographic Coverage (Maharashtra — 5 Active Regions)

UrbanAlpha v2.3.0 scores **544 H3 Resolution-7 hexagons** across **25 corridors**, **38 major infrastructure projects** (154 station/interchange milestones), and **32 quarterly timesteps** (`2019Q1–2026Q4`, 17,408 panel rows) using a single pooled multi-region E3 ensemble (**CatBoost + Dynamic ST-GATv2 + Conformalized Quantile Regression**) with zero listing prices as model inputs.

| Region | Code | Hexes | Corridors | Key Job Hubs | Stamp Duty (FY 26–27 Male / Female) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Mumbai Metropolitan Region** | `mmr` | 209 | 7 | BKC, Lower Parel, Thane Wagle, Airoli IT, CBD Belapur, NMIA | 7% / 6% *(BMC: 6% / 5%)* |
| **Pune Metropolitan Region** | `pmr` | 188 | 7 | Hinjewadi, Kharadi EON, Magarpatta, Baner, Chakan MIDC | 7% / 6% *(Chakan 5%, Purandar 4%)* |
| **Nagpur** | `nagpur` | 54 | 5 | MIHAN SEZ, Sitabuldi CBD, Hingna MIDC, Butibori | 7% / 6% |
| **Nashik** | `nashik` | 46 | 5 | Satpur MIDC, Ambad MIDC, Gangapur Rd, Sinnar SEZ | 5% / 4% |
| **Chhatrapati Sambhajinagar** | `sambhajinagar` | 47 | 4 | Shendra AURIC DMIC, Waluj MIDC, CIDCO Jalna Rd | 5% / 4% |
| **Total (Maharashtra)** | **5 active** | **544** | **25** | **Region-aware OSRM drive times + universal hub roles** | **Dynamic per hex/jurisdiction** |

---

## The Problem We Are Trying to Solve

Buying or investing in MMR real estate usually comes with three frustrating blind spots:

* **Inflated asking prices:** Most property websites simply average whatever sellers are asking. One overpriced luxury launch or aggressive broker listing can distort what an entire area appears to be worth.
* **Hype around future infrastructure:** "Metro coming soon" and "tunnel approved" get priced into sales pitches years before anything opens—making it hard to tell which areas have genuine remaining upside versus which ones have already priced in the news.
* **Hidden downside risks:** Sellers rarely discount prices for severe monsoon waterlogging or neighborhoods packed with repeatedly delayed RERA projects, leaving buyers to discover those problems after moving in.

---

## What We Are Trying to Achieve

1. **Give buyers an unbiased, transparent price check:** Estimate a neighborhood's fair market rate—plus a realistic low-to-high price band, rupee-level feature breakdown, and similar comparable neighborhoods—without copying asking prices.
2. **Spot the next growth corridors early:** Forecast where new construction, economic activity, and better road/metro connectivity are set to lift neighborhoods over a **3-to-4 year window (`2026–2029`)**.
3. **Turn predictions into actual buy/skip decisions:** Stress-test project delays, calculate real FY 2026–27 Maharashtra all-in acquisition costs and 3-year IRRs, and match buyers directly to suburbs that fit their budget and office hub.
4. **Stay brutally honest and fresh over time:** Stress-test every model against blind historical periods (freezing data in 2022 and checking what happened by 2026) and gate quarterly retraining behind automated accuracy and zero-leakage checks so stale or broken models never go live.

---

## How Well Does It Work? (In Plain English)

* **Pricing today's fair value:** On a typical ₹10,000 per sq. ft. neighborhood it has not seen during training, the model's median error is **about ₹1,040** (10.42%)—from physical, satellite, and neighborhood signals with zero portal/listing prices as inputs. Because no automated tool can pin down one exact transaction price, it provides a **fair-price band** that captures the true rate **roughly 4 out of 5 times** (81.25% cross-conformal out-of-sample coverage).
* **Spotting where construction booms next:** In purged walk-forward out-of-sample tests (8Q and 12Q horizons), **more than half** of the neighborhoods flagged in the top 20 for upcoming hotspots (56.2% precision at 8Q, 61.3% at 12Q; 2.25× / 2.45× lift) became MMR's fastest-growing construction, nightlight, and RERA-launch zones.
* **Picking areas that beat the market:** In that same blind 2022-to-2026 test, **nearly 4 out of 5** of the top-ranked pockets beat the average suburb in actual price appreciation. Over four years, top-ranked neighborhoods outperformed bottom-ranked ones by roughly **₹24 to ₹29 extra appreciation for every ₹100 invested** (~5–6% extra per year).
* **Catching what buyers usually miss:** Historical analysis shows that new transit and road projects rarely get fully priced in while under construction—there tends to be an additional jump once they actually open—and that asking prices in heavy-flooding or delay-prone pockets generally show **no meaningful discount** compared to safer areas.

> [!NOTE]
> **Honest Scope Limits to Know Up Front**
> - **A 3-to-4 year compass, not a 6-month flipping tool:** Short-term listing prices jump around noisily; forecasting accuracy is built for 3+ year holds as infrastructure opens.
> - **Grades the neighborhood, not the inside of the flat:** You still need a site visit, building inspection, and legal title check before buying.
> - **Built for outer-MMR growth corridors:** Works best comparing suburban corridors and transit catchments, rather than ultra-luxury one-off South Mumbai towers or street-by-street flipping inside a single locality.

---

## Who It's For

* **Homebuyers** checking whether a quoted price in Thane, Navi Mumbai, Panvel, Kalyan–Dombivli, Mira–Bhayandar, Vasai–Virar, or Bhiwandi matches neighborhood fundamentals, calculating exact stamp duty/EMI, and filtering out flood or RERA-delay pockets.
* **Long-term investors & analysts** comparing liquid active suburbs against earlier-stage frontier pockets, stress-testing 2026–2029 metro/tunnel delays, and comparing 2–5 neighborhoods side-by-side.
* **ML & data-science reviewers** exploring an end-to-end geospatial, graph-ML, causal-inference, explainability, and gated-CT system that documents its own leakage audits rather than hiding them.

---

## Website Interface & Visual Walkthrough

Every view in the web app (`http://localhost:5173`) shares one live MapLibre + deck.gl WebGL canvas and connects directly to the FastAPI v2.3.0 backend (`http://127.0.0.1:8000`). Use the top navigation bar to switch across views, the **Region Switcher** (`MMR`, `Pune`, `Nagpur`, `Nashik`, `Sambhajinagar`), or global locality/H3 search.

### 1. Story Map Lenses & Live Micro-Market Screener

- **Story Map Lenses (`#/`):** Scrolling through the narrative shifts the same 3D hex map across fair-value gap (jade = undervalued, vermilion = rich), scheduled `2026–2029` metro/expressway corridors (marigold), 3-year re-rating, and flood risk spikes.
- **Screener (`#/screener`):** Switch between `Investable alpha`, `Structural boom`, `Value gap today`, and `Frontier discovery`, filter by corridor or `Exclude HIGH_FLOOD`, and read each row's dual split-bar (today's entry gap vs. modelled 3-year upside).

| Story — Infrastructure & Map Lenses (`#/`) | Screener — 3D Alpha Map & Lenses (`#/screener`) |
| :---: | :---: |
| ![Story Infrastructure Corridors](assets/screenshots/02_story_lenses.png) | ![Screener Hero 3D Map](assets/screenshots/03_screener_hero.png) |

| Screener — Ranked Split-Bars & Flood Filters (`#/screener`) | Discovery — 36-District Statewide Radar (`#/discovery`) |
| :---: | :---: |
| ![Screener Ranked Table](assets/screenshots/04_screener_table.png) | ![Statewide 36-District Discovery](assets/screenshots/05_discovery.png) |

- **Discovery (`#/discovery`):** Scans **8,841** larger H3 Res-6 cells across all **36 Maharashtra districts** using satellite build-up, nightlights, terrain slope, and expressway gravity, highlighting **127** auto-detected frontier clusters and blind held-out landmark validations.

### 2. Micro-Market Dossier, TreeSHAP & Deal Underwriting

Click any hexagon or search hit to open its full Dossier (`#/dossier/:h3_id`):

| Dossier Hero & ST-GATv2 Spillovers (`#/dossier/...`) | Rupee TreeSHAP Waterfall & 32Q Telemetry |
| :---: | :---: |
| ![Dossier Hero and ST-GATv2 Arcs](assets/screenshots/06_dossier_hero.png) | ![TreeSHAP Waterfall and 32Q Telemetry](assets/screenshots/07_dossier_shap_telemetry.png) |

| FY 2026–27 Deal & 3Y Net IRR Calculator | Constraint Matchmaker (`#/matchmaker`) |
| :---: | :---: |
| ![Deal Calculator and 3Y Net IRR](assets/screenshots/08_dossier_deal_irr.png) | ![Constraint Matchmaker with Airoli IT](assets/screenshots/09_matchmaker.png) |

- **TreeSHAP & Telemetry:** Reconciles base MMR rate plus seven physical driver buckets down to exact fair rupee `q50`, paired with interactive `2019Q1–2026Q4` satellite, VIIRS nightlight, and MahaRERA trends.
- **Deal Calculator & LOPO Stress Test:** Toggle `2026–2029` metro/tunnel delays to isolate organic growth, then compute FY 2026–27 all-in cash outlay (including female buyer stamp-duty rebate and GST), monthly EMI vs. net rent, and 4 Net IRR scenarios.
- **Matchmaker (`#/matchmaker`):** Filter cells by rupee ticket budget, minimum carpet area, OSRM road commute to your workplace hub (`BKC`, `Airoli IT`, etc.), and flood/delay tolerance.

### 3. Side-by-Side Compare & Gated Model Audit

| Compare — Marigold `BEST` Beacons (`#/compare`) | Audit — CQR Gauge & 7 Promotion Gates (`#/audit`) |
| :---: | :---: |
| ![Compare Matrix with BEST Beacons](assets/screenshots/10_compare.png) | ![Audit CQR Gauge and Promotion Gates](assets/screenshots/11_audit.png) |

- **Compare (`#/compare`):** Line up 2–5 shortlisted neighbourhoods side by side; marigold `BEST` badges immediately mark the leader on asking rate, value gap, 3-year re-rating, commute time, and flood safety.
- **Audit (`#/audit`):** Inspect the live active release ID, out-of-hex error (`10.10%`), `80%` CQR coverage gauge (`80.65%` vs. `75%–88%` target band), all 7 automated promotion gates, loaded serving artifacts, and drift history.

---

# System Architecture

Everything below explains **each layer, data flow, model boundary, explainability engine, gated MLOps promoter, and API contract** visually. All diagrams reflect the live `v2.2.0` codebase.

---

## 1. End-to-End System Architecture

Notice the **strict physical firewall**: property prices **never** enter the feature matrix—they act solely as training/evaluation targets and post-hoc asking-price benchmarks.

```mermaid
flowchart TB
    subgraph SRC["1. Open-Source Data Modalities (Zero Prices as Inputs)"]
        S1["Satellite Imagery<br/>Sentinel-2 CNN + NDBI + NDVI + VIIRS"]
        S2["MMR Infrastructure<br/>14 Mega-Projects / 61 Milestones"]
        S3["Road and Rail Access<br/>OSRM Drive Times + 135 Rail Stations"]
        S4["Civic Ecosystem (OSM)<br/>7,885 POIs + 4,781 Arterials"]
        S5["MahaRERA Registry<br/>Launches, Extensions, Promoter HHI"]
        S6["Terrain and Climate<br/>SRTM Elevation + JRC Water + Pop Density"]
    end

    subgraph TGT["Targets Only (Isolated Firewall)"]
        M1["MagicBricks + Makaan + Square Yards<br/>Anchored to RBI HPI and NHB RESIDEX"]
    end

    subgraph PANEL["2. Master Spatiotemporal Panel"]
        P1["mmr_panel.parquet<br/>209 H3 Hexes x 32 Quarters (2019Q1-2026Q4)<br/>6,688 rows x 163 cols"]
        P2["mmr_dynamic_edges.parquet<br/>33,634 Dynamic Graph Edges<br/>Avg degree 10.163 at 2026Q4"]
    end

    subgraph ENG["3. Audited ML, Causal & Explainability Engines"]
        E1["Current Fair-Value AVM (E3)<br/>ST-GATv2 + CatBoost + Hex-Grouped CQR"]
        E2["Boom Engine v2.2<br/>Stage 1 CatBoost + Causal Replay + OOH Trees"]
        E3["Phase 5 Causal Inference<br/>Hex-Clustered Orthogonal DML"]
        E4["Leakage Kill-Test<br/>kill_test_boom_v2.py"]
        E5["Explainability Exporter<br/>Grouped TreeSHAP + LOPO Delays + Comps + Thesis"]
    end

    subgraph MLOPS["4. Gated Continuous Retraining & Serving Artifacts"]
        A1["urban_alpha_live_2026q3.parquet (209 x 60)<br/>gatv2_attention_2026q3.parquet"]
        A2["urban_alpha_explainability_2026q3.json<br/>(209 hexes, 1.0 MB)"]
        A3["Audited Benchmark CSVs<br/>Phase 2, 4, 5 + Boom v2.2"]
        CT["retrain_and_promote.py<br/>Accuracy + Kill-Test + pytest Gates<br/>-> active_release.json + drift_log.csv"]
    end

    subgraph SERV["5. Serving & Presentation"]
        API["FastAPI v2.2.0 (17 Endpoints)<br/>Strict finite JSON + Hex & Infra GeoJSON<br/>Deal/IRR Calc + Matchmaker + Hot Reload<br/>19/19 pytest contracts"]
        UI["Frontend (React + TypeScript)<br/>MapLibre GL + deck.gl H3 & Arcs + Dossier"]
    end

    S1 & S2 & S3 & S4 & S5 & S6 --> P1
    S2 --> P2
    P1 & P2 --> E1 & E2 & E5
    P1 --> E3
    M1 -.->|"y_true target only"| E1 & E5
    M1 -.->|"OOS validation only"| E2
    M1 -.->|"outcome y only"| E3
    E2 --> E4
    E4 -.->|"blocks GATv2 deltas"| E2
    E1 & E2 & E3 --> A1
    E5 --> A2
    E1 & E2 & E3 & E4 --> A3
    A1 & A2 & A3 --> CT
    CT -->|"Atomic Release + Reload"| API
    P1 & P2 --> API
    API --> UI
```

---

## 2. Data Ingestion & Spatial Panel Assembly

Every raw source is projected onto the same **209-cell H3 hexagonal grid** across seven outer-MMR corridors, generating `6,688` hex-quarter rows (`209 × 32`).

```mermaid
flowchart LR
    subgraph ING["Ingestion Scripts (src/ingestion/)"]
        I1["infra_events.py<br/>Tracks announced_q, start_q,<br/>planned_open_q, actual_open_q"]
        I2["osm_road_commute.py<br/>Queries OSRM for 209 hexes x 6 hubs<br/>+ road_circuity_ratio"]
        I3["Satellite + Terrain Loaders<br/>NDBI, NDVI, VIIRS, CNN emb,<br/>SRTM, JRC Flood"]
        I4["MahaRERA + Label Hygiene<br/>Makaan GPS n>=3 -> village_clean<br/>Scrubs Mumbai promoter strings"]
    end

    subgraph HUB["6 Major Job / Transit Hubs"]
        H["BKC | Lower Parel<br/>Thane Wagle | Airoli IT<br/>CBD Belapur | NMIA"]
    end

    subgraph PROC["Processed Artifacts (data/processed/)"]
        D1["infra_events.parquet<br/>61 milestones / 14 projects"]
        D2["hex_infra_quarterly.parquet<br/>6,688 rows"]
        D3["mmr_dynamic_edges.parquet<br/>33,634 edges"]
        D4["hex_road_commute.parquet<br/>209 x 10 cols (used by /recommend)"]
        D5["hex_osm_amenities.parquet<br/>civic / commercial / livability"]
        D6["mmr_panel.parquet<br/>6,688 x 163 cols<br/>+ k=1 spatial neighbor rings"]
    end

    I1 --> D1 & D2 & D3
    I2 <--> H
    I2 --> D4
    D1 & D2 & D4 & D5 -->|"market_panel.py"| D6
    I3 & I4 -->|"market_panel.py"| D6
```

<details>
<summary><b>Interactive Deep Dive: Corridor-Level Road Commutes & Circuity Ratios (OSRM)</b></summary>

Road circuity ratio captures physical barriers like Thane Creek, Vasai Creek, and Sanjay Gandhi National Park (SGNP)—where straight-line distance badly underestimates real driving time.

| Corridor | BKC (min) | Thane Wagle (min) | Belapur (min) | Min Job Hub (min) | Circuity Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Thane** | 34.58 | 15.46 | 39.24 | 14.67 | 1.26 |
| **Navi Mumbai** | 38.14 | 30.36 | 19.69 | 13.39 | 1.45 |
| **Bhiwandi** | 47.31 | 28.33 | 51.01 | 28.33 | 1.25 |
| **Mira–Bhayandar** | 41.91 | 40.47 | 65.50 | 40.14 | 1.35 |
| **Panvel** | 56.66 | 48.60 | 25.65 | 25.65 | 1.41 |
| **Kalyan–Dombivli** | 52.02 | 33.04 | 44.52 | 31.11 | 1.42 |
| **Vasai–Virar** | 64.08 | 57.62 | 82.65 | 57.62 | 1.36 |

</details>

<details>
<summary><b>Interactive Deep Dive: Orthogonal 51-Feature Physical Stack (`tabular.py` & `st_gnn.py`)</b></summary>

Pruned from `69` collinear columns to `51` orthogonal pure-physical features (`45` engineered + `6` in-fold Sentinel-2 PCA components) to prevent small-sample tree dilution. Zero portal/listing prices are used as inputs; two features are lagged official macro indices (`official_index_lag1`, `official_yoy_lag1`):

- **Demographic, Terrain & MahaRERA (`22` features):** `pop_density_per_km2`, `elev_mean_m`, `flood_risk_index`, `cum_projects`, `new_projects_launched`, `launches_4q_rolling`, `launch_velocity_yoy`, `active_projects`, `extension_rate`, `promoter_hhi`, `supply_pressure_index`, `liquidity_risk_score`, `official_index_lag1`, `official_yoy_lag1`, `dist_nearest_mall_km`, `dist_nearest_office_km`, `osm_civic_index`, `osm_commercial_index`, `osm_livability_index`, `nbr1_ndbi_mean`, `nbr1_viirs_rad_mean`, `nbr1_osm_livability_index`.
- **Infrastructure & Barrier-Aware Connectivity (`17` features):** `dist_nearest_open_infra_km`, `dist_nearest_uc_infra_km`, `infra_operational_score`, `infra_pipeline_score`, `avg_hub_commute_min`, `commute_time_saved_min`, `dist_nearest_rail_km`, `osm_rail_access_score`, `road_tt_bkc_min`, `road_tt_thane_wagle_min`, `road_tt_airoli_min`, `road_tt_belapur_min`, `road_tt_nmia_min`, `road_avg_hub_min`, `road_min_job_hub_min`, `road_circuity_ratio`, `nbr1_road_avg_hub_min`.
- **Satellite Summaries & Embeddings (`12` features):** `cnn_pred_delta_ndbi`, `cnn_pred_ndbi`, `ndbi_mean`, `ndvi_mean`, `viirs_rad_mean`, `viirs_rad_yoy_growth`, plus `6` in-fold PCA components (`sat_pca_00`..`sat_pca_05`) fit strictly on training rows.
- **Ablation (`A5`):** Removes all `17` infrastructure/connectivity features (`34` total) to measure pure connectivity value.
- **Geo Check (`A3`):** Adds `corridor`, `lat`, `lon` (`54` total) strictly for comparison against pure-physical models.

</details>

---

## 3. Current Fair-Value Engine (`E3` + Hex-Grouped CQR)

`E3` prices a hex today by combining **sharp local thresholds** (`CatBoost`) with **dynamic spatial spillover attention across transit edges** (`ST-GATv2`), then wrapping the output in **Hex-Grouped Conformalized Quantile Regression (CQR)** so the `[q10, q90]` interval targets ~80% empirical coverage even on unseen hexagons.

```mermaid
flowchart LR
    X["45 Physical Features<br/>(Zero Portal/Listing Prices; 2 Lagged Macro Indices)"] --> PREP["In-Fold Preprocessing<br/>Median Impute + Scale"]
    EMB["Raw Sentinel-2 CNN<br/>Embeddings"] --> PCA["In-Fold 6-Comp PCA<br/>(Fit on Train Only)"]
    PCA --> F51["51 Orthogonal Features"]
    PREP --> F51

    F51 --> CB["CatBoost Quantile<br/>(A4 Pure-Physical)<br/>q10, q50, q90"]

    F51 --> SEQ["Temporal Window<br/>(209 x 4Q x 51)"]
    G["Dynamic Transit Graph<br/>N=209, T=32, Avg deg 10.163"] --> GAT["ST-GATv2 Ensemble<br/>(G1: GRU + GATv2Conv)<br/>5 Seeds | GPU"]
    SEQ --> GAT
    GAT --> ATT["Top-3 Attention<br/>Spillover Weights"]

    CB --> BLEND["E3 Ensemble Blend<br/>50% CatBoost + 50% ST-GATv2<br/>Non-Crossing Enforce"]
    GAT --> BLEND

    BLEND --> CQR["Hex-Grouped CQR<br/>Calibrate q_hat<br/>(Live 2026Q3: +0.0385)"]
    CQR --> OUT["Intrinsic Fair Value<br/>fair_q10_sqft<br/>fair_q50_sqft<br/>fair_q90_sqft"]
```

### Real Example: Learned ST-GATv2 Spatial Spillovers

When pricing **Kalwa (`87608b50bffffff`)**, the graph attention layer automatically anchors valuation on the geographically connected Kalwa–Thane–Airoli corridor—matching real bridge and commute flows without hard-coding them.

```mermaid
graph LR
    K0(("Target Hex<br/>Kalwa<br/>87608b50bffffff"))
    N1["#1 Kalwa<br/>87608b424ffffff"]
    N2["#2 Thane<br/>87608b425ffffff"]
    N3["#3 Airoli<br/>87608b556ffffff"]

    K0 -->|"attention 0.1569"| N1
    K0 -->|"attention 0.1465"| N2
    K0 -->|"attention 0.1457"| N3
```

---

## 4. Boom Engine v2.2: Causal Replay & OOH Trees Counterfactual

Rather than letting a neural network extrapolate out-of-distribution, `src/models/boom_engine_v2.py` isolates **causal future state simulation** from **variance-stable Out-of-Hex Trees re-rating**.

```mermaid
flowchart TB
    T0["Origin State (X_t)<br/>Backtest: 2022Q3 | Live: 2026Q3"] --> S1["Stage 1 Physical Forecast<br/>(CatBoost trained <= origin_q)<br/>ΔNDBI | ΔVIIRS | ΔRERA | Boom Pctile"]

    INF["infra_events.parquet<br/>Strict filter: announced_q <= origin_q"] --> REP["Causal Commissioning Replay<br/>Opens if planned_open_q <= t_fut + 1Q<br/>(Never reads future actual_open_q)"]
    REP --> HUB["Hub-Specific Impact Matrix<br/>e.g. Metro L5 hits Thane/Airoli,<br/>NOT Belapur/NMIA<br/>Capped at -30% per hub"]

    S1 & HUB --> XF["Counterfactual Future State (X_fut)<br/>Refreshes k=1 neighbor context"]

    subgraph OOH["Mitigated Out-of-Hex Trees (5-Fold GroupKFold)"]
        DROP["1. Drop zero-variance cols<br/>(std <= 1e-6 in training)"]
        CLAMP["2. Safe [p01, p99] clamping<br/>on shifted X_fut values"]
        EXCL["3. Exclude UC pipeline and macro<br/>(prevents pipeline-vanished penalty)"]
        TREES["4. 50/50 CatBoost + LightGBM<br/>Hex i NEVER in training for hex i"]
        DROP --> CLAMP --> EXCL --> TREES
    end

    T0 & XF --> OOH
    OOH --> DELTA["ooh_rerating_3y_pct<br/>exp(v_fut - v_now) - 1"]

    DELTA & S1 & HUB --> SCORE["next_boom_v2_score<br/>55% Re-Rating + 25% Demand Pull<br/>+ 20% Opening Catalyst - Convex Risk"]

    RISK["Convex Unpriced-Risk Penalty<br/>0.30 * flood^1.5 + 0.20 * liq^1.5<br/>+ 0.08 * supply_rank"] --> SCORE
    SCORE --> FINAL["proj_2029_sqft = fair_q50_sqft<br/>x (1 + ooh_rerating_3y_pct / 100)"]
```

> [!TIP]
> **Why `COUNTERFACTUAL_EXCLUDE` matters:** An earlier draft left `dist_nearest_uc_infra_km` and `infra_pipeline_score` inside the counterfactual AVM. When a Metro line finished building, those pipeline scores dropped to zero—triggering a fake `-14.65%` "pipeline vanished" penalty in Vasai–Virar. Excluding under-construction and macro-index columns fixed that completely.

---

## 5. MMR Infrastructure Commissioning Timeline

Planned opening quarters (`planned_open_q`) modeled inside the causal replay engine—showing which catalysts drive the **blind `2022Q3 → 2026Q3` backtest** versus the **live `2026Q3 → 2029Q3` forecast** (and served as `LineString` corridors + `Point` stations on `/api/v1/infrastructure/geojson`).

```mermaid
gantt
    title MMR Mega-Project Planned Commissioning Windows (Causal Schedule Replay)
    dateFormat YYYY-MM-DD
    axisFormat %Y

    section Evaluation Windows
    Blind Backtest (2022Q3 to 2026Q3) :active, w1, 2022-07-01, 2026-09-30
    Live Forecast (2026Q3 to 2029Q3)  :active, w2, 2026-07-01, 2029-09-30

    section Backtest Window (2022Q3 - 2026Q3)
    NM_METRO_L1 (planned 2022Q4)      :milestone, m1, 2022-11-15, 0d
    ATAL_SETU_MTHL (planned 2023Q4)   :milestone, m2, 2023-11-15, 0d
    NMIA_AIRPORT (planned 2025Q2)     :milestone, m3, 2025-05-15, 0d
    METRO_L9_P1 (planned 2025Q4)      :milestone, m4, 2025-11-15, 0d

    section Live Catalysts (2026Q3 - 2029Q3)
    METRO_L4_4A (planned 2026Q4)      :milestone, m5, 2026-11-15, 0d
    METRO_L9_P2 (planned 2026Q4)      :milestone, m6, 2026-11-15, 0d
    ULWE_COASTAL_ROAD (2027Q2)        :crit, milestone, m7, 2027-05-15, 0d
    AIROLI_KATAI_FWY (2027Q4)         :crit, milestone, m8, 2027-11-15, 0d
    METRO_L5_P1 (planned 2028Q4)      :milestone, m9, 2028-11-15, 0d
    THANE_BORIVALI_TUNNEL (2028Q4)    :crit, milestone, m10, 2028-11-15, 0d
    KHARGHAR_TURBHE_LINK (2028Q4)     :crit, milestone, m11, 2028-11-15, 0d
```

<details>
<summary><b>Interactive Deep Dive: 4 Road/Tunnel Projects Added + Hub Impact Weights</b></summary>

Three additional longer-dated metro lines (`METRO_L5_P2`, `METRO_L12`, `METRO_L13`) sit beyond the `2029Q3` opening horizon inside the graph (`PIPELINE_POST_2029`). All 14 projects carry explicit hub-specific weights (`PROJECT_HUB_WEIGHTS`) so a project in Bhiwandi does not artificially slash travel times to Belapur or NMIA:

| Project ID | Mode | Announced / Start | Planned Open | BKC | Lower Parel | Thane Wagle | Airoli | Belapur | NMIA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NM_METRO_L1` | Metro | — | `2022Q4` | 0.15 | 0.10 | 0.15 | 0.40 | **1.00** | 0.80 |
| `ATAL_SETU_MTHL` | Sea Link | — | `2023Q4` | 0.85 | **1.00** | 0.05 | 0.10 | 0.25 | 0.60 |
| `NMIA_AIRPORT` | Airport | — | `2025Q2` | 0.20 | 0.20 | 0.10 | 0.20 | 0.60 | **1.00** |
| `METRO_L9_P1` / `P2` | Metro | — | `2025Q4` / `2026Q4` | **0.90** | 0.85 | 0.20 | 0.10 | 0.05 | 0.05 |
| `METRO_L4_4A` | Metro | — | `2026Q4` | 0.95 | 0.85 | **1.00** | 0.50 | 0.20 | 0.10 |
| `ULWE_COASTAL_ROAD` | Expressway | `2021Q4` / `2023Q3` | `2027Q2` | 0.60 | 0.65 | 0.10 | 0.15 | 0.65 | **1.00** |
| `AIROLI_KATAI_FWY` | Expressway | `2017Q4` / `2019Q4` | `2027Q4` | 0.45 | 0.35 | 0.55 | **1.00** | 0.45 | 0.30 |
| `METRO_L5_P1` | Metro | — | `2028Q4` | 0.35 | 0.25 | **1.00** | 0.65 | 0.10 | 0.05 |
| `THANE_BORIVALI_TUNNEL` | Expressway | `2022Q3` / `2024Q3` | `2028Q4` | 0.85 | 0.80 | **0.90** | 0.35 | 0.10 | 0.10 |
| `KHARGHAR_TURBHE_LINK` | Expressway | `2022Q2` / `2024Q4` | `2028Q4` | 0.45 | 0.40 | 0.35 | 0.70 | **0.95** | 0.75 |
| `METRO_L5_P2` | Metro | — | Beyond `2029Q3` | 0.30 | 0.20 | **0.90** | 0.55 | 0.10 | 0.05 |
| `METRO_L12` | Metro | — | Beyond `2029Q3` | 0.25 | 0.20 | 0.40 | 0.80 | **0.95** | 0.85 |
| `METRO_L13` | Metro | — | Beyond `2029Q3` | **0.85** | 0.80 | 0.20 | 0.10 | 0.05 | 0.05 |

> **Hand-specified priors:** `PROJECT_HUB_WEIGHTS` (above) and the `next_boom_v2_score` weights are analyst priors, not estimated parameters. Re-estimate them only once observed post-opening price outcomes are available.

</details>

---

## 6. The Leakage Kill-Test Audit

An earlier counterfactual prototype using in-sample `E3` (with ST-GATv2) appeared to hit **`+0.73` Spearman**. Instead of celebrating it, `src/evaluation/kill_test_boom_v2.py` ran four adversarial diagnostics to separate genuine predictive alpha from bounce and scaling artifacts:

```mermaid
flowchart TD
    START["Suspicious Signal<br/>In-Sample E3 Re-Rating: +0.7336 rho"] --> Q1{"Test 1: Pure Bounce Baseline<br/>(-log P22) alone?"}
    Q1 -->|"All=+0.5501 | Partial=+0.0332"| Q2{"Test 2: Training Variance<br/>in 2021Q2 + 2022Q3?"}

    Q2 -->|"infra_op / dist_open / tt_saved<br/>std = 0.0000 (constant!)"| Q3{"Test 3: Strict Out-of-Hex<br/>GroupKFold + Partial(|logP22)"}

    Q3 --> G["OOH ST-GATv2<br/>std 0.391 -> 0.324 (compressed)<br/>Bounce corr: +0.406<br/>exact_both Partial: -0.1618<br/>2Y Double-Blind: -0.1257"]
    Q3 --> T["OOH Trees (CatBoost+LGBM)<br/>std 0.324 -> 0.333 (stable)<br/>Bounce corr: -0.009<br/>exact_both Partial: +0.3645<br/>2Y Double-Blind: +0.1284"]

    G --> REJ["REJECTED for Counterfactuals<br/>(Kept strictly for current Fair Value)"]
    T --> PROM["PROMOTED to Boom Engine v2.2<br/>Enforced via pytest + CT gate:<br/>abs(bounce) < 0.15 and partial > 0.25"]
```

> [!WARNING]
> **What caused the false `+0.73`?** ST-GATv2 applies `StandardScaler` + a 4-step GRU. Because zero projects in `infra_events.parquet` were open in `2021Q2 + 2022Q3`, flipping operational transit columns on in `fut_26` pushed inputs to `±6σ` clipping bounds and compressed `v_fut` variance—mathematically reproducing `-log(P22)` mean-reversion. Trees naturally ignore zero-variance columns during training and therefore kept clean, bounce-free slopes.

---

## 7. Explainability, Delay Stress-Testing & Decision Tools

`src/models/export_explainability.py` precomputes four zero-latency explainability artifacts per hex (`urban_alpha_explainability_2026q3.json`, `1.0 MB`), while FastAPI layers statutory deal math and buyer matchmaking directly on top—**zero runtime ML inference, zero LLM hallucinations**.

```mermaid
flowchart LR
    subgraph EXP["Offline Explainability Export (export_explainability.py)"]
        SH["1. Grouped OOH TreeSHAP<br/>51 features -> 6 Physical Buckets<br/>+ ST-GATv2 Spillover Delta<br/>(Exact ₹ reconciliation to fair_q50)"]
        LO["2. LOPO Catalyst Attribution<br/>9 Replays: Base + Physical-Only<br/>+ 7 Leave-One-Project-Out Runs"]
        CM["3. Physical Comps Matcher<br/>Cosine Similarity on 51 Features<br/>Top-3 Observed Liquid Neighbors"]
        TH["4. Deterministic Auto-Thesis<br/>2-Sentence Buyer/Investor Brief<br/>(Fair Value + Catalysts + Risks)"]
    end

    JSON["urban_alpha_explainability_2026q3.json<br/>Preloaded in ArtifactStore"]

    subgraph DEC["Live Decision & Discovery Endpoints (FastAPI)"]
        ST["GET /hex/{id}/stress-test<br/>Toggle 1..7 delayed projects<br/>bounded by physical-only floor"]
        DC["POST /hex/{id}/deal-calculator<br/>FY 2026-27 Stamp Duty (7%/6%),<br/>Reg (₹30k cap), GST (0/1/5%),<br/>EMI vs Rent & 4x 3Y Net IRR"]
        RC["POST /recommend<br/>Budget + Hub OSRM Commute +<br/>Flood/RERA caps + Priority Weights"]
        SC["GET /search & GET /compare<br/>Autocomplete fly-to & 2-5 hex<br/>side-by-side winner matrix"]
    end

    SH & LO & CM & TH --> JSON
    JSON --> ST & DC & SC
    RC
```

<details>
<summary><b>Interactive Deep Dive: Sample Reconciled Explainability Output (Kalwa / <code>87608b50bffffff</code>)</b></summary>

* **SHAP Waterfall Reconciliation:** `MMR Base ₹9,793` + `7 Grouped Buckets` = **`₹16,364/sqft`** (matches `fair_q50_sqft` to the exact rupee, anchored by `+₹2,737/sqft` from Job-Hub Road Access).
* **LOPO Project Attribution:** Separates **Organic Build-Out** (`physical_only_rerating_3y_pct`) from **Joint 2026–2029 Infra Lift** and individual project slippage (e.g., `METRO_L4_4A` at `3.94 km` / `Majiwada`, `METRO_L5_P1` at `4.20 km` / `Balkum Naka`).
* **Top Physical Comp:** **Airoli (`87608b509ffffff`)** — `81.7%` physical similarity, `2.43 km` away, `₹15,819/sqft` fair value.
* **Deal Calculator Statutory Rules (FY 2026–27 Outer-MMR):**
  * **Stamp Duty:** `7%` Male / Joint (M+F) (5% base + 1% Metro Cess + 1% municipal surcharge/LBT); `6%` Sole Female / Two Women.
  * **Registration:** `1%` capped at `₹30,000` above `₹30L`.
  * **GST:** `0%` Ready-to-move (OC), `1%` Affordable UC (`≤ 60 sq.m / 645.83 sq.ft.` and `≤ ₹45L`), `5%` Standard UC.
  * **Provenance:** FY 2026–27 statutory rates are implemented constants in `src/api/main.py` (`deal_calculator`); they are not legal advice and have not been checked against a gazette notification—confirm with current Maharashtra IGR/state rules before production use.
  * **Financing Default:** `8.75%` floating home loan (post-Dec 2026 RBI 6.00% repo baseline), `15%` net rental maintenance/vacancy haircut, bisection-solved 36-month levered & unlevered Net IRR across `base_2029`, `infra_delayed`, `downside_cqr10`, and `upside_cqr90`.

</details>

---

## 8. Investment Tier Classification (`209` MMR Hexes)

`assign_investment_tier()` in `src/models/export_live_scores.py` maps every hexagon into one actionable tier:

```mermaid
flowchart TD
    S["209 MMR H3 Hexes"] --> C1{"obs_price_sqft<br/>is present?"}
    C1 -->|"No (NaN)"| T1["Unpriced Frontier Discovery<br/>(81 hexes)"]
    C1 -->|"Yes (Liquid)"| C2{"flood >= 0.50 OR<br/>liquidity_risk >= 0.50?"}
    C2 -->|"Yes"| T2["High-Risk Caution<br/>(Flood / Delay)<br/>(42 hexes)"]
    C2 -->|"No"| C3{"(gap >= 5% AND catalyst)<br/>OR (gap >= -3% AND rerate >= 18%)?"}
    C3 -->|"Yes"| T3["High-Conviction<br/>Boom + Value<br/>(23 hexes)"]
    C3 -->|"No"| C4{"value_gap_pct >= 8%?"}
    C4 -->|"Yes"| T4["Undervalued Fundamental<br/>(8 hexes)"]
    C4 -->|"No"| C5{"value_gap_pct <= -10% AND<br/>rerate < 10%?"}
    C5 -->|"Yes"| T5["Rich / Overpriced<br/>(18 hexes)"]
    C5 -->|"No"| T6["Fairly Valued / Hold<br/>(37 hexes)"]
```

```mermaid
pie showData
    title Live 2026Q3 MMR Portfolio Breakdown (209 Hexes)
    "Unpriced Frontier Discovery" : 81
    "High-Risk Caution (Flood or Delay)" : 42
    "Fairly Valued or Hold" : 37
    "High-Conviction Boom + Value" : 23
    "Rich or Overpriced" : 18
    "Undervalued Fundamental" : 8
```

---

## 9. Gated Continuous Retraining & Zero-Downtime Hot Reload

Because MMR real estate, satellite composites, MahaRERA, and infrastructure milestones evolve quarterly—and streaming weight updates would break 5-fold Out-of-Hex boundaries and CQR coverage—UrbanAlpha stays fresh via **Gated Continuous Retraining (`src/pipelines/retrain_and_promote.py`)**.

```mermaid
flowchart LR
    TRIG["Quarterly / Scheduled Trigger<br/>retrain_and_promote.py<br/>(or --skip-train audit)"] --> PIPE["1. Full Pipeline Rebuild<br/>infra -> panel -> tabular -> st_gnn<br/>-> boom_v2 -> live_scores -> explainability"]

    PIPE --> DRIFT["2. Drift & Health Audit<br/>Append snapshot metrics to<br/>artifacts/monitoring/drift_log.csv"]

    DRIFT --> GATES{"3. Automated Promotion Gates<br/>• Live MdAPE <= 12.5%<br/>• Live & OOS CQR Cov@80% in [0.75, 0.88]<br/>• abs(Bounce) < 0.15 (strict & full)<br/>• Partial rho > 0.25 (strict & full)<br/>• hex_count == 209<br/>• pytest 19/19 PASS"}

    GATES -->|"ANY FAIL"| BLOCK["Promotion BLOCKED (exit 1)<br/>Champion stays active"]
    GATES -->|"ALL PASS"| SNAP["4. Versioned Snapshot<br/>artifacts/releases/{quarter}_{ts}/<br/>(Rollback archive, gitignored)"]

    SNAP --> PTR["5. Atomic Pointer Swap<br/>artifacts/active_release.json"]
    PTR --> RELOAD["6. Optional Zero-Downtime Reload<br/>POST /api/v1/admin/reload<br/>(X-Admin-Token protected)"]
```

---

## 10. FastAPI Serving Layer & Request Lifecycle

At startup, FastAPI uses an async `lifespan` handler to preload all Parquets and the explainability JSON bundle into `ArtifactStore` once in memory, enforces strict RFC-8259 finite JSON via `_clean_json()` (`bool` checked before `int`, `NaN`/`Infinity` mapped to `null`), and supports token-protected hot reloads.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / MapLibre UI
    participant F as FastAPI v2.2.0
    participant S as ArtifactStore (In-Memory)
    participant D as Disk Parquets & JSON

    F->>D: lifespan startup -> store.load()
    D-->>S: live_2026q3, attn, explainability (1MB),<br/>panel, hex_gdf, infra (61), road_commute

    C->>F: GET /api/v1/screener/boom?segment=LIQUID
    F->>S: require_live()
    Note over F: Filter LIQUID, exclude HIGH_FLOOD,<br/>exclude net upside <= 0, compute<br/>investable_alpha_score (clip -40..+80)
    F->>F: _clean_json() (NaN/Inf -> null)
    F-->>C: 200 OK Ranked opportunities

    C->>F: GET /api/v1/hex/{h3_id}
    F->>S: summary + explainability + top-3 GATv2 + 32Q history
    F-->>C: 200 OK Full micro-market dossier (or 404)

    C->>F: POST /api/v1/hex/{h3_id}/deal-calculator
    F->>S: lookup fair bands, rent, LOPO catalyst attribution
    Note over F: Apply FY 2026-27 MH stamp duty/GST,<br/>EMI amort & 4-scenario 3Y Net IRR
    F-->>C: 200 OK Full financial & scenario breakdown

    C->>F: POST /api/v1/admin/reload (X-Admin-Token)
    F->>S: Validate token -> store.load()
    F-->>C: 200 OK Zero-downtime reloaded (or 401)
```

---

## Statewide Maharashtra Cluster Discovery (2026–2030)

An unbiased, price-blind emergence radar covering all **36 Maharashtra districts** across **8,841 H3 Resolution-6 hexagons** (~36.1 km² each). Built from 2019–2026 Google Earth Engine telemetry (Dynamic World built-up/bare fractions, VIIRS nighttime radiance, SRTM slope/elevation, WorldCover) plus operational and 2026–2030 pipeline infrastructure gravity.

### Leave-District-Out Validation (`v2.1-calibrated-watershed`)
Trained strictly on 2019–2021 features to predict 2021–2025 physical takeoffs (top 5% statewide built-up + VIIRS surge) under **6-fold `StratifiedGroupKFold` grouped by district** using a Logloss-calibrated monotonic `CatBoost + HistGradientBoosting` ensemble:

| Slice | Cells (`n`) | ROC-AUC | PR-AUC (vs. Random) | Precision@50 (Lift) |
| :--- | :---: | :---: | :---: | :---: |
| **Statewide Pooled** | 8,000 | **0.9292** | **0.4949** (`9.9×`) | **78.0%** (`15.6×`) |
| **Unmapped Districts Only** *(outside 5 metros)* | 7,882 | **0.9192** | **0.4060** (`9.8×`) | `14.5×` lift |
| **Greenfield Frontier** *(`dw_built < 0.22`)* | 7,846 | **0.9203** | **0.4421** (`10.9×`) | `16.3×` lift |

* **Blind Historical Landmark Recovery:** 9/9 confirmed 2021–2025 boom pockets (Bhiwandi, Sinnar, Ulwe/NMIA, Chakan, Kagal, Shendra AURIC, Hadapsar/Wagholi, Hinjewadi West, MIHAN) flagged inside the **Top 0.1%–1.1% statewide** while their entire district was held out.
* **Monotonic Catalyst Uplift:** Guaranteed non-negative (`+0.00pp` to `+12.14pp`) across Vadhavan Port, VAMC, Pune Ring Road, Jalna–Nanded, and Shaktipeeth Expressways.
* **Auto-Discovered 2026–2030 Clusters:** **127** disambiguated clusters via 2-ring local-peak watershed clustering — **66 Greenfield Frontier** (54 net-new) and **61 Active Expansion** (45 net-new).

### Discovery API Endpoints (`/api/v1/discovery/*`)
| Endpoint | Description |
| :--- | :--- |
| `GET /api/v1/discovery/summary` | LDO CV metrics, blind landmark recovery, driver importances, and filter metadata |
| `GET /api/v1/discovery/clusters` | Filterable & sortable Tier A/B cluster leaderboard (`tier`, `net_new_only`, `archetype`, `district`, `sort_by`) |
| `GET /api/v1/discovery/clusters/{cluster_id}` | Per-hex `2021 → 2026` telemetry dossier and RFC 7946 GeoJSON polygons |
| `GET /api/v1/discovery/geojson` | Res-6 hexagon `FeatureCollection` for the single-WebGL `MapStage` discovery scene |
| `GET /api/v1/discovery/districts` | 36-district Maharashtra emergence rollup |

---

# Audited Benchmarks

> [!IMPORTANT]
> **Keep validation regimes separate:** Multi-region Spatial Out-of-Hex CV (`10.10%` global MdAPE, cross-conformal OOS coverage `81.64%`) measures pricing an unseen hex *today* given current market conditions. Strict Temporal OOS (`10.56%` MdAPE) measures generalizing *forward in time* across an unseen property portal.

## Multi-Region Out-of-Hex Validation (`2026Q3`, Zero Hex Leakage)

Evaluated via **5-fold `StratifiedGroupKFold`** (stratified by `region_id`, grouped by `h3_id` with nested cross-conformal CQR and isolated per-region graph components). Expansion regions train strictly on observed `2026Q3` snapshots to avoid backcast leakage.

| Slice | OOS Hexes (`n`) | MdAPE | Log $R^2$ | Spearman $\rho$ | Within-Corr $\rho$ | Hit@15% | OOS Cov@80% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Pooled (5 Regions)** | **403** | **10.10%** | **0.9011** | **0.9494** | **0.3180** | **67.7%** | **81.64%** |
| MMR *(pooled slice)* | 128 | 9.64% | 0.8073 | 0.8919 | 0.3550 | 68.8% | 80.47% |
| PMR (Pune) | 151 | 11.23% | 0.7161 | 0.8316 | 0.4482 | 64.9% | 82.12% |
| Nagpur | 38 | 10.84% | 0.4557 | 0.6533 | 0.4925 | 65.8% | 71.05% |
| Nashik | 39 | 12.04% | 0.1764 | 0.4901 | 0.0179 | 66.7% | 84.62% |
| Chhatrapati Sambhajinagar | 47 | 7.01% | 0.7688 | 0.8107 | 0.1602 | 76.6% | 89.36% |
| *Prior MMR-Only Baseline (`v2.2.0`)* | *128* | *10.42%* | *0.8335* | *0.9042* | *0.4736* | *71.9%* | *81.25%* |

> **Known Limitations & Scaling Notes:**
> - **Within-corridor trade-off on MMR:** Pooling across 5 regions using universal hub features (`road_tt_primary_cbd_min`, `road_tt_nearest_it_hub_min`, `road_tt_airport_min`) improved MMR median error (`10.42% -> 9.64%`) while reducing MMR within-corridor rank correlation (`0.4736 -> 0.3550`). Future scaling should retain a global base model and add threshold-gated local residual adapters for deep metros (`n_obs >= 150`).
> - **Tier-2 sample depth:** Nashik (`n=39`) sits in a tight ₹4,050–₹5,950/sqft band, yielding usable ballpark estimates (`66.7%` within ±15%) but weak intra-corridor ranking.
> - **Historical backtest scope:** Multi-year snapshots (2021–2026) and the 4-year blind zero-bounce backtest are MMR-only; PMR, Nagpur, Nashik, and Sambhajinagar currently train cross-sectionally on `2026Q3`.

<details>
<summary><b>Expand Historical MMR-Only Fair-Value, Boom & Causal Scorecards</b></summary>

| Module & Validation Regime | Winning Model | Key Verified Metrics |
| :--- | :--- | :--- |
| **Current Fair Value — Strict Temporal OOS (`<=2024Q2 → 2026Q3`)** | **`E3` + CQR** | **R² `0.7407`** \| **MdAPE `10.56%`** \| **Hit@±15% `66.4%`** \| **Spearman `0.9052`** \| **Within `0.5146`** \| **Cov@80% `85.16%`** |
| **Physical Boom Forecast — Stage 1 OOS (`8Q` & `12Q`)** | Stage 1 `CatBoost` (`B4`) | **8Q (`n=1,672`):** Spearman `+0.4998` \| AUC `0.7412` \| Top-20 Precision `56.2%` (2.25× lift) · **12Q (`n=836`):** Spearman `+0.3952` \| AUC `0.7039` \| Top-20 Precision `61.3%` (2.45× lift) |
| **Price Re-Rating — Blind 4Y (`STRICT`, `exact_both`, `n=59`)** | **OOH Trees v2.2** | **All `+0.3317`** \| **Partial(`\|logP22`) `+0.3645`** \| **Bounce `-0.0099`** \| **Spread `+23.6pp`** \| **BeatMed `79%`** |
| **Causal Uplift & Risk — Phase 5 DML** | Orthogonal DML | **`-10 min` commute `+6.63%`** ($p < 0.0001$) \| **Open ≤3 km `+12.26%`** ($p=0.021$) vs **UC ≤4 km `+4.30%`** ($p=0.380$) \| **Flood $p=0.98$ / Delay $p=0.91$** |

</details>

<details>
<summary><b>Expand Full Phase 2 & Phase 4 AVM Tables (Pooled OOS, 2026Q3 Fold & LOCO Extrapolation)</b></summary>

#### Pooled OOS (`2024Q2 Makaan + 2026Q3 Square Yards`, `n=311` total eval rows)

| Model | Feats | Spearman | Within-Corr | R² (log) | MdAPE | Hit@±15% | Cov@80% | Width (log) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_corridor_median` | 3 | 0.8112 | — | 0.5286 | 17.00% | 43.1% | 0.7685 | 0.6446 |
| `A1_ridge_pure_phys_pca` | 51 | 0.7608 | 0.3258 | 0.1223 | 25.26% | 30.2% | 0.6527 | 0.6647 |
| `A2_lgbm_pure_phys_pca` | 51 | 0.8014 | 0.3306 | 0.5701 | 15.86% | 46.9% | 0.8071 | 0.7112 |
| `A3_catboost_geo_phys_pca` | 54 | 0.8273 | **0.4376** | **0.5856** | 15.10% | 49.5% | 0.7556 | 0.5411 |
| `A4_catboost_pure_phys_pca` | 51 | 0.8094 | 0.3551 | 0.5426 | 15.22% | 48.2% | 0.7588 | 0.6178 |
| `A5_ablation_no_infra_pca` | 34 | 0.7340 | 0.2131 | 0.4434 | 17.66% | 44.7% | 0.7556 | 0.7183 |
| `G1_st_gatv2_pure_phys` | 51 | 0.8008 | 0.3377 | 0.5068 | 16.12% | 48.2% | 0.6881 | 0.5502 |
| **`E3_ensemble_gatv2_catboost`** | **51** | **0.8287** | **0.3904** | **0.5838** | **13.47%** | **54.7%** | **0.7363** | **0.5840** |

#### Strict Temporal OOS — `2026Q3` Square Yards Fold (`n=128`)

| Model | Spearman | Within-Corr | R² (log) | MdAPE | Hit@±15% | Cov@80% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_corridor_median` | 0.8528 | — | 0.5488 | 17.02% | 39.8% | 0.8203 |
| `A1_ridge_pure_phys_pca` | 0.8568 | 0.4250 | -0.2990 | 40.43% | 15.6% | 0.4844 |
| `A2_lgbm_pure_phys_pca` | 0.8928 | 0.3803 | 0.6087 | 15.94% | 46.9% | 0.8516 |
| `A4_catboost_pure_phys_pca` | 0.8948 | 0.4432 | 0.6150 | 15.92% | 46.1% | 0.8125 |
| `G1_st_gatv2_pure_phys` | 0.8726 | 0.4058 | **0.7310** | 11.33% | 60.2% | 0.8750 |
| **`E3_ensemble_gatv2_catboost`** | **0.9052** | **0.5146** | **0.7407** | **10.56%** | **66.4%** | **0.8516** |

#### Leave-One-Corridor-Out (`LOCO → 2026Q3` `CatBoost_PurePhys`)

| Held-Out Corridor | Within-Corr `rho` | MdAPE | Cov@80% | Readout |
| :--- | :---: | :---: | :---: | :--- |
| **Kalyan–Dombivli** | -0.0329 | **9.01%** | 1.0000 | Strong level transfer |
| **Vasai–Virar** | -0.3416 | **9.22%** | 0.6667 | Strong level transfer |
| **Panvel** | **+0.4868** | **11.94%** | 0.9286 | Strong level & rank transfer |
| **Navi Mumbai** | +0.4593 | 31.86% | 0.3846 | Premium ceiling shift |
| **Thane** | +0.3539 | 43.56% | 0.0400 | Premium ceiling shift |

</details>

<details>
<summary><b>Expand Full Boom Engine v2.2 Backtest & Live Corridor Summary</b></summary>

#### Mitigated Boom v2.2 Blind 4Y Backtest (`2022Q3 → 2026Q3`, OOH Trees)

| Run Mode & Subset | `std(v_now → v_fut)` | All `rho` | Within `rho` | Partial(`\|logP22`) | Bounce(`-logP22`) | Spread (Top-Bot Q) | Beat Median |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STRICT_ZERO_2026_OSM_OSRM` — All (`n=110`)** | `0.299 → 0.314` | +0.2947 | +0.1532 | **+0.3354** | +0.0202 | **+28.9pp** | 67% |
| **`STRICT_ZERO_2026_OSM_OSRM` — `exact_both` (`n=59`)** | `0.299 → 0.314` | **+0.3317** | +0.0857 | **+0.3645** | **-0.0099** | **+23.6pp** | **79%** |
| `FULL_WITH_OSM_OSRM` — All (`n=110`) | `0.305 → 0.306` | +0.2360 | +0.0829 | +0.2424 | +0.0501 | +26.1pp | 59% |
| `FULL_WITH_OSM_OSRM` — `exact_both` (`n=59`) | `0.305 → 0.306` | +0.3267 | **+0.2131** | +0.2921 | +0.1276 | +23.1pp | 64% |

#### Live `2026Q3 → 2029Q3` Corridor Summary (`/api/v1/corridors/summary`)

| Corridor | Median Ask (₹/sqft) | Median Fair (₹/sqft) | Median 3Y Re-Rating | Avg Commute Gain (min) |
| :--- | :---: | :---: | :---: | :---: |
| **Bhiwandi** | ₹7,979 | ₹8,800 | **+18.15%** | 7.54 |
| **Kalyan–Dombivli** | ₹8,200 | ₹8,221 | **+16.20%** | 5.57 |
| **Mira–Bhayandar** | ₹12,588 | ₹12,106 | **+13.23%** | 6.42 |
| **Thane** | ₹17,168 | ₹15,975 | +9.10% | **9.49** |
| **Vasai–Virar** | ₹8,025 | ₹8,011 | +4.13% | 1.50 |
| **Navi Mumbai** | ₹16,477 | ₹14,932 | +3.47% | 5.47 |
| **Panvel** | ₹9,745 | ₹9,102 | +2.31% | 2.43 |

</details>

<details>
<summary><b>Expand Exact Scoring Formulas & API Ranking Logic</b></summary>

* **Flood Risk Flag (`flood_risk_flag`):** `HIGH_FLOOD` (`>= 0.50`), `MODERATE` (`0.30–0.49`), `LOW` (`< 0.30`).
* **Boom v2.2 Price-Blind Structural Score (`next_boom_v2_score`):**
  ```text
  demand_pull = 0.55 * rank_pct(pred_d_viirs_12q) + 0.45 * rank_pct(pred_d_ndbi_12q)
  risk_pen    = 0.30 * (flood^1.5) + 0.20 * (liquidity^1.5) + 0.08 * rank_pct(supply_pressure_index)
  score       = 0.55 * rank_pct(ooh_rerating_3y_pct) + 0.25 * demand_pull
                + 0.20 * rank_pct(sched_opening_catalyst) - risk_pen
  ```
* **API Price-Aware Investable Alpha Score (`investable_alpha_score`):**
  ```text
  total_implied_upside_3y_pct = (proj_2029_sqft / obs_price_sqft - 1) * 100
  flood_pen = 1 - 0.35 * clip(flood_risk_index, 0, 1)
  liq_pen   = 1 - 0.25 * clip(liquidity_risk_score, 0, 1)
  investable_alpha_score = clip(total_implied_upside_3y_pct, -40, 80) * flood_pen * liq_pen
  ```
  Default filters on `/api/v1/screener/boom`: `segment=LIQUID`, `exclude_high_flood=true`, `exclude_overpriced=true`.

</details>

---

## Known Technical Scope Limits

* **Single historical macro cycle:** Return backtesting spans one 4-year cycle (`2022Q3 → 2026Q3`, `n=59` strict exact-hex pairs) using cross-portal asking prices rather than registered deed transactions.
* **Bhiwandi basis fallback:** Bhiwandi has `< 3` matched portal hexes in the calibration intersection, so `build_real_market.py` uses the MMR-wide matched-hex portal ratio to keep the carpet-vs-SBU basis consistent; its level is less independently anchored than other corridors.
* **3–4 year horizon:** The double-blind 2-year check (`2024Q2 → 2026Q3`, `n=127`) drops to `Partial(|logP24) = +0.1284` for Trees (`-0.1257` for GATv2), confirming short-term returns are dominated by listing noise.
* **Corridor/catchment selector:** Return Rank IC is stronger across corridors and transit catchments (`+0.3645` partial) than strictly within one corridor (`+0.0857` strict / `+0.2131` with OSM/OSRM). Within-corridor selection in the live API pairs `E3` Value Gap with flood and RERA delay filters.

---

## Repository Structure

<details>
<summary><b>Click to expand full module layout</b></summary>

```text
UrbanAlpha/
├── src/
│   ├── ingestion/
│   │   ├── infra_events.py               # 61 milestones / 14 MMR projects + dynamic edges
│   │   ├── osm_road_commute.py           # Barrier-aware OSRM travel times & circuity ratios
│   │   └── market_panel.py               # Master 6,688 x 163 hex-quarter panel builder
│   ├── models/
│   │   ├── tabular.py                    # Phase 2 physical AVM (Ridge/LGBM/CatBoost) + CQR
│   │   ├── st_gnn.py                     # Phase 4 ST-GATv2 + E3 ensemble
│   │   ├── boom_engine.py                # Stage 1 physical boom features & regressors
│   │   ├── boom_engine_v2.py             # Mitigated OOH Trees counterfactual + causal replay
│   │   ├── export_live_scores.py         # Unified 209-hex x 60-col live serving export
│   │   └── export_explainability.py      # Grouped TreeSHAP, LOPO delays, comps & auto-theses
│   ├── evaluation/
│   │   ├── metrics.py                    # CQR calibration, MdAPE, Spearman, screening score
│   │   └── kill_test_boom_v2.py          # Bounce, compression, OOH & double-blind audit
│   ├── pipelines/
│   │   └── retrain_and_promote.py        # Gated continuous retraining, drift log & release promoter
│   └── api/
│       └── main.py                       # Unified FastAPI v2.2.0 REST + GeoJSON backend (17 routes)
├── tests/
│   └── test_api.py                       # 19 contract, SHAP, tax/IRR, matchmaker & guardrail tests
├── data/processed/                       # Panel, hex geometries, infra, OSM/OSRM Parquets
├── artifacts/
│   ├── active_release.json               # Current promoted release manifest (atomic pointer)
│   ├── monitoring/drift_log.csv          # Live snapshot accuracy & promotion audit history
│   ├── benchmarks/                       # Audited Phase 2/4/5 & Boom v2.2 CSVs
│   ├── predictions/                      # Live Parquet, GATv2 attention & explainability JSON
│   └── releases/                         # Versioned rollback snapshots (gitignored)
├── pyproject.toml                        # uv dependencies + pytest pythonpath config
└── README.md
```

</details>

---

## Quickstart (Windows / PowerShell + `uv`)

<details open>
<summary><b>1. Full Rebuild, Explainability & Gated Release Promotion</b></summary>

```powershell
# Infrastructure graph, road times, and master panel
uv run python src/ingestion/infra_events.py
uv run python src/ingestion/osm_road_commute.py
uv run python src/ingestion/market_panel.py

# Train & benchmark Fair-Value AVMs (Phase 2 + Phase 4)
uv run python src/models/tabular.py
uv run python src/models/st_gnn.py --seeds 5 --window 4

# Run mitigated Boom Engine v2.2 & adversarial leakage kill-test
uv run python src/models/boom_engine_v2.py --seeds 5
uv run python src/evaluation/kill_test_boom_v2.py

# Export unified 209-hex serving artifact & SHAP/LOPO explainability bundle
uv run python src/models/export_live_scores.py --seeds-per-fold 2
uv run python src/models/export_explainability.py

# Or run the entire gated CT pipeline + release promotion in one command:
uv run python src/pipelines/retrain_and_promote.py --quarter 2026Q3
# Fast audit & release promotion without retraining:
uv run python src/pipelines/retrain_and_promote.py --skip-train
```

</details>

<details open>
<summary><b>2. Contract Tests & FastAPI Server</b></summary>

```powershell
# Run all 19 backend contract tests plus the 5 artifact/doc parity checks (24 total)
uv run pytest tests/test_api.py tests/test_artifact_parity.py -v

# Start FastAPI server (Interactive Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
uv run uvicorn src.api.main:app --reload --port 8000
```

</details>

<details>
<summary><b>3. PowerShell API Smoke Test Snippets</b></summary>

```powershell
# Health & live monitoring freshness
Invoke-RestMethod [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) | ConvertTo-Json -Depth 4
Invoke-RestMethod [http://127.0.0.1:8000/api/v1/monitoring/status](http://127.0.0.1:8000/api/v1/monitoring/status) | ConvertTo-Json -Depth 4

# Ranked investable boom screener
(Invoke-RestMethod "[http://127.0.0.1:8000/api/v1/screener/boom?segment=LIQUID&limit=8](http://127.0.0.1:8000/api/v1/screener/boom?segment=LIQUID&limit=8)").opportunities |
  Format-Table corridor, locality_label, obs_price_sqft, fair_q50_sqft, proj_2029_sqft, total_implied_upside_3y_pct, investable_alpha_score, flood_risk_flag

# Delay stress-test + FY 2026-27 Deal/IRR calculator on top liquid hex
$topHex = (Invoke-RestMethod "[http://127.0.0.1:8000/api/v1/screener/boom?limit=1](http://127.0.0.1:8000/api/v1/screener/boom?limit=1)").opportunities[0].h3_id
Invoke-RestMethod "[http://127.0.0.1:8000/api/v1/hex/$topHex/stress-test?delay_projects=METRO_L5_P1](http://127.0.0.1:8000/api/v1/hex/$topHex/stress-test?delay_projects=METRO_L5_P1)" | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post "[http://127.0.0.1:8000/api/v1/hex/$topHex/deal-calculator](http://127.0.0.1:8000/api/v1/hex/$topHex/deal-calculator)" -ContentType "application/json" -Body '{"carpet_area_sqft":750,"buyer_type":"male","property_status":"ready"}' | ConvertTo-Json -Depth 4

# Constraint-based buyer matchmaker
Invoke-RestMethod -Method Post "[http://127.0.0.1:8000/api/v1/recommend](http://127.0.0.1:8000/api/v1/recommend)" -ContentType "application/json" -Body '{"max_budget_lakhs":110,"min_carpet_sqft":700,"work_hub":"airoli","max_commute_min":45,"priority":"balanced"}' | ConvertTo-Json -Depth 4
```

</details>

---

## API v2.3.0 Multi-Region Endpoints

- `GET /api/v1/regions` — Active Maharashtra region registry with map camera presets, bounding boxes, job hubs, corridors, stamp duty rules, and live hex stats.
- `?region={mmr|pmr|nagpur|nashik|sambhajinagar}` supported on `/api/v1/hexes`, `/api/v1/hexes/geojson`, `/api/v1/screener/boom`, `/api/v1/screener/top`, `/api/v1/corridors/summary`, `/api/v1/infrastructure`, `/api/v1/infrastructure/geojson`, and `/api/v1/search`.
- `POST /api/v1/recommend` — Accepts optional `region` and regional `work_hub` IDs (e.g., `hinjewadi`, `mihan_sez`, `satpur_midc`, `shendra_auric`).
- `POST /api/v1/hex/{h3_id}/deal-calculator` — Applies dynamic FY 2026–27 Maharashtra jurisdiction stamp duty and female rebate rules per hex.

### Core Map, Screener & Market Intelligence

| Method & Path | Purpose | Key Params / Body |
| :--- | :--- | :--- |
| `GET /health` | Service status, version, 8 artifact load checks, hex count (`209`) | — |
| `GET /api/v1/benchmarks` | Audited CSV tables for Phase 2/4 AVM, Phase 5 DML, and Boom v2.2 | — |
| `GET /api/v1/corridors/summary` | Corridor-level medians, yields, commute gains, CATE uplift | — |
| `GET /api/v1/infrastructure` | All 61 milestones across 14 MMR projects with timelines — machine-facing tabular JSON counterpart to `/geojson` (frontend map consumes `/geojson`) | — |
| `GET /api/v1/infrastructure/geojson` | GeoJSON `FeatureCollection` of project `LineString` tracks + 61 station `Point`s | `status=OPEN\|CATALYST_2026_2029\|PIPELINE_POST_2029`, `mode` |
| `GET /api/v1/hexes` | Filtered, sortable list of MMR H3 hexes | `corridor`, `segment`, `tier`, `exclude_high_flood`, `unpriced_catalyst_only`, `max_price_sqft`, `max_flood_risk`, `sort_by`, `descending`, `limit` |
| `GET /api/v1/hexes/geojson` | GeoJSON `FeatureCollection` of all 209 H3 polygons | `corridor` |
| `GET /api/v1/screener/boom` | Ranked `2026Q3 → 2029Q3` opportunities | `segment=LIQUID\|FRONTIER\|ALL`, `rank_by=investable_alpha\|structural_boom`, `exclude_high_flood=true`, `exclude_overpriced=true`, `corridor`, `limit` |
| `GET /api/v1/screener/top` | Ranked current Fair-Value Gap opportunities | `limit`, `corridor`, `exclude_high_flood`, `include_frontier` |

### Explainability, Discovery & Buyer Decision Engine

| Method & Path | Purpose | Key Params / Body |
| :--- | :--- | :--- |
| `GET /api/v1/hex/{h3_id}` | Full dossier: E3 Fair Value + CQR, 2029 forecast, **SHAP waterfall, LOPO catalysts, top-3 comps, auto-thesis**, GATv2 spillovers, 32Q history | — |
| `GET /api/v1/hex/{h3_id}/stress-test` | Instant `"What if Project X slips past 2029?"` counterfactual | `delay_projects=METRO_L5_P1,THANE_BORIVALI_TUNNEL` |
| `POST /api/v1/hex/{h3_id}/deal-calculator` | FY 2026–27 MH stamp duty/GST, EMI vs. rent, negotiation verdict & 4-scenario 3Y Net IRR | JSON: `carpet_area_sqft`, `quoted_price_sqft`, `buyer_type`, `property_status`, `down_payment_pct`, `loan_interest_rate_pct`, `loan_tenure_years`, `delay_projects` |
| `POST /api/v1/recommend` | Constraint-based suburb matchmaker using OSRM hub drive times & soft priority weights | JSON: `max_budget_lakhs`, `min_carpet_sqft`, `work_hub`, `max_commute_min`, `corridors`, `exclude_high_flood`, `max_rera_delay_pct`, `priority`, `limit` |
| `GET /api/v1/search` | Instant locality, corridor, and H3 ID autocomplete for map fly-to | `q` (min 2 chars), `limit` |
| `GET /api/v1/compare` | Side-by-side comparison of 2–5 hexes with per-metric winners | `h3_ids=id1,id2,id3` (2–5 IDs) |

### MLOps Monitoring & Zero-Downtime Reload

| Method & Path | Purpose | Key Params / Headers |
| :--- | :--- | :--- |
| `GET /api/v1/monitoring/status` | Active release manifest, live OOH MdAPE & CQR coverage, recent drift log | — |
| `POST /api/v1/admin/reload` | Token-protected zero-downtime in-memory artifact reload | Header: `X-Admin-Token` (required env `URBANALPHA_ADMIN_TOKEN`; fails closed with `503` when unset, `401` on mismatch) |

---

## Verification Checklist

- [x] Zero-portal/listing-price physical AVM (`E3`: ST-GATv2 + CatBoost + Hex-Grouped CQR; two lagged official macro indices, no listing prices)
- [x] OSM civic POIs (`7,885`), barrier-aware OSRM commutes, and 14-project / 61-milestone infra graph
- [x] Zero-bounce Boom Engine v2.2 audit (`kill_test_boom_v2.py`) and Phase 5 DML causal checks
- [x] Precomputed explainability bundle (`export_explainability.py`: Grouped TreeSHAP, LOPO delays, top-3 comps, auto-theses)
- [x] Unified FastAPI `v2.2.0` backend (`17` endpoints: GeoJSON hexes & infra corridors, FY 2026–27 Deal/IRR calculator, buyer matchmaker, search, compare, stress-test, monitoring & hot reload)
- [x] Gated Continuous Retraining & atomic release promoter (`src/pipelines/retrain_and_promote.py`) with Release #1 promoted
- [x] `pytest tests/test_api.py` — `19/19` passing (incl. exact SHAP reconciliation, tax rules, auth, and zero-bounce guardrail)
- [x] `pytest tests/test_artifact_parity.py` — 209/209 SHAP reconciliation, zero non-finite/quantile crossings, cross-conformal OOS CQR, README/facts.ts/CSV/release parity
- [x] Interactive React + TypeScript + MapLibre GL / deck.gl H3 6-view workspace (Map, Screener, Dossier, Matchmaker, Compare, Audit)
- [ ] Docker Compose packaging (`api` + `frontend`)
- [ ] **v3 Data Upgrades:** IGR Maharashtra Index-II registered deed prices, unit-level MahaRERA sales absorption, MMRDA/CIDCO/NAINA zoning & TOD FSI overlays, multi-cycle (`2016–2026`) price history