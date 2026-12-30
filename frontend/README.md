# UrbanAlpha frontend

```powershell
# terminal 1, in the UrbanAlpha repo
uv run uvicorn src.api.main:app --port 8000
# terminal 2, in this folder
npm install
npm run dev
```

Dev server proxies `/api` and `/health` to port 8000. For a separate API host set `VITE_API_URL` (needs CORS there).

## Check against your backend
`src/lib/api.ts` reads these names, taken from the README rather than from the code:
`h3_id, corridor, locality_label, obs_price_sqft, fair_q10/q50/q90_sqft, value_gap_pct, ooh_rerating_3y_pct, proj_2029_sqft, flood_risk_index, liquidity_risk_score, supply_pressure_index, extension_rate, investment_tier, gatv2_spatial_spillovers`.
A name that differs shows as "—" or a grey cell.

Projects, corridor medians and benchmarks are read from `src/data/facts.ts`, not from their endpoints.
See `design.md` for the design system.
