# Final Twin Silent Demo Video Click Script

Date: 2026-06-17

Target length: 2 to 8 minutes.

Use `video=1` for the recording. It hides internal QA/debug placeholder copy while preserving source chips and data-truth labels.

## Golden Case To Use

Use this exact case for the thesis/video capture:

- Region: `phase3_9_secondary_area_LPN-S000000006019`
- Display area / dropdown label: `LPN-S006019`
- Scenario family: `boundary_safe_2`
- Full scenario ID: `pf_surrogate_v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas_v3_online_011_batch_2::phase3_9_secondary_area_LPN_S000000006019::boundary_safe_2`
- EV station / EV point: `137778`
- EV terminal: `public_ev:000`
- Station capacity: `5.06 kW`
- Station coordinates: `51.43160099533819, -0.1981789875706473`
- Best time index: `36` / displayed as step `37`

This is the best current real demo case because it has the V3 physical dashboard bundle, support-backed solved PF replay, finite chart data, a selected EV station, 48-step EV trace evidence, and live selected-station advisory execution with an audit ID when the advisory API is running.

Important truth boundary: no current station has a proven observed per-car `station_session_timeline.parquet` ledger. The Sessions tab correctly shows station/PCC or area EV scenario trace evidence, not real per-car sessions.

## Preflight

Start the full Docker stack:

```powershell
cd .
docker compose -f docker-compose.advisory.yml up --build
```

If Docker previously failed on a locked Chrome profile, close Chrome/Playwright windows and remove `.tmp\prompt3-chrome-profile-*`, then run the command again.

Use these exact URLs after the stack is healthy:

```text
Login / grid opening:
http://127.0.0.1:4174/final-twin?demo=chart-ready&video=1

Direct grid shot after login:
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=chart-ready&video=1

Direct EV station Sessions shot:
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=golden&video=1

Direct EV station Advisory shot:
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=golden-ev&video=1

Direct Admin shot:
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=golden-admin&video=1
```

Do not record from bare preview if it shows `Support API needed`. If port `4174` is stale while the support server is running, use `http://127.0.0.1:5178` with the same query strings.

## Spline Badge Note

The current 21st.dev/Spline robot scene renders `Built with Spline` inside the canvas. The React package does not expose an official `hideLogo` prop and the badge is not a separate DOM element. For a no-logo recording, export/provide a licensed no-logo Spline scene and set:

```powershell
$env:VITE_LOGIN_ROBOT_SCENE_URL="https://prod.spline.design/YOUR_NO_LOGO_SCENE/scene.splinecode"
docker compose -f docker-compose.advisory.yml up --build
```

## Login Segment

1. Open:

```text
http://127.0.0.1:4174/final-twin?demo=chart-ready&video=1
```

2. Start recording on the login page.
3. Move the cursor over the 3D robot for 3 to 5 seconds.
4. Click `Operator ID`.
5. Type `OP-VIDEO-GRID`.
6. Click `Authorization Key`.
7. Type `SNEAKY_GEAS_2026`.
8. Click `Initialize Terminal`.
9. Wait until the Final Twin dashboard finishes loading.

## Segment 1: Grid Operator Overview

Goal: show the system as a solved physical grid twin.

1. Confirm the URL resolves to `demo=chart-ready&video=1`.
2. Pause on the title/header for 3 seconds.
3. Pause over `Demo source state`.
4. Move across the `Live operating summary` cards.
5. Scroll until the map and the right-side timeline charts are visible together.
6. Click `Electrical` under `Layer Presets`.
7. Pause on the topology/map for 5 seconds.
8. Click `Demand`.
9. Move the time slider around step `37`.
10. Pause on the visible scenario charts.

If you see `Support API needed`, stop and switch to the Docker/support-backed URL above. Do not record that state for the marketing cut.

## Segment 2: Exact EV Point / Station Sessions

Goal: show the strongest available EV point with trace evidence and clean session wording.

Best route:

```text
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=golden&video=1
```

Manual path if starting from Segment 1:

1. Click the `EV Operator` role card.
2. In the station list, click station `137778`.
3. If you use the map, click the public EV marker for `public_ev:000` in area `LPN-S006019`; it is the station with ID `137778`.
4. Open the `Sessions` tab.
5. Pause on the `Scenario EV trace evidence` header.
6. Move across the compact cards:
   - `Trace source`
   - `Session ledger`
   - `Current EV`
   - `Peak EV`
   - `Scenario energy`
7. Pause on the 48-step EV trace chart for 5 to 8 seconds.
8. Click `Source details` once, pause briefly, then collapse it before moving on.

Do not open or imply per-car session rows. They do not exist yet as a proven dashboard ledger.

## Segment 3: EV Station Advisory

Goal: show the station-specific advisory bridge and live evaluation.

Best route:

```text
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=golden-ev&video=1
```

Steps:

1. Open or click the `Advisory` tab for station `137778`.
2. Pause on the snapshot/context status.
3. Click `Run live advisory`.
4. Wait for the result.
5. Pause on:
   - verdict
   - allowed kW / counter-offer fields
   - reason codes
   - UQ/OOD flags
   - audit ID
   - source label

The current live runtime may label the response `Live API / mock model`. That is correct: it proves live API execution and audit creation, but it is not an operational approval.

## Segment 4: Admin Command Center

Goal: show the system is auditable without exposing raw tables as the main user story.

Best route:

```text
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=golden-admin&video=1
```

Steps:

1. Pause on `Admin command center`.
2. Click `Check support API`.
3. Click `Check advisory API`.
4. Click `Active model`.
5. Click `Advisory SAFE fixture` only as an API-contract/demo request.
6. Pause on the response status cards.
7. Optional: open one raw/detail view for 2 seconds, then return to the polished command center.

## Segment 5: Advisory Runtime Route

Goal: show the advisory system as its own runtime surface.

1. Open:

```text
http://127.0.0.1:4174/advisory-runtime
```

2. Pause on the runtime header/status.
3. Choose `SAFE` if a request selector is visible.
4. Run/evaluate the request.
5. Pause on verdict, allowed power/counter-offer fields, reason codes, and model/source status.
6. Optionally repeat quickly for `NEAR`.

## Closing Shot

Return to:

```text
http://127.0.0.1:4174/final-twin?grant=SNEAKY_GEAS_2026&demo=chart-ready&video=1
```

Scroll so the map and solved PF charts are visible together. Pause for 6 to 10 seconds, then stop recording.

## What Not To Show

- Do not use a random first-loaded region/scenario.
- Do not use a short scenario label instead of the full scenario ID.
- Do not show old `Data QA outlier` warnings.
- Do not show MCP/local command placeholder text.
- Do not show raw tables as normal user evidence.
- Do not present PCC/area EV trace as a real per-car session ledger.
- Do not present fixture advisory responses as live operational approvals.
- Do not record from a route that says `Support API needed`.
- Do not linger on unavailable OPF overlays; this pass is about the PF/advisory dashboard path.

## Best One-Line Story For The Video

The dashboard starts from a V3 physical grid twin, inspects solved PF stress, follows one EV station into its scenario trace and advisory context, runs the live advisory path, then shows the admin/API evidence layer that makes the result auditable.
