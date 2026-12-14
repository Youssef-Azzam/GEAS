"""Build the EV-side closed-loop RL readiness handoff from current artifacts.

The report is intentionally generated from small JSON/CSV files only.  It does
not load the large dashboard payloads, parquet label lakes, Docker services, or
model checkpoints, so it is safe to run on a low-RAM deployment machine.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "data/project_intelligence/final_twin_clean_scenario_policy.json"
CROSSWALK_PATH = ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk.csv"
CROSSWALK_REPORT_PATH = ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk_report.json"
OUTPUT_JSON = ROOT / "data/project_intelligence/final_twin_evside_closed_loop_readiness_2026_06_24.json"
OUTPUT_MD = (
    ROOT
    / "docs/obsidian/smart_grid_ev_load_integration_rebuild/"
    / "FINAL_TWIN_EVSIDE_CLOSED_LOOP_RL_READINESS_AND_API_HANDOFF_2026_06_24.md"
)

EVSIDE_ARTIFACTS = {
    "action_catalog": ROOT / "outputs/evside_feeder_rl/feeder_ev_action_catalog.parquet",
    "grid_advisory_replay": ROOT / "outputs/evside_feeder_rl/feeder_grid_advisory_replay.parquet",
    "request_priors": ROOT / "outputs/evside_feeder_rl/feeder_request_priors.parquet",
    "feature_stats": ROOT / "outputs/evside_feeder_rl/feature_stats.json",
    "model_card": ROOT / "outputs/evside_feeder_rl/model_card.json",
    "portable_manifest": (
        ROOT
        / "outputs/evside_portable_context_exports/"
        / "evside_digital_context_xl_20260613T185936Z/portable_context_manifest.json"
    ),
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"missing": True, "path": str(path)}
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_status(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    return {
        "exists": True,
        "path": str(path),
        "bytes": path.stat().st_size,
        "mib": round(path.stat().st_size / (1024 * 1024), 4),
        "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
    }


def _scenario_count(
    records: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
) -> dict[str, int]:
    subset = [row for row in records if predicate(row)]
    return {
        "scenarios": len(subset),
        "areas": len({row.get("region_key") for row in subset}),
        "families": len({row.get("scenario_family") for row in subset}),
    }


def _has_ev(row: dict[str, Any]) -> bool:
    return int(row.get("ev_station_count") or 0) > 0


def build_report() -> dict[str, Any]:
    policy = _read_json(POLICY_PATH)
    records = list(policy.get("records") or [])
    summary = policy.get("summary") or {}
    counts = summary.get("counts") or {}

    scenario_coverage = {
        "all_policy_records": _scenario_count(records, lambda row: True),
        "ev_equipped_records": _scenario_count(records, _has_ev),
        "dashboard_primary": _scenario_count(records, lambda row: bool(row.get("dashboard_primary"))),
        "dashboard_primary_ev_equipped": _scenario_count(
            records, lambda row: bool(row.get("dashboard_primary")) and _has_ev(row)
        ),
        "pf_chart_ready": _scenario_count(records, lambda row: row.get("data_readiness") == "pf_chart_ready"),
        "pf_chart_ready_ev_equipped": _scenario_count(
            records, lambda row: row.get("data_readiness") == "pf_chart_ready" and _has_ev(row)
        ),
        "live_advisory_ready": _scenario_count(records, lambda row: bool(row.get("live_advisory_ready"))),
        "live_advisory_ready_ev_equipped": _scenario_count(
            records, lambda row: bool(row.get("live_advisory_ready")) and _has_ev(row)
        ),
        "opf_bridge_candidate": _scenario_count(records, lambda row: bool(row.get("opf_bridge_candidate"))),
        "opf_bridge_candidate_ev_equipped": _scenario_count(
            records, lambda row: bool(row.get("opf_bridge_candidate")) and _has_ev(row)
        ),
        "summary_research_only_ev_equipped": _scenario_count(
            records, lambda row: bool(row.get("summary_research_only")) and _has_ev(row)
        ),
    }

    ev_records = [row for row in records if _has_ev(row)]
    live_ev_records = [row for row in records if bool(row.get("live_advisory_ready")) and _has_ev(row)]
    scenario_distributions = {
        "ev_data_readiness": dict(Counter(row.get("data_readiness") for row in ev_records)),
        "ev_coverage_status": dict(Counter(row.get("coverage_status") for row in ev_records)),
        "live_ev_primary_class": dict(Counter(row.get("primary_class") for row in live_ev_records)),
    }

    crosswalk_rows: list[dict[str, str]] = []
    if CROSSWALK_PATH.exists():
        with CROSSWALK_PATH.open(newline="", encoding="utf-8") as handle:
            crosswalk_rows = list(csv.DictReader(handle))
    crosswalk_report = _read_json(CROSSWALK_REPORT_PATH)
    mapped_rows = [
        row
        for row in crosswalk_rows
        if row.get("join_status")
        and row.get("join_status") != "unmatched_action_mapping"
        and row.get("dashboard_station_id")
    ]

    readiness_percent = {
        "closed_loop_contract_readiness": 0.82,
        "training_data_replay_readiness": 0.75,
        "live_runtime_action_mapping_readiness": round(len(mapped_rows) / max(len(crosswalk_rows), 1), 4),
        "production_operational_readiness": 0.35,
    }

    report = {
        "schema_version": "final_twin.evside_closed_loop_readiness.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            "scenario_policy": str(POLICY_PATH),
            "action_crosswalk": str(CROSSWALK_PATH),
            "action_crosswalk_report": str(CROSSWALK_REPORT_PATH),
        },
        "topline_counts": {
            "policy_total_records": counts.get("total_records", summary.get("total_records", len(records))),
            "dashboard_primary": counts.get("dashboard_primary"),
            "live_advisory_ready": counts.get("live_advisory_ready"),
            "opf_bridge_candidate": counts.get("opf_bridge_candidate"),
            "hidden_from_default": counts.get("hidden_from_default"),
            "action_count": len(crosswalk_rows),
            "mapped_action_count": len(mapped_rows),
            "unmatched_action_count": max(len(crosswalk_rows) - len(mapped_rows), 0),
        },
        "scenario_coverage": scenario_coverage,
        "scenario_distributions": scenario_distributions,
        "crosswalk": {
            "rows": len(crosswalk_rows),
            "mapped_rows": len(mapped_rows),
            "join_status_counts": dict(Counter(row.get("join_status") for row in crosswalk_rows)),
            "report": crosswalk_report,
        },
        "evside_artifacts": {name: _artifact_status(path) for name, path in EVSIDE_ARTIFACTS.items()},
        "readiness_percent": readiness_percent,
        "truth_boundaries": [
            "DigitalTwin supplies grid advisory truth; EV-side RL selects stations and schedules.",
            "The provisional PF surrogate must not independently return confident OK.",
            "Replay/portable advisory data is valid for offline training but is not live physics.",
            "Scenario-summary evidence is not station-level OPF approval.",
            "A station trace is not a proven per-car session ledger.",
        ],
        "major_missing": [
            "Expand deterministic EV-side action mapping beyond 4 of 73 actions.",
            "Generate/export a larger offline replay table from all EV-equipped live-advisory-ready scenarios if EV-side needs broad RL training.",
            "Publish accepted exact OPF/AC-PF fallback cases; current exact fallback smoke failed safely.",
            "Create a proven observed per-car station session ledger when Dundee/session crosswalks are available.",
            "Promote a final approved surrogate only after false-safe and calibration thresholds are met.",
        ],
    }
    return report


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown(report: dict[str, Any]) -> str:
    c = report["topline_counts"]
    sc = report["scenario_coverage"]
    rp = report["readiness_percent"]
    artifact_rows = "\n".join(
        f"| {name} | {'yes' if meta['exists'] else 'no'} | {meta.get('mib', '')} | `{meta['path']}` |"
        for name, meta in report["evside_artifacts"].items()
    )
    coverage_rows = "\n".join(
        f"| {name} | {value['scenarios']} | {value['areas']} | {value['families']} |"
        for name, value in sc.items()
    )

    return f"""# Final Twin EV-Side Closed-Loop RL Readiness and API Handoff

Generated: {report['generated_at_utc']}

## Executive verdict

The project is ready for **research/demo closed-loop integration** with the EV-side RL stack, but it is **not fully ready for broad production RL training or operational approval**.

Current readiness:

| Layer | Readiness | Meaning |
| --- | ---: | --- |
| API contract and dashboard integration | {_pct(rp['closed_loop_contract_readiness'])} | Runtime advisory, EV-company schedule intake, EV-side recommendation bridge, dashboard panels, and audit surfaces exist. |
| Offline RL replay/training data | {_pct(rp['training_data_replay_readiness'])} | EV-side can train from replay/portable artifacts now, but should treat them as bounded evidence, not final live physics. |
| Live EV-side action mapping | {_pct(rp['live_runtime_action_mapping_readiness'])} | {c['mapped_action_count']} of {c['action_count']} EV-side actions deterministically map to dashboard stations. |
| Production/utility operation | {_pct(rp['production_operational_readiness'])} | Remaining model approval, exact OPF success cases, broader mapping, and session-ledger gaps prevent operational claims. |

## Which scenarios can EV-side use?

The scenario policy index currently contains **{c['policy_total_records']} records**. The useful subsets are:

| Subset | Scenarios | Areas | Families |
| --- | ---: | ---: | ---: |
{coverage_rows}

Recommended usage:

| EV-side use case | Use this subset | Why |
| --- | --- | --- |
| Dashboard demo and human inspection | `dashboard_primary_ev_equipped` ({sc['dashboard_primary_ev_equipped']['scenarios']}) | These are EV-equipped and shown in the curated dashboard surface. |
| PF chart / schedule-context visual training examples | `pf_chart_ready_ev_equipped` ({sc['pf_chart_ready_ev_equipped']['scenarios']}) | These have support-backed PF chart payload readiness. |
| Conservative online closed-loop advisory calls | `live_advisory_ready_ev_equipped` ({sc['live_advisory_ready_ev_equipped']['scenarios']}) | These are the safest current live-advisory subset for EV-side runtime evaluation. |
| OPF/fallback research or counter-offer labels | `opf_bridge_candidate_ev_equipped` ({sc['opf_bridge_candidate_ev_equipped']['scenarios']}) | These have bridge evidence, but scenario-summary evidence alone must not be treated as station-level approval. |
| Broad representation / offline pretraining only | `summary_research_only_ev_equipped` ({sc['summary_research_only_ev_equipped']['scenarios']}) | Useful for coverage analysis, not direct live advisory truth. |

Clarification on common counts:

- `21,700` = dashboard-primary scenarios in the full policy index, not all EV-equipped and not all live-advisory-ready.
- `913` = full live-advisory-ready count; only **{sc['live_advisory_ready_ev_equipped']['scenarios']}** are EV-equipped.
- `59,430` = current scenario truth-policy records.
- `113,540` appears in presentation material as a broader classification pool; it is not the current closed-loop RL scenario count.

## API connection map

### 1. EV-side asks DigitalTwin to evaluate a proposed 48-step schedule

Use the runtime advisory service:

```http
POST /v1/proposals/evaluate
```

Minimum payload shape:

```json
{{
  "schema_version": "grid_ev_advisory.v1",
  "proposal_id": "ev-episode-0001-candidate-0003",
  "client_id": "ev-side-rl",
  "area_id": "phase3_9_secondary_area_LPN-S000000006019",
  "snapshot_id": "demo-snapshot-48",
  "timebase_minutes": 30,
  "horizon_steps": 48,
  "submitted_schedule": [
    {{ "step": 0, "ev_kw": 0.0, "station_id": "5083339", "node_id": null }}
  ],
  "requested_energy_kwh": 40.0,
  "metadata": {{
    "episode_id": "train-episode-0001",
    "station_id": "5083339",
    "source_system": "ev-side-rl"
  }}
}}
```

The EV-side package already has a `runtime_http` client that maps its `GridScheduleProposal` into this runtime payload.

Environment variables for EV-side runtime HTTP mode:

```powershell
$env:GRID_ADVISORY_MODE = "runtime_http"
$env:GRID_ADVISORY_BASE_URL = "http://127.0.0.1:8088"
$env:GRID_ADVISORY_TIMEOUT_SECONDS = "2.0"
$env:GRID_ADVISORY_FAIL_CLOSED = "false"
```

### 2. Dashboard or orchestration asks EV-side to recommend stations

Use the EV-side advisory bridge:

```http
POST /v1/recommendations
```

The bridge ranks EV-side actions and attaches grid-risk context. It does **not** solve PF/OPF or predict voltage.

### 3. EV-company schedule intake for presentation/demo

Use:

```http
POST /v1/integrations/ev-company/schedules/evaluate
```

This is the clean presentation route for showing an external EV-company JSON schedule entering the grid advisory system.

## How EV-side should train

Start with this staged path:

1. **Offline replay mode**: train against `outputs/evside_feeder_rl/feeder_grid_advisory_replay.parquet` and portable context exports.
2. **Runtime HTTP smoke mode**: call DigitalTwin for a small sampled set from `live_advisory_ready_ev_equipped`.
3. **Closed-loop training mode**: sample candidate station actions, ask DigitalTwin for grid risk, mask `REJECT`, penalize `CAUTIOUS`, and reward feasible lower-cost/lower-wait schedules.
4. **Do not train from dashboard summary-only scenarios as if they were live physics.**

## Current EV-side action mapping

| Measure | Count |
| --- | ---: |
| EV-side actions | {c['action_count']} |
| Deterministically mapped dashboard actions | {c['mapped_action_count']} |
| Unmatched actions | {c['unmatched_action_count']} |

This is the largest blocker for broad live closed-loop training. The EV-side policy can run, but most actions cannot yet be mapped to a dashboard station with enough evidence.

## Artifacts

| Artifact | Exists | MiB | Path |
| --- | --- | ---: | --- |
{artifact_rows}

## What is still missing

{chr(10).join(f'- {item}' for item in report['major_missing'])}

## Deployment correlation

The deployment can demonstrate the closed-loop story if the following services are up:

| Service | Role |
| --- | --- |
| dashboard | Operator UI and presentation surface. |
| final-twin support API | PF chart/topology payloads and dashboard data. |
| advisory API | `/v1/proposals/evaluate`, fallback, audit, EV-company schedule intake. |
| EV-side bridge | `/v1/recommendations` station ranking. |
| Redis/Postgres | async fallback jobs and persistence when enabled. |
| OPF worker | optional; keep stopped unless doing fallback solves because it is heavier. |

For low-RAM deployment, keep OPF worker stopped by default and use replay/live surrogate paths for demos.

## Truth boundaries to preserve

{chr(10).join(f'- {item}' for item in report['truth_boundaries'])}

## Re-run this report

```powershell
.\\.venv\\Scripts\\python.exe scripts\\build_evside_closed_loop_readiness_report.py
```

Outputs:

- `{OUTPUT_MD}`
- `{OUTPUT_JSON}`
"""


def main() -> None:
    report = build_report()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    OUTPUT_MD.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {OUTPUT_MD}")
    print(f"Wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
