"""Write the Phase 3.9 full-scope runtime and checkpoint plan."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


PRODUCTION_CANDIDATE_FAMILIES = [
    "average_brownfield",
    "efficient_short_route",
    "high_spare_capacity",
    "route_uncertainty_longer_paths",
    "weak_grid_conservative",
]

FALLBACK_CANDIDATE_FAMILIES = [
    "split_feeder_repair",
    "stronger_cable_repair",
    "split_secondary_area_repair",
    "dedicated_ev_transformer_repair",
    "central_dense_review_only",
    "reinforcement_stress_only",
]

DEFAULT_INVENTORY = Path("implementation_root") / "topology" / "phase3_9" / "full_scope_area_inventory.json"
DEFAULT_OUTPUT_ROOT = Path("implementation_root") / "topology" / "phase3_9"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scope", default="public_ev_boundary_plus_controls")
    parser.add_argument("--checkpoint-every-areas", type=int, default=25)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    plan = build_runtime_plan(inventory, args.scope, args.checkpoint_every_areas)
    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / "full_scope_runtime_plan.json"
    md_path = args.output_root / "full_scope_runtime_plan.md"
    json_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_plan_markdown(plan), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "written",
                "json_path": str(json_path),
                "md_path": str(md_path),
                "scope": plan["scope"],
                "area_count": plan["area_count"],
                "estimated_candidate_count": plan["candidate_count_estimate"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def build_runtime_plan(inventory: dict[str, Any], scope: str, checkpoint_every_areas: int) -> dict[str, Any]:
    selected = select_scope_areas(inventory["areas"], scope)
    area_count = len(selected)
    central_high_count = sum(
        1
        for area in selected
        if area["central_dense_flag"] or "high_ev_reinforcement_areas" in area["scope_buckets"]
    )
    normal_count = area_count - central_high_count
    production_count = area_count * len(PRODUCTION_CANDIDATE_FAMILIES)
    fallback_worst_case_count = area_count * len(FALLBACK_CANDIDATE_FAMILIES)
    weighted_seconds = normal_count * 25 + central_high_count * 90
    expected_runtime_hours_low = round(weighted_seconds / 3600, 2)
    expected_runtime_hours_high = round((weighted_seconds * 2.0 + fallback_worst_case_count * 12) / 3600, 2)
    expected_disk_gb_low = round(max(0.25, area_count * 0.008), 2)
    expected_disk_gb_high = round(max(0.5, area_count * 0.025), 2)
    return {
        "artifact": "phase39_full_scope_runtime_plan",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": scope,
        "truth_statement": (
            "Planned outputs are representative RNM-lite candidates with QA/caveat metadata, not exact hidden UKPN LV cable truth."
        ),
        "area_count": area_count,
        "candidate_families": {
            "production": PRODUCTION_CANDIDATE_FAMILIES,
            "fallback_repair": FALLBACK_CANDIDATE_FAMILIES,
        },
        "candidate_count_estimate": {
            "production_only": production_count,
            "worst_case_with_all_fallbacks": production_count + fallback_worst_case_count,
            "candidate_types_per_area_production": len(PRODUCTION_CANDIDATE_FAMILIES),
            "candidate_types_per_area_worst_case": len(PRODUCTION_CANDIDATE_FAMILIES)
            + len(FALLBACK_CANDIDATE_FAMILIES),
        },
        "expected_disk_size_gb": {
            "low": expected_disk_gb_low,
            "high": expected_disk_gb_high,
            "basis": "Area-partitioned topology, QA, electrical node/edge parquet plus pandapower net pickles.",
        },
        "expected_runtime_hours": {
            "low": expected_runtime_hours_low,
            "high": expected_runtime_hours_high,
            "basis": "25 s/normal area, 90 s/central-or-high-EV area, plus fallback overhead range.",
        },
        "checkpointing": {
            "checkpoint_every_areas": checkpoint_every_areas,
            "area_checkpoint": "Written after every area to area_status_parts and checkpoint_manifest.json.",
            "batch_checkpoint": f"Written every {checkpoint_every_areas} completed areas.",
            "resume_command": (
                "python phase3_9_build_full_scope_rnm_lite.py "
                "--scope public_ev_boundary_plus_controls "
                "--snapshot-id phase39_full_scope_topology_001 "
                f"--checkpoint-every-areas {checkpoint_every_areas} "
                "--resume --max-workers auto --production-candidates --fallback-candidates --write-partitions"
            ),
        },
        "maximum_memory_settings": {
            "max_workers_auto_policy": "min(4, max(1, cpu_count - 1)); area-level writes keep peak memory bounded.",
            "partitioned_outputs": True,
            "do_not_concat_until_report": True,
            "pandapower_json_export": "Use existing config; pickle remains canonical net artifact.",
        },
        "batching_strategy": [
            "Load full secondary-area containers and demand points once.",
            "Process one secondary area at a time inside a per-area work directory.",
            "Generate five production families first.",
            "Run base PF and topology QA.",
            "Generate fallback/repair families only when production QA-pass count is zero.",
            "Write partition files and status after every area.",
            "Write consolidated coverage report only from partition/status files.",
        ],
        "stop_conditions": [
            "Missing full_scope_area_inventory.json.",
            "Missing required Phase 3.9 input snapshot files.",
            "Preflight failure.",
            "No status artifact written for an attempted area.",
            "Snapshot directory mismatch when --resume is used.",
            "Uncaught schema drift in required QA/candidate identifier columns.",
        ],
        "selected_area_examples": [area["secondary_area_id"] for area in selected[:20]],
    }


def select_scope_areas(areas: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    if scope == "all_london_lpn_secondary_areas":
        return list(areas)
    if scope == "public_ev_boundary_plus_controls":
        wanted = {
            "public_ev_boundary_areas",
            "public_ev_plus_buffer_control_areas",
            "no_ev_control_sample",
            "high_ev_reinforcement_areas",
        }
        return [area for area in areas if wanted.intersection(set(area["scope_buckets"]))]
    if scope == "public_ev_boundary_areas":
        return [area for area in areas if "public_ev_boundary_areas" in area["scope_buckets"]]
    if scope == "central_dense_review_areas":
        return [area for area in areas if "central_dense_review_areas" in area["scope_buckets"]]
    raise ValueError(f"Unknown scope: {scope}")


def render_plan_markdown(plan: dict[str, Any]) -> str:
    estimate = plan["candidate_count_estimate"]
    lines = [
        "# Phase 3.9 Full-Scope Runtime Plan",
        "",
        f"Created: `{plan['created_at_utc']}`",
        "",
        plan["truth_statement"],
        "",
        "## Scope",
        "",
        f"- Scope: `{plan['scope']}`",
        f"- Area count: `{plan['area_count']}`",
        f"- Production candidates: `{estimate['production_only']}`",
        f"- Worst-case production + fallback candidates: `{estimate['worst_case_with_all_fallbacks']}`",
        "",
        "## Candidate Families",
        "",
        f"- Production: {', '.join(f'`{item}`' for item in plan['candidate_families']['production'])}",
        f"- Fallback/repair: {', '.join(f'`{item}`' for item in plan['candidate_families']['fallback_repair'])}",
        "",
        "## Runtime And Disk",
        "",
        f"- Expected runtime: `{plan['expected_runtime_hours']['low']}` to `{plan['expected_runtime_hours']['high']}` hours",
        f"- Expected disk: `{plan['expected_disk_size_gb']['low']}` to `{plan['expected_disk_size_gb']['high']}` GB",
        "",
        "## Checkpointing",
        "",
        f"- Checkpoint interval: `{plan['checkpointing']['checkpoint_every_areas']}` areas",
        f"- Resume command: `{plan['checkpointing']['resume_command']}`",
        "",
        "## Stop Conditions",
        "",
    ]
    lines.extend(f"- {item}" for item in plan["stop_conditions"])
    lines.extend(
        [
            "",
            "## Batching Strategy",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in plan["batching_strategy"])
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
