"""Select a deterministic 1,000-area Phase 3.9 adaptive rehearsal batch."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


INVENTORY_PATH = Path("implementation_root") / "topology" / "phase3_9" / "full_scope_area_inventory.json"
OUTPUT_JSON = Path("implementation_root") / "topology" / "phase3_9" / "rehearsal_1000_area_selection.json"
OUTPUT_MD = Path("implementation_root") / "topology" / "phase3_9" / "rehearsal_1000_area_selection.md"

TARGET_BUCKET_COUNTS = {
    "normal_public_ev": 650,
    "control_no_or_low_ev": 150,
    "moderate_public_ev": 100,
    "constrained_probe": 50,
    "central_dense_caveat": 30,
    "high_ev_reinforcement_risk": 20,
}


def main() -> None:
    inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    areas = inventory["areas"]
    selected = select_areas(areas)
    payload = {
        "artifact": "phase39_rehearsal_1000_area_selection",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_inventory": str(INVENTORY_PATH),
        "target_bucket_counts": TARGET_BUCKET_COUNTS,
        "selected_area_count": len(selected),
        "bucket_counts": dict(Counter(item["bucket"] for item in selected)),
        "selection_policy": [
            "Prefer non-central, non-high-EV public-EV areas for the main rehearsal body.",
            "Include no-EV/low-EV controls from buffer/control inventory buckets.",
            "Include constrained probes from previous QA failure/loading evidence.",
            "Include limited central/high-EV areas only to test caveat and non-production handling.",
        ],
        "selected_secondary_area_ids": [item["secondary_area_id"] for item in selected],
        "selected_areas": selected,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    OUTPUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"status": "written", "selected_area_count": len(selected), "bucket_counts": payload["bucket_counts"]}, indent=2))


def select_areas(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    bucket_sources = {
        "normal_public_ev": normal_public_ev_candidates(areas),
        "control_no_or_low_ev": control_candidates(areas),
        "moderate_public_ev": moderate_public_ev_candidates(areas),
        "constrained_probe": constrained_probe_candidates(areas),
        "central_dense_caveat": central_dense_candidates(areas),
        "high_ev_reinforcement_risk": high_ev_candidates(areas),
    }
    for bucket, target in TARGET_BUCKET_COUNTS.items():
        add_from_bucket(selected, selected_ids, bucket_sources[bucket], bucket, target)

    if len(selected) < sum(TARGET_BUCKET_COUNTS.values()):
        fallback = sorted(areas, key=general_sort_key)
        add_from_bucket(selected, selected_ids, fallback, "normal_public_ev_fill", sum(TARGET_BUCKET_COUNTS.values()) - len(selected))
    return selected[: sum(TARGET_BUCKET_COUNTS.values())]


def add_from_bucket(
    selected: list[dict[str, Any]],
    selected_ids: set[str],
    candidates: list[dict[str, Any]],
    bucket: str,
    target_count: int,
) -> None:
    added = 0
    for area in candidates:
        area_id = str(area["secondary_area_id"])
        if area_id in selected_ids:
            continue
        selected.append(selection_record(area, bucket))
        selected_ids.add(area_id)
        added += 1
        if added >= target_count:
            return


def selection_record(area: dict[str, Any], bucket: str) -> dict[str, Any]:
    rating_source = str(area.get("transformer_rating_source") or "unknown")
    return {
        "secondary_area_id": str(area["secondary_area_id"]),
        "public_ev_count": int(area.get("public_ev_count", 0) or 0),
        "depot_count": int(area.get("depot_count", 0) or 0),
        "customer_count": area.get("customer_count"),
        "transformer_rating": area.get("transformer_rating"),
        "transformer_rating_source": rating_source,
        "central_dense_flag": bool(area.get("central_dense_flag", False)),
        "high_ev_reinforcement_risk": "high_ev_reinforcement_areas" in set(area.get("scope_buckets", [])),
        "bucket": bucket,
        "scope_buckets": area.get("scope_buckets", []),
        "status_policy": "stress_or_review_only"
        if bucket in {"central_dense_caveat", "high_ev_reinforcement_risk"}
        else "production_or_fallback_representative_allowed",
        "previous_qa_pass_count": int((area.get("previous_qa_history") or {}).get("qa_pass_count", 0) or 0),
        "previous_failure_reasons": (area.get("previous_qa_history") or {}).get("failure_reasons", []),
    }


def normal_public_ev_candidates(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            area
            for area in areas
            if int(area.get("public_ev_count", 0) or 0) > 0
            and not bool(area.get("central_dense_flag", False))
            and "high_ev_reinforcement_areas" not in set(area.get("scope_buckets", []))
        ],
        key=normal_sort_key,
    )


def control_candidates(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            area
            for area in areas
            if int(area.get("public_ev_count", 0) or 0) <= 1
            and not bool(area.get("central_dense_flag", False))
            and (
                "public_ev_plus_buffer_control_areas" in area.get("scope_buckets", [])
                or "no_ev_control_sample" in area.get("scope_buckets", [])
            )
        ],
        key=general_sort_key,
    )


def moderate_public_ev_candidates(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            area
            for area in areas
            if 2 <= int(area.get("public_ev_count", 0) or 0) <= 5
            and not bool(area.get("central_dense_flag", False))
            and "high_ev_reinforcement_areas" not in set(area.get("scope_buckets", []))
        ],
        key=normal_sort_key,
    )


def constrained_probe_candidates(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    probes = []
    for area in areas:
        previous = area.get("previous_qa_history") or {}
        reasons = " ".join(str(value).lower() for value in previous.get("failure_reasons", []) or [])
        rating = area.get("transformer_rating")
        rating_source = str(area.get("transformer_rating_source") or "").lower()
        constrained = any(token in reasons for token in ["loading", "overload", "v_min", "voltage", "trafo"])
        constrained = constrained or rating is None or rating_source in {"", "unknown", "missing", "redacted"}
        if (
            constrained
            and not bool(area.get("central_dense_flag", False))
            and "high_ev_reinforcement_areas" not in set(area.get("scope_buckets", []))
        ):
            probes.append(area)
    return sorted(probes, key=general_sort_key)


def central_dense_candidates(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [area for area in areas if bool(area.get("central_dense_flag", False))],
        key=lambda area: (int(area.get("public_ev_count", 0) or 0), general_sort_key(area)),
    )


def high_ev_candidates(areas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [area for area in areas if "high_ev_reinforcement_areas" in set(area.get("scope_buckets", []))],
        key=lambda area: (-int(area.get("public_ev_count", 0) or 0), general_sort_key(area)),
    )


def normal_sort_key(area: dict[str, Any]) -> tuple[Any, ...]:
    previous = area.get("previous_qa_history") or {}
    rating_source = str(area.get("transformer_rating_source") or "")
    return (
        -int(previous.get("qa_pass_count", 0) or 0),
        rating_source in {"", "unknown", "missing", "redacted"},
        int(area.get("public_ev_count", 0) or 0),
        float(area.get("customer_count") or 0),
        str(area.get("secondary_area_id", "")),
    )


def general_sort_key(area: dict[str, Any]) -> tuple[Any, ...]:
    previous = area.get("previous_qa_history") or {}
    return (
        -int(previous.get("qa_pass_count", 0) or 0),
        bool(area.get("review_required", False)),
        int(area.get("public_ev_count", 0) or 0),
        float(area.get("customer_count") or 0),
        str(area.get("secondary_area_id", "")),
    )


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Rehearsal 1000 Area Selection",
        "",
        f"Created: `{payload['created_at_utc']}`",
        "",
        "## Bucket Counts",
        "",
        "| Bucket | Count |",
        "|---|---:|",
    ]
    for bucket, count in payload["bucket_counts"].items():
        lines.append(f"| `{bucket}` | {count} |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Central-dense and high-EV/reinforcement-risk areas are included only as caveat/stress probes.",
            "- The batch file is consumable directly by `--area-batch-file`.",
            "- Every selected record includes `secondary_area_id`, `public_ev_count`, `transformer_rating_source`, and `bucket`.",
            "",
            "## First 20 Areas",
            "",
            "| Secondary area | Bucket | Public EV | Transformer source |",
            "|---|---|---:|---|",
        ]
    )
    for item in payload["selected_areas"][:20]:
        lines.append(
            f"| `{item['secondary_area_id']}` | `{item['bucket']}` | {item['public_ev_count']} | `{item['transformer_rating_source']}` |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
