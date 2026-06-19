"""Build a compact scenario truth index for the Final Twin dashboard.

The index classifies scenario rows from the static dashboard bundles. It does
not claim support-backed replay unless a later support-coverage pass adds that
evidence. This keeps static topology, solved summary labels, OPF proxy cases,
and invalid rows visibly separate.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLES = {
    "v3": PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-v3",
    "empirical-balanced": PROJECT_ROOT
    / "dashboard"
    / "public"
    / "data"
    / "final-twin-v3-empirical-balanced",
}
OUT_DIR = PROJECT_ROOT / "data" / "project_intelligence"
OUT_JSON = OUT_DIR / "final_twin_scenario_truth_index.json"
OUT_CSV = OUT_DIR / "final_twin_scenario_truth_index.csv"


def _flag_false(value: Any) -> bool:
    if value is False:
        return True
    text = str(value).strip().lower()
    return text in {"false", "0", "no", "failed", "fail", "invalid"}


def _flag_true(value: Any) -> bool:
    if value is True:
        return True
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "passed", "pass", "valid"}


def _finite(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def classify(row: dict[str, Any], bundle_key: str) -> str:
    family = str(row.get("scenario_family") or row.get("scenario_name") or row.get("scenario_id") or "").lower()
    invalid_reason = str(row.get("invalid_reason") or "").strip()
    invalid = (
        _flag_false(row.get("pf_converged"))
        or _flag_false(row.get("label_valid_for_gnn"))
        or _flag_false(row.get("label_valid"))
        or _flag_false(row.get("qa_pass"))
        or bool(invalid_reason)
    )
    if invalid:
        return "unsolved_or_invalid_pf"
    if "opf" in family or "control" in family or "repair" in family:
        return "opf_proxy_control"
    has_summary = any(
        _finite(row.get(key))
        for key in (
            "v_min_pu",
            "max_loading_percent",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "stress_max",
            "stress_score",
        )
    )
    if (
        bundle_key == "v3"
        and _flag_true(row.get("pf_converged"))
        and (_flag_true(row.get("label_valid_for_gnn")) or _flag_true(row.get("label_valid")))
        and has_summary
    ):
        return "solved_pf_summary_only"
    if "proxy" in family or "soft" in family or bundle_key == "empirical-balanced":
        return "soft_or_proxy_pf"
    return "static_topology_only"


def load_rows(bundle_key: str, bundle_root: Path) -> list[dict[str, Any]]:
    path = bundle_root / "scenario_index.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        return []
    records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        truth_status = classify(row, bundle_key)
        records.append(
            {
                "bundle_key": bundle_key,
                "region_key": row.get("region_key") or "",
                "secondary_area_id": row.get("secondary_area_id") or row.get("ukpn_region_id") or "",
                "scenario_id": row.get("scenario_id") or "",
                "scenario_family": row.get("scenario_family") or "",
                "primary_class": row.get("primary_class") or "",
                "overall_tier": row.get("overall_tier") or "",
                "pf_converged": row.get("pf_converged"),
                "label_valid": row.get("label_valid"),
                "label_valid_for_gnn": row.get("label_valid_for_gnn"),
                "qa_pass": row.get("qa_pass"),
                "invalid_reason": row.get("invalid_reason") or "",
                "max_loading_percent": row.get("max_loading_percent"),
                "v_min_pu": row.get("v_min_pu"),
                "stress_max": row.get("stress_max"),
                "scenario_truth_status": truth_status,
                "support_payload_available": None,
                "advisory_context_available": None,
                "opf_overlay_available": None,
            }
        )
    return records


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for bundle_key, bundle_root in BUNDLES.items():
        rows = load_rows(bundle_key, bundle_root)
        if not rows:
            missing.append(str(bundle_root / "scenario_index.json"))
        records.extend(rows)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "missing_inputs": missing,
        "by_bundle": {},
        "by_truth_status": dict(Counter(row["scenario_truth_status"] for row in records)),
    }
    for bundle_key in BUNDLES:
        bundle_rows = [row for row in records if row["bundle_key"] == bundle_key]
        summary["by_bundle"][bundle_key] = {
            "record_count": len(bundle_rows),
            "by_truth_status": dict(Counter(row["scenario_truth_status"] for row in bundle_rows)),
        }

    payload = {
        "index_version": "final_twin_scenario_truth_index_v1",
        "summary": summary,
        "records": records,
    }
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    fieldnames = list(records[0].keys()) if records else [
        "bundle_key",
        "region_key",
        "scenario_id",
        "scenario_truth_status",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
