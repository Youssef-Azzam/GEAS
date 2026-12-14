"""Build a compact, Linux-portable Final Twin deployment bundle.

The research dashboard bundle contains thousands of zero-EV areas and tens of
thousands of scenarios that are useful offline but unnecessary for the public
presentation. This builder keeps only proven EV areas and selected clean
scenario-policy records, copies immutable topology chunks, and enriches the
scenario rows with deployment filter metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "dashboard/public/data/final-twin-v3"
DEFAULT_POLICY = ROOT / "data/project_intelligence/final_twin_clean_scenario_policy.json"
DEFAULT_OUTPUT = ROOT / "deploy/runtime/final-twin-v3"
DEFAULT_REPORT = ROOT / "data/project_intelligence/final_twin_deployment_view_report.json"

STATIC_REGION_FILES = (
    "area-detail.json.gz",
    "assets.json",
    "cables.json",
    "edges.json",
    "gnn.json",
    "loads.json",
    "nodes.json",
    "transformers.json",
    "validation.json",
)


def _safe_scenario_id(value: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("_")[:160] or "unknown"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")


def _within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _mode_selector(mode: str) -> Callable[[dict[str, Any]], bool]:
    if mode == "ev-only":
        return lambda row: True
    if mode == "dashboard-primary":
        return lambda row: bool(row.get("dashboard_primary"))
    if mode == "live-advisory-ready":
        return lambda row: bool(row.get("live_advisory_ready")) and row.get("coverage_status") == "support_backed"
    if mode in {"presentation", "class-balanced-presentation"}:
        return lambda row: (
            (bool(row.get("live_advisory_ready")) and row.get("coverage_status") == "support_backed")
            or bool(row.get("opf_bridge_candidate"))
        )
    raise ValueError(f"Unsupported mode: {mode}")


def _select_policy_rows(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    ev_rows = [row for row in rows if int(row.get("ev_station_count") or 0) > 0]
    selector = _mode_selector(mode)
    selected = {row["scenario_id"]: row for row in ev_rows if selector(row)}

    if mode == "class-balanced-presentation":
        # Preserve an honest class story without retaining every research
        # scenario: add one highest-stress support-backed representative for
        # each available class in every retained EV-capable support area.
        by_region_class: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in ev_rows:
            if row.get("coverage_status") == "support_backed":
                by_region_class[(str(row.get("region_key")), str(row.get("primary_class")))].append(row)
        for candidates in by_region_class.values():
            candidates.sort(
                key=lambda row: (float(row.get("stress_max") or 0), str(row.get("scenario_id") or "")),
                reverse=True,
            )
            selected[candidates[0]["scenario_id"]] = candidates[0]

    return sorted(selected.values(), key=lambda row: (str(row.get("region_key")), str(row.get("scenario_id"))))


def _copy_scenario_payloads(source_region: Path, output_region: Path, selected_rows: list[dict[str, Any]]) -> int:
    source_loads = source_region / "scenario-loads"
    if not source_loads.is_dir():
        return 0
    output_loads = output_region / "scenario-loads"
    copied = 0
    readme = source_loads / "README.json"
    if readme.is_file():
        output_loads.mkdir(parents=True, exist_ok=True)
        shutil.copy2(readme, output_loads / readme.name)
        copied += 1
    for row in selected_rows:
        safe_id = str(row.get("safe_scenario_id") or _safe_scenario_id(row.get("scenario_id")))
        for suffix in (".json", ".json.gz"):
            source_file = source_loads / f"{safe_id}{suffix}"
            if source_file.is_file():
                output_loads.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, output_loads / source_file.name)
                copied += 1
        source_parts = source_loads / safe_id
        if source_parts.is_dir():
            shutil.copytree(source_parts, output_loads / safe_id, dirs_exist_ok=True)
            copied += sum(1 for path in source_parts.rglob("*") if path.is_file())
    return copied


def _tree_size(path: Path) -> tuple[int, int]:
    files = [item for item in path.rglob("*") if item.is_file()]
    return len(files), sum(item.stat().st_size for item in files)


def build_deployment_view(
    *,
    source_root: Path = DEFAULT_SOURCE,
    policy_path: Path = DEFAULT_POLICY,
    output_root: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    mode: str = "presentation",
) -> dict[str, Any]:
    source_root = source_root.resolve()
    output_root = output_root.absolute()
    allowed_parent = (ROOT / "deploy/runtime").resolve()
    if not _within(output_root, allowed_parent) or output_root.resolve() == allowed_parent:
        raise ValueError(f"Refusing unsafe output path: {output_root}")

    source_regions = source_root / "regions"
    region_index = _read_json(source_root / "region_index.json")
    source_summary = _read_json(source_root / "summary.json")
    source_manifest = _read_json(source_root / "manifest.json")
    policy_payload = _read_json(policy_path)
    selected_policy = _select_policy_rows(policy_payload.get("records", []), mode)
    policy_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected_policy:
        policy_by_region[str(row.get("region_key"))].append(row)

    temp_root = output_root.with_name(f"{output_root.name}.building")
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True)

    selected_regions: list[dict[str, Any]] = []
    selected_scenarios: list[dict[str, Any]] = []
    missing_regions: list[str] = []
    missing_scenarios: list[str] = []
    copied_scenario_payload_files = 0

    source_region_by_key = {str(row.get("region_key")): row for row in region_index}
    for region_key, policy_rows in sorted(policy_by_region.items()):
        source_region = source_regions / region_key
        source_region_row = source_region_by_key.get(region_key)
        if source_region_row is None or not source_region.is_dir():
            missing_regions.append(region_key)
            continue

        local_scenarios = _read_json(source_region / "scenarios.json")
        local_by_id = {str(row.get("scenario_id")): row for row in local_scenarios}
        kept: list[dict[str, Any]] = []
        for policy_row in policy_rows:
            scenario_id = str(policy_row.get("scenario_id"))
            local = local_by_id.get(scenario_id)
            if local is None:
                missing_scenarios.append(scenario_id)
                continue
            merged = {**local, **policy_row}
            kept.append(merged)
            selected_scenarios.append(merged)
        if not kept:
            continue

        output_region = temp_root / "regions" / region_key
        output_region.mkdir(parents=True)
        for filename in STATIC_REGION_FILES:
            source_file = source_region / filename
            if source_file.is_file():
                shutil.copy2(source_file, output_region / filename)
        _write_json(output_region / "scenarios.json", kept)
        copied_scenario_payload_files += _copy_scenario_payloads(source_region, output_region, kept)

        class_counts = Counter(str(row.get("primary_class") or "UNKNOWN") for row in kept)
        selected_region = {
            **source_region_row,
            "scenario_count": len(kept),
            "valid_scenario_count": sum(bool(row.get("label_valid", True)) for row in kept),
            "safe_count": class_counts.get("SAFE", 0),
            "near_count": class_counts.get("NEAR", 0),
            "violation_count": class_counts.get("VIOLATION", 0),
            "infeasible_count": class_counts.get("INFEASIBLE", 0),
            "class_counts": dict(class_counts),
            "deployment_profile": mode,
        }
        selected_regions.append(selected_region)

    selected_regions.sort(key=lambda row: int(row.get("area_numeric_id") or 0))
    selected_scenarios.sort(key=lambda row: (str(row.get("region_key")), str(row.get("scenario_id"))))
    class_distribution = Counter(str(row.get("primary_class") or "UNKNOWN") for row in selected_scenarios)
    family_distribution = Counter(str(row.get("family_type") or row.get("scenario_family") or "other") for row in selected_scenarios)

    summary = {
        **source_summary,
        "region_count": len(selected_regions),
        "area_count": len(selected_regions),
        "scenario_count": len(selected_scenarios),
        "priority_scenario_count": len(selected_scenarios),
        "node_count": sum(int(row.get("node_count") or 0) for row in selected_regions),
        "cable_count": sum(int(row.get("cable_count") or 0) for row in selected_regions),
        "engineering_edge_count": sum(int(row.get("engineering_edge_count") or 0) for row in selected_regions),
        "asset_count": sum(int(row.get("asset_count") or 0) for row in selected_regions),
        "public_station_count": sum(int(row.get("public_station_count") or 0) for row in selected_regions),
        "class_distribution": dict(class_distribution),
        "scenario_family_counts": dict(family_distribution),
        "deployment_profile": mode,
        "deployment_truth_boundary": (
            "EV-positive curated deployment view. Research-only zero-EV areas and nonselected scenarios "
            "remain in the offline source bundle and are not served publicly."
        ),
    }
    manifest = {
        **source_manifest,
        "schema_version": "final_twin.deployment_bundle.v1",
        "deployment_profile": mode,
        "source_bundle": str(source_root),
        "region_count": len(selected_regions),
        "scenario_count": len(selected_scenarios),
        "startup_files": ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"],
        "zero_ev_areas_removed": True,
        "filter_metadata_embedded": True,
    }
    _write_json(temp_root / "manifest.json", manifest)
    _write_json(temp_root / "summary.json", summary)
    _write_json(temp_root / "region_index.json", selected_regions)
    _write_json(temp_root / "scenario_index.json", selected_scenarios)

    if output_root.exists():
        shutil.rmtree(output_root)
    try:
        temp_root.replace(output_root)
    except PermissionError:
        # Windows indexing/antivirus can briefly deny os.replace for a freshly
        # populated directory even though a normal directory move succeeds.
        try:
            shutil.move(str(temp_root), str(output_root))
        except PermissionError:
            # shutil.move falls back to copy+delete across some Windows
            # filesystem configurations. If the copy completed and only the
            # cleanup was blocked by an indexer, keep the verified destination.
            if not (output_root / "manifest.json").is_file():
                raise
    file_count, byte_count = _tree_size(output_root)
    manifest_hash = hashlib.sha256((output_root / "manifest.json").read_bytes()).hexdigest()
    report = {
        "schema_version": "final_twin.deployment_view_report.v1",
        "mode": mode,
        "source_region_count": len(region_index),
        "source_policy_scenario_count": len(policy_payload.get("records", [])),
        "deployment_region_count": len(selected_regions),
        "deployment_scenario_count": len(selected_scenarios),
        "zero_ev_regions_removed": len(region_index) - len(selected_regions),
        "deployment_file_count": file_count,
        "deployment_bytes": byte_count,
        "deployment_mib": round(byte_count / 1024**2, 3),
        "deployment_gib": round(byte_count / 1024**3, 3),
        "copied_scenario_payload_files": copied_scenario_payload_files,
        "missing_region_count": len(missing_regions),
        "missing_scenario_count": len(missing_scenarios),
        "missing_regions": missing_regions,
        "missing_scenarios": missing_scenarios[:100],
        "class_distribution": dict(class_distribution),
        "family_distribution": dict(family_distribution),
        "manifest_sha256": manifest_hash,
        "output_root": str(output_root),
    }
    _write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--mode",
        choices=["presentation", "class-balanced-presentation", "live-advisory-ready", "dashboard-primary", "ev-only"],
        default="presentation",
    )
    args = parser.parse_args()
    report = build_deployment_view(
        source_root=args.source,
        policy_path=args.policy,
        output_root=args.output,
        report_path=args.report,
        mode=args.mode,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
