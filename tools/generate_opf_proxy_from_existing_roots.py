from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_TOPOLOGY_FILES = (
    "electrical_nodes.parquet",
    "electrical_edges.parquet",
    "topology_candidates.parquet",
)
REQUIRED_SCENARIO_FILES = (
    "scenario_manifest.parquet",
    "injection_timeseries.parquet",
)
REQUIRED_PF_FILES = (
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
)
EXPECTED_OPF_FILES = (
    "opf_proxy_labels.parquet",
    "opf_proxy_control_labels.parquet",
    "opf_proxy_post_pf_node_labels.parquet",
    "opf_proxy_post_pf_edge_labels.parquet",
    "opf_proxy_objective_labels.parquet",
    "opf_proxy_constraint_labels.parquet",
    "opf_proxy_solver_status.parquet",
)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate OPF proxy labels from existing PF solver roots without rerunning scenarios."
    )
    parser.add_argument(
        "--search-root",
        action="append",
        type=Path,
        default=None,
        help="Directory to scan for solver labels.parquet files. Repeatable.",
    )
    parser.add_argument(
        "--solver-root",
        action="append",
        type=Path,
        default=None,
        help="Explicit solver root to process. Repeatable.",
    )
    parser.add_argument("--name-contains", action="append", default=None, help="Require this text in solver root path.")
    parser.add_argument("--limit", type=int, default=3, help="Maximum candidate roots to process. Use a small value for canaries.")
    parser.add_argument(
        "--scenario-filter",
        choices=["stress_or_non_safe", "stress_only", "mixed_safe_near_violation", "all"],
        default="mixed_safe_near_violation",
    )
    parser.add_argument("--source-vm-pu", type=float, default=1.02)
    parser.add_argument("--opf-proxy-binary-iterations", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--report-root",
        type=Path,
        default=ROOT / "data" / "digital_twin_outputs" / "_manifests" / "opf_proxy",
    )
    return parser.parse_args()


def infer_companion_roots(solver_root: Path) -> tuple[Path | None, Path | None]:
    parts = list(solver_root.resolve().parts)
    try:
        solver_idx = len(parts) - 1 - parts[::-1].index("solver")
    except ValueError:
        return None, None
    prefix = Path(*parts[:solver_idx])
    suffix = Path(*parts[solver_idx + 1 :])
    topology_root = prefix / "topology" / "phase3_9" / suffix
    scenario_root = prefix / "scenario_factory" / suffix
    return topology_root, scenario_root


def missing_files(root: Path, filenames: tuple[str, ...]) -> list[str]:
    return [name for name in filenames if not (root / name).exists()]


def opf_complete(solver_root: Path) -> bool:
    opf_root = solver_root / "opf_proxy"
    return opf_root.exists() and not missing_files(opf_root, EXPECTED_OPF_FILES)


def discover_solver_roots(search_roots: list[Path], name_filters: list[str] | None) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    filters = [text.lower() for text in (name_filters or [])]
    for search_root in search_roots:
        if not search_root.exists():
            continue
        for labels_path in search_root.rglob("labels.parquet"):
            solver_root = labels_path.parent
            if "solver" not in [part.lower() for part in solver_root.parts]:
                continue
            text = str(solver_root).lower()
            if filters and not all(item in text for item in filters):
                continue
            key = str(solver_root.resolve())
            if key not in seen:
                seen.add(key)
                roots.append(solver_root)
    return sorted(roots, key=lambda item: str(item).lower())


def candidate_status(solver_root: Path, overwrite: bool) -> dict[str, Any]:
    topology_root, scenario_root = infer_companion_roots(solver_root)
    missing: list[str] = []
    missing.extend(f"solver/{name}" for name in missing_files(solver_root, REQUIRED_PF_FILES))
    if topology_root is None or scenario_root is None:
        missing.append("companion_roots")
    else:
        missing.extend(f"topology/{name}" for name in missing_files(topology_root, REQUIRED_TOPOLOGY_FILES))
        missing.extend(f"scenario/{name}" for name in missing_files(scenario_root, REQUIRED_SCENARIO_FILES))
    already_complete = opf_complete(solver_root)
    processable = not missing and (overwrite or not already_complete)
    return {
        "solver_root": str(solver_root),
        "topology_root": str(topology_root) if topology_root else "",
        "scenario_root": str(scenario_root) if scenario_root else "",
        "missing": missing,
        "opf_complete_before": already_complete,
        "processable": processable,
        "skip_reason": "" if processable else ("opf_already_complete" if already_complete and not overwrite else "missing_required_files"),
    }


def validate_opf_root(opf_root: Path) -> dict[str, Any]:
    missing = missing_files(opf_root, EXPECTED_OPF_FILES)
    labels = pd.read_parquet(opf_root / "opf_proxy_labels.parquet") if not missing else pd.DataFrame()
    constraints = pd.read_parquet(opf_root / "opf_proxy_constraint_labels.parquet") if not missing else pd.DataFrame()
    valid = labels.get("opf_proxy_valid_for_training", pd.Series(dtype=bool)).fillna(False).astype(bool)
    valid_ids = set(labels.loc[valid, "graph_id"].astype(str)) if "graph_id" in labels else set()
    constraint_valid = constraints[constraints.get("graph_id", pd.Series(dtype=str)).astype(str).isin(valid_ids)].copy()
    constraint_checks = {}
    for col in ["post_control_pf_converged", "voltage_constraints_satisfied", "thermal_constraints_satisfied"]:
        constraint_checks[col] = bool(not constraint_valid.empty and constraint_valid[col].fillna(False).astype(bool).all()) if col in constraint_valid else False
    accepted = bool(not missing and int(valid.sum()) > 0 and all(constraint_checks.values()))
    return {
        "opf_proxy_available": not missing,
        "missing_opf_files": missing,
        "label_count": int(len(labels)),
        "valid_for_training_count": int(valid.sum()) if not labels.empty else 0,
        "constraint_row_count_for_valid_labels": int(len(constraint_valid)),
        "constraint_checks": constraint_checks,
        "accepted_for_training": accepted,
    }


def main() -> int:
    args = parse_args()
    search_roots = args.search_root or [ROOT / "data" / "digital_twin_outputs"]
    if args.solver_root:
        roots = [path.resolve() for path in args.solver_root]
    else:
        roots = discover_solver_roots([path.resolve() for path in search_roots], args.name_contains)

    statuses = [candidate_status(root, args.overwrite) for root in roots]
    candidates = [row for row in statuses if row["processable"]]
    if args.limit is not None and args.limit >= 0:
        candidates = candidates[: int(args.limit)]

    rows: list[dict[str, Any]] = []
    if args.dry_run:
        rows = [{**row, "status": "dry_run"} for row in candidates]
    else:
        from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_proxy_labels import run_opf_proxy_labels

        for row in candidates:
            solver_root = Path(row["solver_root"])
            topology_root = Path(row["topology_root"])
            scenario_root = Path(row["scenario_root"])
            opf_root = solver_root / "opf_proxy"
            try:
                result = run_opf_proxy_labels(
                    topology_root=topology_root,
                    scenario_root=scenario_root,
                    pf_label_root=solver_root,
                    output_root=opf_root,
                    source_vm_pu=float(args.source_vm_pu),
                    max_binary_iterations=int(args.opf_proxy_binary_iterations),
                    scenario_filter=args.scenario_filter,
                )
                rows.append(
                    {
                        **row,
                        "status": "generated",
                        "generator_report": result.get("report", {}),
                        **validate_opf_root(opf_root),
                    }
                )
            except Exception as exc:
                rows.append({**row, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
                if not args.continue_on_error:
                    break

    skipped_rows = [
        {**row, "status": "skipped"}
        for row in statuses
        if row["solver_root"] not in {candidate["solver_root"] for candidate in candidates}
    ]
    report = {
        "artifact": "opf_proxy_existing_root_generation",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "search_roots": [str(path.resolve()) for path in search_roots],
        "solver_roots_discovered": int(len(roots)),
        "candidate_roots_selected": int(len(candidates)),
        "scenario_filter": args.scenario_filter,
        "source_vm_pu": float(args.source_vm_pu),
        "opf_proxy_binary_iterations": int(args.opf_proxy_binary_iterations),
        "dry_run": bool(args.dry_run),
        "rows": rows,
        "skipped_rows": skipped_rows,
    }

    args.report_root.mkdir(parents=True, exist_ok=True)
    stamp = utc_stamp()
    json_path = args.report_root / f"opf_proxy_existing_root_generation_{stamp}.json"
    csv_path = args.report_root / f"opf_proxy_existing_root_generation_{stamp}.csv"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(rows + skipped_rows).to_csv(csv_path, index=False)
    print(
        json.dumps(
            {
                "report_json": str(json_path),
                "report_csv": str(csv_path),
                "solver_roots_discovered": report["solver_roots_discovered"],
                "candidate_roots_selected": report["candidate_roots_selected"],
                "dry_run": report["dry_run"],
                "generated_count": sum(1 for row in rows if row.get("status") == "generated"),
                "accepted_for_training_count": sum(1 for row in rows if row.get("accepted_for_training")),
                "error_count": sum(1 for row in rows if row.get("status") == "error"),
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
