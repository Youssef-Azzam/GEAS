"""Generate OPF-proxy labels from existing PF-ready roots.

This worker is intentionally OPF-only. It does not build scenarios and it does
not rerun the original PF label campaign. It consumes roots that already have:

- topology/phase3_9/snapshot=<id>/electrical_nodes.parquet
- topology/phase3_9/snapshot=<id>/electrical_edges.parquet
- topology/phase3_9/snapshot=<id>/topology_candidates.parquet
- scenario_factory/snapshot=<id>/scenario_manifest.parquet
- scenario_factory/snapshot=<id>/injection_timeseries.parquet
- solver/snapshot=<id>/labels.parquet
- solver/snapshot=<id>/pf_node_labels.parquet
- solver/snapshot=<id>/pf_edge_labels.parquet

It writes the nested OPF-proxy contract under an overlay path:

implementation_root/solver/snapshot=<id>/opf_proxy/*.parquet

The output zip can then be extracted into the data lake to register OPF labels
without copying the full PF/source data again.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGE_DIRS = [ROOT / "python_packages", ROOT / "site_packages"]
REQUIRED_SCENARIO_FILES = ("scenario_manifest.parquet", "injection_timeseries.parquet")
REQUIRED_TOPOLOGY_FILES = ("electrical_nodes.parquet", "electrical_edges.parquet", "topology_candidates.parquet")
REQUIRED_PF_FILES = ("labels.parquet", "pf_node_labels.parquet", "pf_edge_labels.parquet")
EXPECTED_OPF_FILES = (
    "opf_proxy_labels.parquet",
    "opf_proxy_control_labels.parquet",
    "opf_proxy_post_pf_node_labels.parquet",
    "opf_proxy_post_pf_edge_labels.parquet",
    "opf_proxy_objective_labels.parquet",
    "opf_proxy_constraint_labels.parquet",
    "opf_proxy_solver_status.parquet",
)


@dataclass(frozen=True)
class PFReadyRoot:
    snapshot_id: str
    solver_root: Path
    scenario_root: Path
    topology_root: Path
    source_root: Path


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message: str) -> None:
    print(f"[opf_proxy_worker][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def bootstrap_local_package_dirs() -> list[str]:
    paths: list[str] = []
    for package_dir in LOCAL_PACKAGE_DIRS:
        if not package_dir.exists():
            continue
        text = str(package_dir)
        if text not in sys.path:
            sys.path.insert(0, text)
        paths.append(text)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if paths:
        existing = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
        merged = paths + [item for item in existing if item not in paths]
        os.environ["PYTHONPATH"] = os.pathsep.join(merged)
    return paths


def _has_files(root: Path, names: tuple[str, ...]) -> bool:
    return all((root / name).exists() and (root / name).stat().st_size > 0 for name in names)


def _snapshot_from_solver_root(solver_root: Path) -> str | None:
    name = solver_root.name
    if not name.startswith("snapshot="):
        return None
    return name.split("snapshot=", 1)[1]


def _candidate_base_roots(solver_root: Path) -> list[Path]:
    candidates: list[Path] = []
    parents = list(solver_root.parents)
    for parent in parents[:8]:
        candidates.append(parent)
        if parent.name == "solver":
            candidates.append(parent.parent)
        if parent.name == "implementation_root":
            candidates.append(parent)
            candidates.append(parent.parent / "implementation_root")
    out: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        text = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if text not in seen:
            seen.add(text)
            out.append(candidate)
    return out


def _find_sibling_roots(solver_root: Path, snapshot_id: str) -> tuple[Path | None, Path | None, Path | None]:
    for base in _candidate_base_roots(solver_root):
        checks = [
            base,
            base / "implementation_root",
            base.parent / "implementation_root" if base.name != "implementation_root" else base,
        ]
        for root in checks:
            scenario = root / "scenario_factory" / f"snapshot={snapshot_id}"
            topology = root / "topology" / "phase3_9" / f"snapshot={snapshot_id}"
            if scenario.exists() and topology.exists():
                return scenario, topology, root
    return None, None, None


def discover_pf_ready_roots(search_roots: list[Path], include_regex: str = "", exclude_regex: str = "") -> pd.DataFrame:
    include = re.compile(include_regex, flags=re.IGNORECASE) if include_regex else None
    exclude = re.compile(exclude_regex, flags=re.IGNORECASE) if exclude_regex else None
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for search_root in search_roots:
        if not search_root.exists():
            continue
        for labels_path in search_root.rglob("labels.parquet"):
            solver_root = labels_path.parent
            snapshot_id = _snapshot_from_solver_root(solver_root)
            if not snapshot_id:
                continue
            key = str(solver_root.resolve())
            if key in seen:
                continue
            seen.add(key)
            text = f"{snapshot_id} {solver_root}"
            if include and not include.search(text):
                continue
            if exclude and exclude.search(text):
                continue
            if not _has_files(solver_root, REQUIRED_PF_FILES):
                continue
            scenario_root, topology_root, source_root = _find_sibling_roots(solver_root, snapshot_id)
            if scenario_root is None or topology_root is None or source_root is None:
                continue
            if not _has_files(scenario_root, REQUIRED_SCENARIO_FILES):
                continue
            if not _has_files(topology_root, REQUIRED_TOPOLOGY_FILES):
                continue
            existing_opf = solver_root / "opf_proxy"
            opf_complete = all((existing_opf / name).exists() and (existing_opf / name).stat().st_size > 0 for name in EXPECTED_OPF_FILES)
            scenario_count = -1
            label_count = -1
            try:
                scenario_count = int(len(pd.read_parquet(scenario_root / "scenario_manifest.parquet", columns=["scenario_id"])))
            except Exception:
                pass
            try:
                label_count = int(len(pd.read_parquet(solver_root / "labels.parquet", columns=["scenario_id"])))
            except Exception:
                pass
            rows.append(
                {
                    "snapshot_id": snapshot_id,
                    "solver_root": str(solver_root),
                    "scenario_root": str(scenario_root),
                    "topology_root": str(topology_root),
                    "source_root": str(source_root),
                    "scenario_count": scenario_count,
                    "pf_label_count": label_count,
                    "opf_proxy_complete": bool(opf_complete),
                }
            )
    return pd.DataFrame(rows).sort_values(["opf_proxy_complete", "snapshot_id"]).reset_index(drop=True) if rows else pd.DataFrame()


def _load_plan(plan_path: Path | None, worker_id: str) -> dict[str, Any]:
    if plan_path is None or not plan_path.exists():
        return {"worker_id": worker_id}
    plan = pd.read_csv(plan_path)
    match = plan[plan["worker_id"].astype(str).str.strip().eq(worker_id)]
    if match.empty:
        raise ValueError(f"WORKER_ID={worker_id!r} not found in {plan_path}")
    return match.iloc[0].to_dict()


def _select_roots(inventory: pd.DataFrame, row: dict[str, Any], max_roots: int | None, overwrite: bool) -> pd.DataFrame:
    selected = inventory.copy()
    snapshot_ids = str(row.get("snapshot_ids", "") or "").strip()
    if snapshot_ids:
        allowed = {item.strip() for item in snapshot_ids.split("|") if item.strip()}
        selected = selected[selected["snapshot_id"].astype(str).isin(allowed)].copy()
    if not overwrite and "opf_proxy_complete" in selected:
        selected = selected[~selected["opf_proxy_complete"].fillna(False).astype(bool)].copy()
    if max_roots is not None:
        selected = selected.head(int(max_roots)).copy()
    return selected.reset_index(drop=True)


def _scenario_limit_from_row(row: dict[str, Any], cli_value: int | None) -> int | None:
    if cli_value is not None:
        return int(cli_value)
    value = row.get("max_scenarios")
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if value in (None, ""):
        return None
    return int(value)


def _write_limited_manifest(source: Path, target: Path, max_scenarios: int | None) -> tuple[Path, list[str]]:
    if max_scenarios is None or max_scenarios <= 0:
        return source, []
    scenario_path = source / "scenario_manifest.parquet"
    manifest = pd.read_parquet(scenario_path)
    if len(manifest) <= max_scenarios:
        return source, manifest.get("scenario_id", pd.Series(dtype=str)).astype(str).tolist()
    limited = manifest.head(int(max_scenarios)).copy()
    target.mkdir(parents=True, exist_ok=True)
    limited.to_parquet(target / "scenario_manifest.parquet", index=False)
    scenario_ids = set(limited["scenario_id"].astype(str))
    injections = pd.read_parquet(source / "injection_timeseries.parquet")
    injections[injections["scenario_id"].astype(str).isin(scenario_ids)].to_parquet(target / "injection_timeseries.parquet", index=False)
    return target, sorted(scenario_ids)


def _write_limited_labels(source: Path, target: Path, scenario_ids: list[str]) -> Path:
    if not scenario_ids:
        return source
    allowed = set(map(str, scenario_ids))
    target.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_PF_FILES:
        frame = pd.read_parquet(source / name)
        if "scenario_id" in frame:
            frame = frame[frame["scenario_id"].astype(str).isin(allowed)].copy()
        frame.to_parquet(target / name, index=False)
    return target


def add_tree_to_zip(zip_path: Path, source: Path, arc_prefix: str) -> None:
    if not source.exists():
        return
    mode = "a" if zip_path.exists() else "w"
    with zipfile.ZipFile(zip_path, mode=mode, compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, f"{arc_prefix}/{path.relative_to(source).as_posix()}")


def add_report_files_to_zip(zip_path: Path, output_root: Path) -> None:
    mode = "a" if zip_path.exists() else "w"
    report_names = {
        "opf_proxy_root_inventory.csv",
        "opf_proxy_selected_roots.csv",
        "opf_proxy_worker_reports.csv",
        "opf_proxy_worker_summary.json",
    }
    with zipfile.ZipFile(zip_path, mode=mode, compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for name in report_names:
            path = output_root / name
            if path.exists() and path.is_file():
                zf.write(path, f"opf_proxy_worker_reports/{name}")


def upload_to_hf(local_zip: Path, repo_id: str, repo_type: str, path_in_repo: str, token_env: str, max_attempts: int) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(f"No Hugging Face token found in {token_env}")
    api = HfApi(token=token)
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_zip),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
            )
            return
        except Exception as exc:
            last_error = exc
            wait_seconds = min(2**attempt, 30)
            log(f"HF upload attempt {attempt}/{max_attempts} failed: {exc!r}; retrying in {wait_seconds}s")
            time.sleep(wait_seconds)
    raise RuntimeError(f"HF upload failed after {max_attempts} attempts: {last_error!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--plan-csv", default=None)
    parser.add_argument("--input-root", action="append", default=None, help="Search root. Repeatable. Defaults to /kaggle/input and package root.")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--output-zip", default=None)
    parser.add_argument("--include-regex", default="")
    parser.add_argument("--exclude-regex", default="smoke|canary|sampled6")
    parser.add_argument("--max-roots", type=int, default=None)
    parser.add_argument("--max-scenarios", type=int, default=None, help="Canary cap per root. Use 0/omit for full root.")
    parser.add_argument("--scenario-filter", choices=["stress_or_non_safe", "stress_only", "mixed_safe_near_violation", "all"], default="stress_or_non_safe")
    parser.add_argument("--binary-iterations", type=int, default=8)
    parser.add_argument("--source-vm-pu", type=float, default=1.02)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--hf-repo-id", default="")
    parser.add_argument("--hf-repo-type", default="dataset")
    parser.add_argument("--hf-path-prefix", default="pylovo_backbone_uprn_simbench/opf_proxy_labels")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--hf-upload-max-attempts", type=int, default=5)
    parser.add_argument("--no-hf-upload", action="store_true")
    return parser.parse_args()


def main() -> int:
    bootstrapped = bootstrap_local_package_dirs()
    from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_proxy_labels import run_opf_proxy_labels

    args = parse_args()
    plan_path = Path(args.plan_csv) if args.plan_csv else None
    row = _load_plan(plan_path, args.worker_id)
    input_roots = [Path(value) for value in (args.input_root or [])]
    if not input_roots:
        input_roots = [Path("/kaggle/input"), ROOT]
    output_root = Path(args.output_root) if args.output_root else ROOT / "opf_proxy_worker_outputs" / args.worker_id
    output_root.mkdir(parents=True, exist_ok=True)
    output_zip = Path(args.output_zip) if args.output_zip else ROOT / f"opf_proxy_output_{args.worker_id}.zip"
    if output_zip.exists():
        output_zip.unlink()

    include_regex = str(row.get("include_regex", args.include_regex) or args.include_regex)
    exclude_regex = str(row.get("exclude_regex", args.exclude_regex) or args.exclude_regex)
    scenario_filter = str(row.get("scenario_filter", args.scenario_filter) or args.scenario_filter)
    binary_iterations = int(row.get("binary_iterations", args.binary_iterations) or args.binary_iterations)
    max_roots = int(row.get("max_roots", args.max_roots) or args.max_roots) if (row.get("max_roots", args.max_roots) not in (None, "")) else None
    max_scenarios = _scenario_limit_from_row(row, args.max_scenarios)

    log(f"worker={args.worker_id} bootstrapped={bootstrapped}")
    log(f"input_roots={[str(path) for path in input_roots]}")
    inventory = discover_pf_ready_roots(input_roots, include_regex=include_regex, exclude_regex=exclude_regex)
    inventory_path = output_root / "opf_proxy_root_inventory.csv"
    inventory.to_csv(inventory_path, index=False)
    log(f"inventory roots={len(inventory)} written={inventory_path}")
    if args.inventory_only:
        return 0

    selected = _select_roots(inventory, row, max_roots=max_roots, overwrite=args.overwrite)
    selected_path = output_root / "opf_proxy_selected_roots.csv"
    selected.to_csv(selected_path, index=False)
    log(f"selected roots={len(selected)} max_scenarios_per_root={max_scenarios}")

    reports: list[dict[str, Any]] = []
    start = time.perf_counter()
    for idx, root_row in selected.iterrows():
        snapshot_id = str(root_row["snapshot_id"])
        source_scenario_root = Path(root_row["scenario_root"])
        source_solver_root = Path(root_row["solver_root"])
        topology_root = Path(root_row["topology_root"])
        work_root = output_root / "work" / f"root_{idx:04d}"
        limited_scenario_root, scenario_ids = _write_limited_manifest(source_scenario_root, work_root / "scenario_factory" / f"snapshot={snapshot_id}", max_scenarios)
        limited_solver_root = _write_limited_labels(source_solver_root, work_root / "solver" / f"snapshot={snapshot_id}", scenario_ids)
        overlay_solver_root = output_root / "implementation_root" / "solver" / f"snapshot={snapshot_id}"
        opf_output_root = overlay_solver_root / "opf_proxy"
        log(f"OPF root {idx + 1}/{len(selected)} snapshot={snapshot_id}")
        result = run_opf_proxy_labels(
            topology_root=topology_root,
            scenario_root=limited_scenario_root,
            pf_label_root=limited_solver_root,
            output_root=opf_output_root,
            source_vm_pu=float(args.source_vm_pu),
            max_binary_iterations=binary_iterations,
            scenario_filter=scenario_filter,
        )
        report = dict(result.get("report", {}))
        report.update(
            {
                "snapshot_id": snapshot_id,
                "source_solver_root": str(source_solver_root),
                "source_scenario_root": str(source_scenario_root),
                "source_topology_root": str(topology_root),
                "output_opf_root": str(opf_output_root),
            }
        )
        reports.append(report)

    report_frame = pd.DataFrame(reports)
    if not report_frame.empty:
        report_frame.to_csv(output_root / "opf_proxy_worker_reports.csv", index=False)
    summary = {
        "worker_id": args.worker_id,
        "created_at_utc": now_utc(),
        "input_roots": [str(path) for path in input_roots],
        "inventory_count": int(len(inventory)),
        "selected_root_count": int(len(selected)),
        "scenario_filter": scenario_filter,
        "binary_iterations": binary_iterations,
        "max_scenarios_per_root": max_scenarios,
        "total_label_count": int(sum(int(row.get("label_count", 0) or 0) for row in reports)),
        "total_control_row_count": int(sum(int(row.get("control_row_count", 0) or 0) for row in reports)),
        "total_valid_for_training_count": int(sum(int(row.get("valid_for_training_count", 0) or 0) for row in reports)),
        "runtime_seconds": float(time.perf_counter() - start),
        "caveat": "EV demand-response curtailment/maximum-served OPF proxy only, not full AC OPF.",
    }
    write_json(output_root / "opf_proxy_worker_summary.json", summary)
    add_tree_to_zip(output_zip, output_root / "implementation_root", "implementation_root")
    add_report_files_to_zip(output_zip, output_root)
    log(f"output_zip={output_zip} size_mb={(output_zip.stat().st_size / 1024 / 1024) if output_zip.exists() else 0:.2f}")

    if args.hf_repo_id and not args.no_hf_upload:
        path_in_repo = f"{args.hf_path_prefix}/{args.worker_id}/{output_zip.name}"
        upload_to_hf(
            output_zip,
            repo_id=args.hf_repo_id,
            repo_type=args.hf_repo_type,
            path_in_repo=path_in_repo,
            token_env=args.hf_token_env,
            max_attempts=int(args.hf_upload_max_attempts),
        )
        log(f"uploaded to HF: {args.hf_repo_id}/{path_in_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
