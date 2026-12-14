"""Run one Kaggle/CPU worker for final AC-EV OPF labels.

The worker downloads assigned PF/scenario/topology ZIPs from Hugging Face,
extracts heavy source data under the caller-provided temp directory, writes
compact ``opf_ac_ev`` overlays under the output directory, and uploads partial
overlay ZIPs after each processed root.
"""

from __future__ import annotations

import argparse
import json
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
REQUIRED_PF_FILES = ("labels.parquet", "per_step_summary.parquet")
EXPECTED_OPF_AC_EV_FILES = (
    "opf_ac_schedule_labels.parquet",
    "opf_ac_terminal_labels.parquet",
    "opf_ac_constraint_labels.parquet",
    "opf_ac_objective_labels.parquet",
    "opf_ac_solver_status.parquet",
    "opf_ac_report.json",
    "opf_ac_validation_report.json",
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
    print(f"[opf_ac_ev_worker][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def bootstrap_local_package_dirs() -> list[str]:
    paths: list[str] = []
    for package_dir in LOCAL_PACKAGE_DIRS:
        if package_dir.exists():
            text = str(package_dir)
            if text not in sys.path:
                sys.path.insert(0, text)
            paths.append(text)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return paths


def _has_files(root: Path, names: tuple[str, ...]) -> bool:
    return all((root / name).exists() and (root / name).stat().st_size > 0 for name in names)


def _snapshot_from_solver_root(solver_root: Path) -> str | None:
    if not solver_root.name.startswith("snapshot="):
        return None
    return solver_root.name.split("snapshot=", 1)[1]


def _candidate_base_roots(solver_root: Path) -> list[Path]:
    candidates: list[Path] = []
    for parent in list(solver_root.parents)[:8]:
        candidates.append(parent)
        if parent.name == "solver":
            candidates.append(parent.parent)
        if parent.name == "implementation_root":
            candidates.append(parent)
            candidates.append(parent.parent / "implementation_root")
    out: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key not in seen:
            seen.add(key)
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
            existing = solver_root / "opf_ac_ev"
            opf_complete = all((existing / name).exists() and (existing / name).stat().st_size > 0 for name in EXPECTED_OPF_AC_EV_FILES)
            scenario_count = -1
            try:
                scenario_count = int(len(pd.read_parquet(scenario_root / "scenario_manifest.parquet", columns=["scenario_id"])))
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
                    "opf_ac_ev_complete": bool(opf_complete),
                }
            )
    return pd.DataFrame(rows).sort_values(["opf_ac_ev_complete", "snapshot_id"]).reset_index(drop=True) if rows else pd.DataFrame()


def split_pipe_list(value: Any) -> list[str]:
    try:
        if pd.isna(value):
            return []
    except TypeError:
        pass
    text = str(value or "").strip()
    return [item.strip() for item in text.split("|") if item.strip()] if text else []


def safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target_path = (target_dir / member.filename).resolve()
            if not str(target_path).startswith(str(target_resolved)):
                raise RuntimeError(f"Refusing unsafe zip member path: {member.filename}")
        zf.extractall(target_dir)


def _resolve_hf_token(token: str = "") -> str:
    return str(token or "").strip()


def download_and_extract_source_zips(
    source_zip_paths: list[str],
    repo_id: str,
    repo_type: str,
    token: str,
    zip_dir: Path,
    extract_dir: Path,
) -> list[Path]:
    if not source_zip_paths:
        return []
    from huggingface_hub import hf_hub_download

    token_value = _resolve_hf_token(token)
    if not token_value:
        raise RuntimeError("No Hugging Face token provided")
    downloaded: list[Path] = []
    for path_in_repo in source_zip_paths:
        path_in_repo = path_in_repo.strip().strip("/").replace("\\", "/")
        log(f"downloading source PF zip from HF: {path_in_repo}")
        local_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type=repo_type,
                filename=path_in_repo,
                token=token_value,
                local_dir=str(zip_dir),
            )
        )
        downloaded.append(local_path)
        log(f"extracting source PF zip: {local_path.name}")
        safe_extract_zip(local_path, extract_dir)
    return downloaded


def upload_to_hf(local_zip: Path, repo_id: str, repo_type: str, path_in_repo: str, token: str, max_attempts: int) -> None:
    from huggingface_hub import HfApi

    token_value = _resolve_hf_token(token)
    if not token_value:
        raise RuntimeError("No Hugging Face token provided")
    api = HfApi(token=token_value)
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_zip),
                path_in_repo=path_in_repo.replace("\\", "/"),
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


def _load_plan(plan_path: Path | None, worker_id: str) -> dict[str, Any]:
    if plan_path is None or not plan_path.exists():
        return {"worker_id": worker_id}
    plan = pd.read_csv(plan_path)
    match = plan[plan["worker_id"].astype(str).str.strip().eq(worker_id)]
    if match.empty:
        raise ValueError(f"WORKER_ID={worker_id!r} not found in {plan_path}")
    return match.iloc[0].to_dict()


def _value(row: dict[str, Any], name: str, cli_value: Any) -> Any:
    value = row.get(name, cli_value)
    try:
        if pd.isna(value):
            return cli_value
    except TypeError:
        pass
    return cli_value if value in (None, "") else value


def _str_to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    try:
        if pd.isna(value):
            return False
    except TypeError:
        pass
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _select_roots(inventory: pd.DataFrame, row: dict[str, Any], max_roots: int | None, overwrite: bool) -> pd.DataFrame:
    selected = inventory.copy()
    snapshot_ids = str(_value(row, "snapshot_ids", "") or "").strip()
    if snapshot_ids:
        allowed = {item.strip() for item in snapshot_ids.split("|") if item.strip()}
        selected = selected[selected["snapshot_id"].astype(str).isin(allowed)].copy()
    if not overwrite and "opf_ac_ev_complete" in selected:
        selected = selected[~selected["opf_ac_ev_complete"].fillna(False).astype(bool)].copy()
    selection_mode = str(_value(row, "selection_mode", "offset_slice") or "offset_slice").strip().lower()
    if selection_mode in ("all", "none", "no_slice"):
        pass
    elif selection_mode == "round_robin":
        worker_index = int(_value(row, "worker_index", 0) or 0)
        worker_count = int(_value(row, "worker_count", 1) or 1)
        selected = selected.reset_index(drop=True)
        selected = selected.iloc[[idx for idx in range(len(selected)) if idx % worker_count == worker_index]].copy()
    else:
        root_offset = int(_value(row, "root_offset", 0) or 0)
        if root_offset > 0:
            selected = selected.iloc[root_offset:].copy()
    if max_roots is not None:
        selected = selected.head(int(max_roots)).copy()
    return selected.reset_index(drop=True)


def _scenario_limit(row: dict[str, Any], cli_value: int | None) -> int | None:
    value = cli_value if cli_value is not None else _value(row, "max_scenarios", None)
    if value in (None, "", 0, "0"):
        return None
    return int(value)


def _resolve_plan_relative_path(row: dict[str, Any], name: str, plan_path: Path | None) -> Path | None:
    value = row.get(name, "")
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    if plan_path is not None:
        candidate = plan_path.parent / path
        if candidate.exists():
            return candidate
    return ROOT / text


def _load_assignment_scenarios(row: dict[str, Any], plan_path: Path | None) -> pd.DataFrame | None:
    path = _resolve_plan_relative_path(row, "scenario_ids_file", plan_path)
    if path is None:
        return None
    frame = pd.read_csv(path)
    if "scenario_id" not in frame.columns:
        raise ValueError(f"Scenario assignment file is missing scenario_id column: {path}")
    if "snapshot_id" not in frame.columns:
        frame["snapshot_id"] = ""
    frame["scenario_id"] = frame["scenario_id"].dropna().astype(str)
    frame["snapshot_id"] = frame["snapshot_id"].fillna("").astype(str)
    return frame


def _scenario_ids_for_snapshot(assignments: pd.DataFrame | None, snapshot_id: str) -> list[str] | None:
    if assignments is None:
        return None
    rows = assignments
    if "snapshot_id" in assignments.columns and assignments["snapshot_id"].astype(str).str.strip().ne("").any():
        rows = assignments[assignments["snapshot_id"].astype(str).eq(str(snapshot_id))]
    return rows["scenario_id"].dropna().astype(str).tolist()


def add_one_solver_root_to_zip(zip_path: Path, overlay_solver_root: Path, snapshot_id: str) -> None:
    if not overlay_solver_root.exists():
        return
    mode = "a" if zip_path.exists() else "w"
    arc_prefix = f"implementation_root/solver/snapshot={snapshot_id}"
    with zipfile.ZipFile(zip_path, mode=mode, compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for path in overlay_solver_root.rglob("*"):
            if path.is_file():
                zf.write(path, f"{arc_prefix}/{path.relative_to(overlay_solver_root).as_posix()}")


def add_report_files_to_zip(zip_path: Path, output_root: Path) -> None:
    names = {
        "opf_ac_ev_root_inventory.csv",
        "opf_ac_ev_selected_roots.csv",
        "opf_ac_ev_worker_reports.csv",
        "opf_ac_ev_worker_summary.json",
    }
    mode = "a" if zip_path.exists() else "w"
    with zipfile.ZipFile(zip_path, mode=mode, compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for name in names:
            path = output_root / name
            if path.exists():
                zf.write(path, f"opf_ac_ev_worker_reports/{name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--plan-csv", default=None)
    parser.add_argument("--input-root", action="append", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--output-zip", default=None)
    parser.add_argument("--include-regex", default="all48|balanced|empirical|full4395|v3")
    parser.add_argument("--exclude-regex", default="smoke|canary|sampled6")
    parser.add_argument("--max-roots", type=int, default=None)
    parser.add_argument("--root-offset", type=int, default=0)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--engine", default="all48_radial_branch_flow_socp")
    parser.add_argument("--sampling-strategy", default="mixed_opf_training")
    parser.add_argument("--source-vm-pu", type=float, default=1.02)
    parser.add_argument("--expected-steps", type=int, default=48)
    parser.add_argument("--time-step-hours", type=float, default=0.5)
    parser.add_argument("--solver-timeout-seconds", type=int, default=600)
    parser.add_argument("--max-runtime-per-scenario", type=int, default=900)
    parser.add_argument("--max-failures-before-abort", type=int, default=20)
    parser.add_argument("--batch-size-scenarios", type=int, default=5)
    parser.add_argument("--availability-mode", default="session_aware_then_terminal_aggregate")
    parser.add_argument("--v-max-hard", type=float, default=1.05)
    parser.add_argument("--radialization-mode", choices=["strict", "auto_spanning_tree"], default="auto_spanning_tree")
    parser.add_argument("--skip-known-bad-areas", action="store_true")
    parser.add_argument("--no-post-pf-details", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--download-source-zips", action="store_true")
    parser.add_argument("--source-zip-path", action="append", default=None)
    parser.add_argument("--source-zip-dir", default=None)
    parser.add_argument("--source-extract-dir", default=None)
    parser.add_argument("--hf-source-repo-id", default="")
    parser.add_argument("--hf-source-repo-type", default="dataset")
    parser.add_argument("--hf-repo-id", default="")
    parser.add_argument("--hf-repo-type", default="dataset")
    parser.add_argument("--hf-path-prefix", default="pylovo_backbone_uprn_simbench/opf_ac_ev_labels")
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--hf-upload-max-attempts", type=int, default=5)
    parser.add_argument("--upload-each-root", action="store_true")
    parser.add_argument("--no-hf-upload", action="store_true")
    return parser.parse_args()


def main() -> int:
    bootstrapped = bootstrap_local_package_dirs()
    from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels import run_opf_ac_ev_labels

    args = parse_args()
    plan_path = Path(args.plan_csv) if args.plan_csv else None
    row = _load_plan(plan_path, args.worker_id)
    input_roots = [Path(value) for value in (args.input_root or [])] or [Path("/kaggle/input"), ROOT]
    output_root = Path(args.output_root) if args.output_root else ROOT / "opf_ac_ev_worker_outputs" / args.worker_id
    output_root.mkdir(parents=True, exist_ok=True)
    output_zip = Path(args.output_zip) if args.output_zip else ROOT / f"opf_ac_ev_output_{args.worker_id}.zip"
    if output_zip.exists():
        output_zip.unlink()

    if args.download_source_zips:
        source_zip_paths = split_pipe_list(row.get("source_zip_paths", "")) + list(args.source_zip_path or [])
        source_zip_dir = Path(args.source_zip_dir) if args.source_zip_dir else output_root / "source_zips"
        source_extract_dir = Path(args.source_extract_dir) if args.source_extract_dir else output_root / "source_extract"
        repo_id = args.hf_source_repo_id or args.hf_repo_id
        if source_zip_paths and not repo_id:
            raise RuntimeError("--download-source-zips requires --hf-source-repo-id or --hf-repo-id")
        downloaded = download_and_extract_source_zips(
            source_zip_paths=source_zip_paths,
            repo_id=repo_id,
            repo_type=args.hf_source_repo_type,
            token=args.hf_token,
            zip_dir=source_zip_dir,
            extract_dir=source_extract_dir,
        )
        if downloaded:
            input_roots.insert(0, source_extract_dir)
            log(f"downloaded/extracted source zips={len(downloaded)} into {source_extract_dir}")

    include_regex = str(_value(row, "include_regex", args.include_regex) or "")
    exclude_regex = str(_value(row, "exclude_regex", args.exclude_regex) or "")
    max_roots_value = args.max_roots if args.max_roots is not None else _value(row, "max_roots", None)
    max_roots = int(max_roots_value) if max_roots_value not in (None, "") else None
    if "root_offset" not in row or row.get("root_offset") in (None, ""):
        row["root_offset"] = int(args.root_offset or 0)
    max_scenarios = _scenario_limit(row, args.max_scenarios)

    log(f"worker={args.worker_id} bootstrapped={bootstrapped}")
    inventory = discover_pf_ready_roots(input_roots, include_regex=include_regex, exclude_regex=exclude_regex)
    inventory.to_csv(output_root / "opf_ac_ev_root_inventory.csv", index=False)
    log(f"inventory roots={len(inventory)}")
    if args.inventory_only:
        return 0

    selected = _select_roots(inventory, row, max_roots=max_roots, overwrite=args.overwrite)
    selected.to_csv(output_root / "opf_ac_ev_selected_roots.csv", index=False)
    log(f"selected roots={len(selected)} max_scenarios_total={max_scenarios}")

    reports: list[dict[str, Any]] = []
    start = time.perf_counter()
    remaining_scenarios = max_scenarios
    assignment_scenarios = _load_assignment_scenarios(row, plan_path)
    for idx, root_row in selected.iterrows():
        if remaining_scenarios is not None and remaining_scenarios <= 0:
            log("worker scenario budget exhausted; stopping root loop")
            break
        snapshot_id = str(root_row["snapshot_id"])
        overlay_solver_root = output_root / "implementation_root" / "solver" / f"snapshot={snapshot_id}"
        opf_output_root = overlay_solver_root / "opf_ac_ev"
        root_scenario_ids = _scenario_ids_for_snapshot(assignment_scenarios, snapshot_id)
        if root_scenario_ids == []:
            log(f"OPF-AC-EV root {idx + 1}/{len(selected)} snapshot={snapshot_id} has no assigned scenarios; skipping")
            continue
        log(f"OPF-AC-EV root {idx + 1}/{len(selected)} snapshot={snapshot_id}")
        root_scenario_limit = remaining_scenarios if remaining_scenarios is not None else None
        result = run_opf_ac_ev_labels(
            topology_root=Path(root_row["topology_root"]),
            scenario_root=Path(root_row["scenario_root"]),
            pf_label_root=Path(root_row["solver_root"]),
            output_root=opf_output_root,
            engine=str(_value(row, "engine", args.engine)),
            sampling_strategy=str(_value(row, "sampling_strategy", args.sampling_strategy)),
            source_vm_pu=float(_value(row, "source_vm_pu", args.source_vm_pu)),
            expected_steps=int(_value(row, "expected_steps", args.expected_steps)),
            time_step_hours=float(_value(row, "time_step_hours", args.time_step_hours)),
            max_scenarios=root_scenario_limit,
            solver_timeout_seconds=int(_value(row, "solver_timeout_seconds", args.solver_timeout_seconds)),
            max_runtime_per_scenario=int(_value(row, "max_runtime_per_scenario", args.max_runtime_per_scenario)),
            max_failures_before_abort=int(_value(row, "max_failures_before_abort", args.max_failures_before_abort)),
            resume_if_output_exists=True,
            batch_size_scenarios=int(_value(row, "batch_size_scenarios", args.batch_size_scenarios)),
            availability_mode=str(_value(row, "availability_mode", args.availability_mode)),
            v_max_hard=float(_value(row, "v_max_hard", args.v_max_hard)),
            write_post_pf_details=not bool(args.no_post_pf_details),
            radialization_mode=str(_value(row, "radialization_mode", args.radialization_mode)),
            skip_known_bad_areas=bool(args.skip_known_bad_areas or _str_to_bool(_value(row, "skip_known_bad_areas", True))),
            scenario_ids=root_scenario_ids,
        )
        reports.append({"worker_id": args.worker_id, "snapshot_id": snapshot_id, **result})
        if remaining_scenarios is not None:
            consumed = int(result.get("processed_this_run") or result.get("row_count") or 0)
            remaining_scenarios = max(0, remaining_scenarios - consumed)
        pd.DataFrame(reports).to_csv(output_root / "opf_ac_ev_worker_reports.csv", index=False)
        add_one_solver_root_to_zip(output_zip, overlay_solver_root, snapshot_id)
        if args.hf_repo_id and not args.no_hf_upload and args.upload_each_root:
            root_zip = output_root / f"opf_ac_ev_output_{args.worker_id}_{idx + 1:03d}_{snapshot_id[:60]}.zip"
            if root_zip.exists():
                root_zip.unlink()
            add_one_solver_root_to_zip(root_zip, overlay_solver_root, snapshot_id)
            add_report_files_to_zip(root_zip, output_root)
            path_in_repo = f"{args.hf_path_prefix}/{args.worker_id}/{root_zip.name}"
            upload_to_hf(root_zip, args.hf_repo_id, args.hf_repo_type, path_in_repo, args.hf_token, args.hf_upload_max_attempts)
            log(f"uploaded partial root overlay to HF: {path_in_repo}")

    summary = {
        "artifact": "opf_ac_ev_kaggle_worker",
        "worker_id": args.worker_id,
        "generated_at_utc": now_utc(),
        "selected_root_count": int(len(selected)),
        "processed_root_count": int(len(reports)),
        "runtime_seconds": float(time.perf_counter() - start),
        "output_zip": str(output_zip),
        "reports": reports,
    }
    write_json(output_root / "opf_ac_ev_worker_summary.json", summary)
    add_report_files_to_zip(output_zip, output_root)
    if args.hf_repo_id and not args.no_hf_upload:
        path_in_repo = f"{args.hf_path_prefix}/{args.worker_id}/{output_zip.name}"
        upload_to_hf(output_zip, args.hf_repo_id, args.hf_repo_type, path_in_repo, args.hf_token, args.hf_upload_max_attempts)
        log(f"uploaded worker overlay to HF: {path_in_repo}")
    log(f"done output_zip={output_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
