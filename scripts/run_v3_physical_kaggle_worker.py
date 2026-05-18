"""Run one Scenario Factory V3 physical shard on Kaggle.

The package builder writes one compact input folder per worker.  This runner
loads the worker row from the plan CSV, reuses that worker's topology slice,
exports V3 physical scenario tables, runs the proven pandapower PF label path,
zips the outputs, and optionally uploads the zip to Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
LOCAL_PACKAGE_DIRS = [ROOT / "python_packages", ROOT / "site_packages"]


def bootstrap_local_package_dirs() -> list[str]:
    paths: list[str] = []
    for package_dir in LOCAL_PACKAGE_DIRS:
        if not package_dir.exists():
            continue
        text = str(package_dir)
        if text not in sys.path:
            sys.path.insert(0, text)
        paths.append(text)
    if paths:
        existing = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
        merged = paths + [item for item in existing if item not in paths]
        os.environ["PYTHONPATH"] = os.pathsep.join(merged)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return paths


def log(message: str) -> None:
    print(f"[v3_kaggle_worker][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def row_value(row: pd.Series, name: str, default: Any = None) -> Any:
    if name not in row:
        return default
    value = row.get(name)
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    return value


def find_plan_csv(name_or_path: str) -> Path:
    direct = Path(name_or_path)
    if direct.exists():
        return direct
    candidates: list[Path] = []
    search_roots = [ROOT / "configs", Path("/kaggle/input")]
    for root in search_roots:
        if not root.exists():
            continue
        candidates.extend(sorted(root.rglob("*.csv")))
    matches = [path for path in candidates if path.name == name_or_path]
    if matches:
        return sorted(matches, key=lambda item: len(str(item)))[0]
    visible = "\n".join(f" - {path}" for path in candidates[:200])
    raise FileNotFoundError(f"Could not find plan CSV {name_or_path!r}. Visible CSVs:\n{visible}")


def add_tree_to_zip(zip_path: Path, source: Path, arc_prefix: str) -> None:
    if not source.exists():
        return
    with zipfile.ZipFile(zip_path, mode="a", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        if source.is_file():
            zf.write(source, f"{arc_prefix}/{source.name}")
            return
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, f"{arc_prefix}/{path.relative_to(source).as_posix()}")


def make_output_zip(worker_id: str, snapshot_id: str, output_zip: Path, append: bool = False, manifest_prefix: str = None) -> Path:
    if not append and output_zip.exists():
        output_zip.unlink()
    roots = [
        ROOT / "implementation_root" / "scenario_factory" / f"snapshot={snapshot_id}",
        ROOT / "implementation_root" / "topology" / "phase3_9" / f"snapshot={snapshot_id}",
        ROOT / "implementation_root" / "solver" / f"snapshot={snapshot_id}",
    ]
    for root in roots:
        add_tree_to_zip(output_zip, root, root.relative_to(ROOT).as_posix())
    reports = ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    prefix = manifest_prefix if manifest_prefix else worker_id
    for report_name in [
        f"{prefix}_run_manifest.json",
        f"{prefix}_physical_smoke_readiness.json",
        f"{prefix}_physical_smoke_readiness.md",
        f"{prefix}_safety_gate_report.json",
        f"{prefix}_safety_gate_report.md",
    ]:
        add_tree_to_zip(output_zip, reports / report_name, reports.relative_to(ROOT).as_posix())
    return output_zip


def evaluate_safety_gates(labels_path: Path, row: pd.Series) -> dict[str, Any]:
    """Evaluate lightweight post-run safety gates from the worker label table.

    The older v2 runner used batch-stop gates while producing labels. V3 shards
    are now intentionally small, so this report preserves the output ZIP and
    records whether the shard should be accepted, watched, or quarantined.
    """

    defaults = {
        "batch_allow_hard_count": 1,
        "batch_stop_max_density_hard_rate": 0.10,
        "batch_stop_max_pf_failure_rate": 0.18,
        "batch_stop_max_production_mid_viol_rate": 0.12,
        "batch_stop_max_production_base_invalid_rate": 0.10,
    }
    gates = {
        name: row_value(row, name, default)
        for name, default in defaults.items()
    }
    labels = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()
    label_count = int(len(labels))

    def rate_from_bool(column: str) -> float:
        if label_count == 0 or column not in labels:
            return 0.0
        values = labels[column].fillna(False).astype(bool)
        return float(values.mean())

    invalid_count = 0
    if "label_valid_for_gnn" in labels and label_count:
        invalid_count = int((~labels["label_valid_for_gnn"].fillna(False).astype(bool)).sum())
    if "invalid_reason" in labels and label_count:
        invalid_reason = labels["invalid_reason"].fillna("").astype(str).str.strip()
        invalid_count = max(invalid_count, int((invalid_reason != "").sum()))

    density_hard_count = 0
    if "density_hard" in labels and label_count:
        density_hard_count = int(labels["density_hard"].fillna(False).astype(bool).sum())
    elif "invalid_reason" in labels and label_count:
        density_hard_count = int(labels["invalid_reason"].fillna("").astype(str).str.contains("density_hard").sum())

    pf_failure_rate = 0.0
    if "pf_converged" in labels and label_count:
        pf_failure_rate = float((~labels["pf_converged"].fillna(False).astype(bool)).mean())

    stress_distribution = {}
    if "primary_class" in labels and label_count:
        stress_distribution = labels["primary_class"].fillna("UNKNOWN").astype(str).value_counts().to_dict()

    metrics = {
        "label_count": label_count,
        "invalid_or_hard_count": invalid_count,
        "density_hard_count": density_hard_count,
        "density_hard_rate": float(density_hard_count / label_count) if label_count else 0.0,
        "pf_failure_rate": pf_failure_rate,
        "production_mid_bad_rate": rate_from_bool("production_mid_bad"),
        "production_base_invalid_rate": rate_from_bool("production_base_invalid"),
        "stress_distribution": {str(k): int(v) for k, v in stress_distribution.items()},
    }
    failures: list[str] = []
    if metrics["invalid_or_hard_count"] > int(gates["batch_allow_hard_count"]):
        failures.append(f"hard_count_{metrics['invalid_or_hard_count']}_above_{int(gates['batch_allow_hard_count'])}")
    if metrics["density_hard_rate"] > float(gates["batch_stop_max_density_hard_rate"]):
        failures.append("density_hard_rate_above_gate")
    if metrics["pf_failure_rate"] > float(gates["batch_stop_max_pf_failure_rate"]):
        failures.append("pf_failure_rate_above_gate")
    if metrics["production_mid_bad_rate"] > float(gates["batch_stop_max_production_mid_viol_rate"]):
        failures.append("production_mid_bad_rate_above_gate")
    if metrics["production_base_invalid_rate"] > float(gates["batch_stop_max_production_base_invalid_rate"]):
        failures.append("production_base_invalid_rate_above_gate")

    return {
        "gate_ok": not failures,
        "failures": failures,
        "metrics": metrics,
        "gates": gates,
        "mode": row_value(row, "safety_gate_mode", "report_and_preserve_output_zip"),
    }


def write_safety_gate_report(worker_id: str, report: dict[str, Any]) -> dict[str, Path]:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_ROOT / f"{worker_id}_safety_gate_report.json"
    md_path = REPORT_ROOT / f"{worker_id}_safety_gate_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        f"# V3 Worker Safety Gate Report: {worker_id}",
        "",
        f"- Gate OK: `{report['gate_ok']}`",
        f"- Mode: `{report['mode']}`",
        f"- Failures: `{', '.join(report['failures']) if report['failures'] else 'none'}`",
        "",
        "## Metrics",
    ]
    for key, value in report["metrics"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    lines.append("## Gates")
    for key, value in report["gates"].items():
        lines.append(f"- `{key}`: `{value}`")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def upload_to_hf(
    local_zip: Path,
    repo_id: str,
    repo_type: str,
    path_in_repo: str,
    token_env: str,
    token_file: Path | None,
    max_attempts: int,
) -> None:
    from huggingface_hub import HfApi

    token = None
    if token_file is not None and token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(f"No Hugging Face token found in token file or {token_env}")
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
        except Exception as exc:  # pragma: no cover - network path
            last_error = exc
            wait_seconds = min(2**attempt, 30)
            log(f"HF upload attempt {attempt}/{max_attempts} failed: {exc!r}; retrying in {wait_seconds}s")
            time.sleep(wait_seconds)
    raise RuntimeError(f"HF upload failed after {max_attempts} attempts: {last_error!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--plan-csv-name", default="shards_v3_physical_smoke500_40workers_b13online_b12offline.csv")
    parser.add_argument("--pf-campaign-mode", default=None, help="Optional override: peak_critical, sampled6, sampled12, all48, all96.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override generated injection timesteps; default comes from the plan row/PF campaign.")
    parser.add_argument("--run-real-pandapower-pf", action="store_true", default=True)
    parser.add_argument("--no-run-real-pandapower-pf", dest="run_real_pandapower_pf", action="store_false")
    parser.add_argument("--source-vm-pu", type=float, default=1.02)
    parser.add_argument("--run-opf-proxy-labels", action="store_true")
    parser.add_argument(
        "--opf-proxy-scenario-filter",
        choices=["stress_or_non_safe", "stress_only", "mixed_safe_near_violation", "all"],
        default="stress_or_non_safe",
    )
    parser.add_argument("--opf-proxy-binary-iterations", type=int, default=8)
    parser.add_argument("--reuse-existing", action="store_true", default=True)
    parser.add_argument("--max-batches", type=int, default=None, help="Optional canary cap: run only the first N area batches for this worker.")
    parser.add_argument("--output-zip", default=None)
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--hf-repo-type", default="dataset")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--hf-token-file", default=None)
    parser.add_argument("--hf-path-prefix", default="pylovo_backbone_uprn_simbench/v3_physical_smoke500")
    parser.add_argument("--hf-upload-max-attempts", type=int, default=5)
    parser.add_argument("--force-hf-upload", action="store_true", help="Upload even when the plan row says upload_to_hf_recommended=False.")
    parser.add_argument("--no-hf-upload", action="store_true", help="Never upload to Hugging Face, even when the plan row recommends it.")
    parser.add_argument("--stop-on-hf-upload-error", action="store_true")
    return parser.parse_args()


def main() -> int:
    bootstrapped_paths = bootstrap_local_package_dirs()
    from implementation_root.scenario_factory.v3 import (
        PhysicalSmokePaths,
        ScenarioFactoryV3Config,
        normalize_pf_campaign_mode,
        run_v3_physical_pf_smoke,
        write_physical_smoke_readiness,
        write_v3_physical_scenario_snapshot,
    )

    args = parse_args()
    plan_path = find_plan_csv(args.plan_csv_name)
    plan = pd.read_csv(plan_path)
    match = plan[plan["worker_id"].astype(str).str.strip().eq(args.worker_id)]
    if match.empty:
        raise ValueError(f"WORKER_ID={args.worker_id!r} not found in {plan_path}")
    row = match.iloc[0]
    base_snapshot_id = str(row.get("snapshot_id", f"pf_surrogate_v3_physical_smoke500_{args.worker_id}"))
    row_campaign_mode = row_value(row, "pf_campaign_mode")
    campaign_mode = normalize_pf_campaign_mode(args.pf_campaign_mode or row_campaign_mode)
    pf_mode = str(row_value(row, "pf_mode", campaign_mode.pf_mode))
    pf_detail_mode = str(row_value(row, "pf_detail_mode", campaign_mode.pf_detail_mode))
    timesteps = int(args.timesteps or row_value(row, "timesteps", campaign_mode.expected_pf_steps_per_scenario))
    if args.pf_campaign_mode:
        pf_mode = campaign_mode.pf_mode
        pf_detail_mode = campaign_mode.pf_detail_mode
        timesteps = int(args.timesteps or campaign_mode.expected_pf_steps_per_scenario)
    worker_input_root = ROOT / "worker_inputs" / args.worker_id
    selected_path = worker_input_root / "physical_smoke_area_selection.parquet"
    original_topology_root = worker_input_root / "topology"
    if not selected_path.exists():
        raise FileNotFoundError(selected_path)
    if not original_topology_root.exists():
        raise FileNotFoundError(original_topology_root)

    full_selected_areas = pd.read_parquet(selected_path)

    log(f"worker={args.worker_id} plan={plan_path}")
    log(
        f"total_areas={len(full_selected_areas)} base_snapshot={base_snapshot_id} "
        f"campaign_mode={campaign_mode.name} pf_mode={pf_mode} pf_detail_mode={pf_detail_mode} timesteps={timesteps}"
    )
    log(f"bootstrapped_package_dirs={bootstrapped_paths}")

    cumulative_zip = Path(args.output_zip) if args.output_zip else ROOT / f"distributed_output_{base_snapshot_id}.zip"
    if cumulative_zip.exists():
        cumulative_zip.unlink()

    batch_size = int(row_value(row, "batch_size_areas", 10))
    total_areas = len(full_selected_areas)
    upload_recommended = parse_bool(row.get("upload_to_hf_recommended"), False)
    upload_requested = bool(args.force_hf_upload or upload_recommended) and not bool(args.no_hf_upload)

    total_batches = (total_areas + batch_size - 1) // batch_size
    if args.max_batches is not None:
        total_batches = min(total_batches, max(0, int(args.max_batches)))

    for batch_idx in range(total_batches):
        batch_areas = full_selected_areas.iloc[batch_idx * batch_size : (batch_idx + 1) * batch_size].copy()
        if batch_areas.empty:
            break

        snapshot_id = f"{base_snapshot_id}_batch_{batch_idx}"
        scenario_root = ROOT / "implementation_root" / "scenario_factory" / f"snapshot={snapshot_id}"
        canonical_topology_root = ROOT / "implementation_root" / "topology" / "phase3_9" / f"snapshot={snapshot_id}"
        solver_root = ROOT / "implementation_root" / "solver" / f"snapshot={snapshot_id}"

        manifest_path = REPORT_ROOT / f"{args.worker_id}_batch_{batch_idx}_run_manifest.json"
        batch_zip = ROOT / f"{args.worker_id}_batch_{batch_idx}.zip"

        if manifest_path.exists() and batch_zip.exists() and args.reuse_existing:
            log(f"Batch {batch_idx} ({len(batch_areas)} areas) already completed, skipping. Found {manifest_path.name}")
            make_output_zip(args.worker_id, snapshot_id, cumulative_zip, append=True, manifest_prefix=f"{args.worker_id}_batch_{batch_idx}")
            continue

        log(f"Starting batch {batch_idx}: {len(batch_areas)} areas, snapshot={snapshot_id}")

        canonical_topology_root.parent.mkdir(parents=True, exist_ok=True)
        if not canonical_topology_root.exists():
            canonical_topology_root.mkdir(parents=True, exist_ok=True)
            for path in original_topology_root.rglob("*"):
                if path.is_file():
                    target = canonical_topology_root / path.relative_to(original_topology_root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(path.read_bytes())

        batch_areas["topology_root"] = str(canonical_topology_root)
        batch_areas["topology_root_name"] = canonical_topology_root.name

        cfg = ScenarioFactoryV3Config(
            project_root=ROOT,
            grid_ev_advisory_data=ROOT / "data" / "grid_ev_advisory_data",
            pf_detail_mode=pf_detail_mode,
            class_balance_mode=str(row_value(row, "class_balance_mode", "standard")),
            boundary_search_physical_evaluator_enabled=bool(args.run_real_pandapower_pf),
            enable_global_alpha=False,
            canary_area_min=1,
            canary_area_max=max(500, int(row.get("area_count", len(batch_areas)))),
        )
        cfg.validate()

        scenario_outputs = write_v3_physical_scenario_snapshot(
            selected_areas=batch_areas,
            scenario_root=scenario_root,
            report_root=REPORT_ROOT,
            config=cfg,
            timesteps=timesteps,
        )
        log(f"Batch {batch_idx} scenario rows written: {scenario_outputs['scenarios']}")

        if args.run_real_pandapower_pf:
            solver_outputs = run_v3_physical_pf_smoke(
                topology_root=canonical_topology_root,
                scenario_root=scenario_root,
                solver_root=solver_root,
                pf_mode=pf_mode,
                pf_detail_mode=pf_detail_mode,
                worker_id=args.worker_id,
                shard_id=snapshot_id,
                reuse_existing=args.reuse_existing,
            )
        else:
            solver_outputs = {
                "labels": solver_root / "labels.parquet",
                "pf_node_labels": solver_root / "pf_node_labels.parquet",
                "pf_edge_labels": solver_root / "pf_edge_labels.parquet",
                "run_manifest": solver_root / "run_manifest.json",
            }
            log("real pandapower PF skipped by flag")

        opf_proxy_report = {"skipped": True, "reason": "run_opf_proxy_labels flag false"}
        if args.run_opf_proxy_labels:
            labels_path = Path(solver_outputs.get("labels", solver_root / "labels.parquet"))
            if not labels_path.exists():
                raise FileNotFoundError(f"Cannot generate OPF proxy labels before PF labels exist: {labels_path}")
            from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_proxy_labels import run_opf_proxy_labels

            opf_root = solver_root / "opf_proxy"
            log(
                "Generating OPF proxy labels "
                f"filter={args.opf_proxy_scenario_filter} iterations={args.opf_proxy_binary_iterations}"
            )
            opf_result = run_opf_proxy_labels(
                topology_root=canonical_topology_root,
                scenario_root=scenario_root,
                pf_label_root=solver_root,
                output_root=opf_root,
                source_vm_pu=float(args.source_vm_pu),
                max_binary_iterations=int(args.opf_proxy_binary_iterations),
                scenario_filter=args.opf_proxy_scenario_filter,
            )
            opf_paths = {
                "opf_proxy_control_labels": opf_root / "opf_proxy_control_labels.parquet",
                "opf_proxy_post_pf_node_labels": opf_root / "opf_proxy_post_pf_node_labels.parquet",
                "opf_proxy_post_pf_edge_labels": opf_root / "opf_proxy_post_pf_edge_labels.parquet",
                "opf_proxy_objective_labels": opf_root / "opf_proxy_objective_labels.parquet",
                "opf_proxy_constraint_labels": opf_root / "opf_proxy_constraint_labels.parquet",
                "opf_proxy_solver_status": opf_root / "opf_proxy_solver_status.parquet",
                "opf_proxy_report": opf_root / "opf_proxy_report.json",
            }
            missing_opf = [str(path) for path in opf_paths.values() if not path.exists()]
            if missing_opf:
                raise RuntimeError(f"OPF proxy generation did not write expected files: {missing_opf}")
            solver_outputs.update(opf_paths)
            opf_proxy_report = opf_result.get("report", {})
            log(
                "OPF proxy rows generated: "
                f"labels={opf_proxy_report.get('label_count', 0)} "
                f"valid={opf_proxy_report.get('valid_for_training_count', 0)}"
            )

        paths = PhysicalSmokePaths(
            scenario_root=scenario_root,
            topology_root=canonical_topology_root,
            solver_root=solver_root,
            report_root=REPORT_ROOT,
        )
        readiness_outputs = write_physical_smoke_readiness(
            paths=paths,
            area_count=int(len(batch_areas)),
            scenario_count_expected=int(len(batch_areas) * 14),
            run_real_pf=args.run_real_pandapower_pf,
            qa_root_name_filter=solver_root.name,
        )
        for key, value in readiness_outputs.items():
            target = REPORT_ROOT / f"{args.worker_id}_batch_{batch_idx}_{Path(value).name}"
            if Path(value) != target and Path(value).exists():
                target.write_bytes(Path(value).read_bytes())

        run_manifest = {
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "worker_id": args.worker_id,
            "batch_index": batch_idx,
            "plan_csv": str(plan_path),
            "pool": row.get("pool"),
            "account_group": row.get("account_group"),
            "area_count": int(len(batch_areas)),
            "scenario_count_expected": int(len(batch_areas) * 14),
            "snapshot_id": snapshot_id,
            "pf_campaign_mode": campaign_mode.name,
            "class_balance_mode": cfg.class_balance_mode,
            "pf_mode": pf_mode,
            "pf_detail_mode": pf_detail_mode,
            "pf_expected_steps_per_scenario": campaign_mode.expected_pf_steps_per_scenario,
            "timesteps": int(timesteps),
            "source_vm_pu": float(args.source_vm_pu),
            "run_opf_proxy_labels": bool(args.run_opf_proxy_labels),
            "opf_proxy_scenario_filter": args.opf_proxy_scenario_filter,
            "opf_proxy_binary_iterations": int(args.opf_proxy_binary_iterations),
            "opf_proxy_report": opf_proxy_report,
            "scenario_root": str(scenario_root),
            "topology_root": str(canonical_topology_root),
            "solver_root": str(solver_root),
            "solver_outputs": {key: str(value) for key, value in solver_outputs.items()},
            "caveat": "Physical secondary-area LV PF worker; not hidden UKPN LV cable truth.",
        }
        labels_output = Path(solver_outputs.get("labels", solver_root / "labels.parquet"))
        safety_gate_report = evaluate_safety_gates(labels_output, row)

        # Write batch safety reports
        json_path = REPORT_ROOT / f"{args.worker_id}_batch_{batch_idx}_safety_gate_report.json"
        REPORT_ROOT / f"{args.worker_id}_batch_{batch_idx}_safety_gate_report.md"
        json_path.write_text(json.dumps(safety_gate_report, indent=2), encoding="utf-8")
        run_manifest["safety_gate"] = safety_gate_report
        manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

        if batch_zip.exists():
            batch_zip.unlink()
        make_output_zip(args.worker_id, snapshot_id, batch_zip, append=False, manifest_prefix=f"{args.worker_id}_batch_{batch_idx}")
        make_output_zip(args.worker_id, snapshot_id, cumulative_zip, append=True, manifest_prefix=f"{args.worker_id}_batch_{batch_idx}")
        log(f"Batch {batch_idx} output zip: {batch_zip} ({batch_zip.stat().st_size / 1024 / 1024:.1f} MB)")

    if upload_requested and args.hf_repo_id and cumulative_zip.exists():
        path_in_repo = f"{args.hf_path_prefix}/{args.worker_id}/{cumulative_zip.name}"
        try:
            upload_to_hf(
                cumulative_zip,
                repo_id=args.hf_repo_id,
                repo_type=args.hf_repo_type,
                path_in_repo=path_in_repo,
                token_env=args.hf_token_env,
                token_file=Path(args.hf_token_file) if args.hf_token_file else None,
                max_attempts=args.hf_upload_max_attempts,
            )
            log(f"uploaded cumulative zip to HF: {args.hf_repo_id}/{path_in_repo}")
        except Exception as exc:
            log(f"HF upload failed: {exc!r}")
            if args.stop_on_hf_upload_error:
                raise
    elif upload_requested and not args.hf_repo_id:
        log("HF upload requested but skipped because --hf-repo-id is blank")
    elif upload_requested and not cumulative_zip.exists():
        log(f"HF upload requested but skipped because cumulative zip does not exist: {cumulative_zip}")
    else:
        log(
            "HF upload skipped; "
            f"upload_to_hf_recommended={upload_recommended}, "
            f"force_hf_upload={args.force_hf_upload}, no_hf_upload={args.no_hf_upload}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
