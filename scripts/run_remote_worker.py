"""Run one LV digital-twin shard on Kaggle, Colab, or a Linux VM.

Run this from the extracted Kaggle local-mirror bundle root.  The wrapper keeps
the remote command close to the local runner while adding worker metadata,
checkpoint zips, and optional Hugging Face uploads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "implementation_root" / "topology" / "phase3_9" / "run_pylovo_backbone_uprn_simbench_005.py"
LOCAL_PACKAGE_DIRS = [ROOT / "python_packages", ROOT / "site_packages"]


def bootstrap_local_package_dirs() -> list[str]:
    """Expose bundled pure-Python packages to this process and child runners."""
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
    return paths


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(f"[remote_worker][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def add_tree_to_zip(zip_path: Path, source: Path, arc_prefix: str) -> None:
    import zipfile

    if not source.exists():
        return
    mode = "a" if zip_path.exists() else "w"
    with zipfile.ZipFile(zip_path, mode=mode, compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        if source.is_file():
            zf.write(source, f"{arc_prefix}/{source.name}")
            return
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, f"{arc_prefix}/{path.relative_to(source).as_posix()}")


def make_output_zip(snapshot_suffix: str, output_zip: Path) -> None:
    if output_zip.exists():
        output_zip.unlink()
    patterns = [
        ROOT / "implementation_root" / "topology" / "phase3_9",
        ROOT / "implementation_root" / "scenario_factory",
        ROOT / "implementation_root" / "solver",
        ROOT / "implementation_root" / "reports",
    ]
    for base in patterns[:3]:
        if not base.exists():
            continue
        for child in base.iterdir():
            if snapshot_suffix in child.name:
                add_tree_to_zip(output_zip, child, str(child.relative_to(ROOT)).replace("\\", "/"))
    reports = patterns[3]
    if reports.exists():
        for child in reports.iterdir():
            if snapshot_suffix in child.name:
                add_tree_to_zip(output_zip, child, str(child.parent.relative_to(ROOT)).replace("\\", "/"))


def bundle_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(ROOT).as_posix()
        stat = path.stat()
        digest.update(rel.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", default="worker00")
    parser.add_argument("--area-count", type=int, required=True)
    parser.add_argument("--area-offset", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--snapshot-suffix", default="fix1_remote")
    parser.add_argument(
        "--scenario-suite",
        choices=["legacy", "v1", "pf_surrogate_v2_min", "pf_surrogate_v2_core", "pf_surrogate_v2_adaptive", "pf_surrogate_v2", "pf_surrogate_v2_full"],
        default="pf_surrogate_v2",
    )
    parser.add_argument("--pf-mode", choices=["auto", "peak", "full48"], default="auto")
    parser.add_argument("--pf-detail-mode", choices=["none", "critical", "sampled", "all"], default="critical")
    parser.add_argument("--run-opf-proxy-labels", action="store_true")
    parser.add_argument("--opf-proxy-scenario-filter", choices=["stress_or_non_safe", "stress_only", "mixed_safe_near_violation", "all"], default="stress_or_non_safe")
    parser.add_argument("--opf-proxy-binary-iterations", type=int, default=8)
    parser.add_argument("--solver-resolution-minutes", type=int, default=30)
    parser.add_argument("--skip-visuals", action="store_true", default=True)
    parser.add_argument("--no-skip-visuals", dest="skip_visuals", action="store_false")
    parser.add_argument("--source-vm-pu", default=None)
    parser.add_argument("--output-zip", default=None)
    parser.add_argument("--checkpoint-upload-dir", default=None)
    parser.add_argument("--checkpoint-zip-after-batch", action="store_true")
    parser.add_argument("--hf-upload-after-batch", action="store_true")
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--hf-repo-type", default="dataset")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--hf-path-prefix", default="lv_twin_checkpoints")
    parser.add_argument("--hf-upload-max-attempts", type=int, default=5)
    parser.add_argument("--stop-on-hf-upload-error", action="store_true")
    parser.add_argument("--batch-allow-hard-count", type=int, default=0)
    parser.add_argument("--batch-stop-max-pf-failure-rate", type=float, default=0.15)
    parser.add_argument("--batch-stop-max-production-mid-violation-rate", type=float, default=0.10)
    parser.add_argument("--batch-stop-max-production-base-invalid-rate", type=float, default=0.08)
    parser.add_argument("--batch-stop-max-density-hard-rate", type=float, default=0.05)
    parser.add_argument("--batch-stop-min-gnn-valid-rate", type=float, default=0.70)
    return parser.parse_args()


def main() -> int:
    bootstrapped_package_dirs = bootstrap_local_package_dirs()
    args = parse_args()
    if not RUNNER.exists():
        raise FileNotFoundError(f"Runner not found: {RUNNER}")
    suffix = f"{args.snapshot_suffix}_{args.worker_id}"
    output_zip = Path(args.output_zip) if args.output_zip else ROOT / f"distributed_output_{suffix}.zip"
    current_bundle_hash = bundle_hash()
    manifest = {
        "generated_at_utc": now_utc(),
        "worker_id": args.worker_id,
        "area_count": args.area_count,
        "area_offset": args.area_offset,
        "batch_size": args.batch_size,
        "snapshot_suffix": suffix,
        "shard_id": args.worker_id,
        "bundle_hash": current_bundle_hash,
        "scenario_suite": args.scenario_suite,
        "pf_mode": args.pf_mode,
        "pf_detail_mode": args.pf_detail_mode,
        "run_opf_proxy_labels": bool(args.run_opf_proxy_labels),
        "opf_proxy_scenario_filter": args.opf_proxy_scenario_filter,
        "opf_proxy_binary_iterations": int(args.opf_proxy_binary_iterations),
        "root": str(ROOT),
        "pythonpath_bootstrap": bootstrapped_package_dirs,
        "platform": {
            "cwd": os.getcwd(),
            "python": sys.version,
            "kaggle": Path("/kaggle").exists(),
            "colab": Path("/content").exists(),
        },
    }
    (ROOT / "remote_worker_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        str(RUNNER),
        "--area-count",
        str(args.area_count),
        "--area-offset",
        str(args.area_offset),
        "--batch-size",
        str(args.batch_size),
        "--use-simbench-profiles",
        "--resume",
        "--snapshot-suffix",
        suffix,
        "--worker-id",
        args.worker_id,
        "--shard-id",
        args.worker_id,
        "--bundle-hash",
        current_bundle_hash,
        "--scenario-suite",
        args.scenario_suite,
        "--pf-mode",
        args.pf_mode,
        "--pf-detail-mode",
        args.pf_detail_mode,
        "--solver-resolution-minutes",
        str(args.solver_resolution_minutes),
        "--batch-stop-max-pf-failure-rate",
        str(args.batch_stop_max_pf_failure_rate),
        "--batch-allow-hard-count",
        str(args.batch_allow_hard_count),
        "--batch-stop-max-production-mid-violation-rate",
        str(args.batch_stop_max_production_mid_violation_rate),
        "--batch-stop-max-production-base-invalid-rate",
        str(args.batch_stop_max_production_base_invalid_rate),
        "--batch-stop-max-density-hard-rate",
        str(args.batch_stop_max_density_hard_rate),
        "--batch-stop-min-gnn-valid-rate",
        str(args.batch_stop_min_gnn_valid_rate),
    ]
    if args.checkpoint_zip_after_batch:
        cmd.append("--checkpoint-zip-after-batch")
    if args.run_opf_proxy_labels:
        cmd.extend(
            [
                "--run-opf-proxy-labels",
                "--opf-proxy-scenario-filter",
                args.opf_proxy_scenario_filter,
                "--opf-proxy-binary-iterations",
                str(args.opf_proxy_binary_iterations),
            ]
        )
    if args.checkpoint_upload_dir:
        cmd.extend(["--checkpoint-upload-dir", str(args.checkpoint_upload_dir)])
    if args.hf_upload_after_batch:
        cmd.append("--hf-upload-after-batch")
    if args.hf_repo_id:
        cmd.extend(["--hf-repo-id", str(args.hf_repo_id)])
    if args.hf_repo_type:
        cmd.extend(["--hf-repo-type", str(args.hf_repo_type)])
    if args.hf_token_env:
        cmd.extend(["--hf-token-env", str(args.hf_token_env)])
    if args.hf_path_prefix:
        cmd.extend(["--hf-path-prefix", str(args.hf_path_prefix)])
    if args.hf_upload_max_attempts:
        cmd.extend(["--hf-upload-max-attempts", str(args.hf_upload_max_attempts)])
    if args.stop_on_hf_upload_error:
        cmd.append("--stop-on-hf-upload-error")
    if args.skip_visuals:
        cmd.append("--skip-visuals")
    if args.source_vm_pu is not None:
        cmd.extend(["--source-vm-pu", str(args.source_vm_pu)])

    log("running: " + " ".join(cmd))
    env = dict(os.environ)
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    log(f"runner exit code: {result.returncode}")
    log(f"creating output zip: {output_zip}")
    make_output_zip(suffix, output_zip)
    if output_zip.exists():
        log(f"output zip size MB: {output_zip.stat().st_size / 1024 / 1024:.1f}")
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
