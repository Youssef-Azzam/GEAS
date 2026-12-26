#!/usr/bin/env python3
"""End-to-end decision-latency benchmark for the SEGAN revision.

Standalone, read-only with respect to the repository: nothing under the repository source tree,
``extra/`` or the paper folder is edited.  Only these files are written:

* ``revision_outputs/latency_benchmark_raw.csv``     (per-run raw timings)
* ``revision_outputs/latency_benchmark_meta.json``   (host + run metadata)
* ``LATENCY_BENCHMARK_RESULTS.md``                   (summary tables)

Inputs
------
Sample 48-step scenarios are read from the local Hugging Face archive
``hf_audit/GEAS_Database/Compressed/00_scenarios/zip-040/**/*.tar.zst``.  Only six small
parquet members (scenario manifest / scenarios / injection time series and the
electrical nodes / edges / topology candidates) are extracted into a temporary
directory that is removed on exit.  No ``.pt`` tensors are used: the Path 1
feature tensors are built at run time by the repository's own
``FeatureBuilder`` from a ``GridSnapshot`` constructed with the repository's own
``snapshot_store._snapshot_from_sequence_row`` (the zip-040 recovery sequences have
no tensors in the ``extra/runs/.../cache/sequences`` cache).

Timed paths (``time.perf_counter()``; 3 discarded warm-up executions per path)
-----------------------------------------------------------------------------
* Path 1a  Surrogate + advisory pipeline, model resident (registry/adapter cached).
* Path 1b  Same pipeline exactly as ``AdvisoryService.evaluate`` ships today
           (registry re-validation + checkpoint reload on every request).
* Path 2   Full 48-step pandapower AC-PF (``_run_single_pf`` x 48).
* Path 3   48-step radial branch-flow SOCP repair
           (``solve_all48_radial_branch_flow_socp``) -- skipped, with an explicit
           message, if cvxpy / clarabel / scs / pandapower / geopandas are missing.

Usage
-----
    python reproducibility/run_latency_benchmark.py --smoke
    python reproducibility/run_latency_benchmark.py                 # full run (n-runs=50, n-socp-runs=10)
"""

from __future__ import annotations

import argparse
import atexit
import csv
import ctypes
import datetime as dt
import gc
import importlib
import importlib.metadata as importlib_metadata
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.dont_write_bytecode = True  # never create __pycache__ inside the repository

ROOT = Path(__file__).resolve().parents[1]
GEAS_ROOT = ROOT
BUNDLE_ROOT = Path(os.environ.get("GEAS_REPRO_BUNDLE_DIR") or (ROOT / "extra")).expanduser().resolve()
ARCHIVE_GLOB_ROOT = Path(
    os.environ.get("GEAS_ARCHIVE_DIR") or (ROOT / "hf_audit" / "GEAS_Database" / "Compressed" / "00_scenarios" / "zip-040")
).expanduser().resolve()
REGISTRY_DIR = GEAS_ROOT / "outputs" / "advisory" / "model_registry"
CHECKPOINT_PATH = REGISTRY_DIR / "edge_temporal_pfnet_20260604_provisional" / "edge_temporal_pfnet_best.pt"
OVERLAY_MANIFEST = BUNDLE_ROOT / "final_twin_opf_overlay_manifest.json"
DEFAULT_OUT_DIR = Path(os.environ.get("GEAS_REVISION_OUTPUTS_DIR") or (ROOT / "revision_outputs")).expanduser().resolve()
DEFAULT_RESULTS_MD = ROOT / "LATENCY_BENCHMARK_RESULTS.md"
SCRIPT_VERSION = "1.0"

NEEDED_MEMBERS = {
    # (kind, basename) -> destination sub-directory in the temp folder
    ("scenario_factory", "scenario_manifest.parquet"): "scenario",
    ("scenario_factory", "scenarios.parquet"): "scenario",
    ("scenario_factory", "injection_timeseries.parquet"): "scenario",
    ("topology", "electrical_nodes.parquet"): "topology",
    ("topology", "electrical_edges.parquet"): "topology",
    ("topology", "topology_candidates.parquet"): "topology",
}

RAW_FIELDS = [
    "run_mode", "timestamp_utc", "path", "variant", "phase", "run_index", "scenario_short_id",
    "area_id", "n_nodes", "n_edges", "status", "total_ms",
    "stage_intake_snapshot_load_ms", "stage_intake_feature_build_ms", "stage_registry_resolve_ms",
    "stage_model_inference_ms", "stage_model_forward_only_ms", "stage_checkpoint_load_ms",
    "stage_gates_policy_ms", "stage_fallback_ms", "stage_audit_ms", "stage_other_ms",
    "service_reported_latency_ms", "verdict", "fallback_triggered", "gate_uq", "gate_ood",
    "gate_physics", "n_steps", "n_converged", "solver_name", "solver_status", "solver_runtime_s",
    "error",
]

TEMP_DIRS: list[Path] = []
REGISTRY_USED: Path = REGISTRY_DIR  # replaced by the temp registry copy in main()
REGISTRY_NOTES: list[str] = []


def log(message: str) -> None:
    print(f"[latency_benchmark] {message}", flush=True)


def cleanup_temp() -> None:
    while TEMP_DIRS:
        path = TEMP_DIRS.pop()
        shutil.rmtree(path, ignore_errors=True)


atexit.register(cleanup_temp)


# --------------------------------------------------------------------------------------
# Statistics / formatting helpers
# --------------------------------------------------------------------------------------
def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default)."""
    n = len(sorted_values)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_values[0]
    pos = (n - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def summarize(values: list[float]) -> dict[str, float]:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    n = len(clean)
    if n == 0:
        return {"n": 0}
    mean = sum(clean) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in clean) / (n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "p50": percentile(clean, 50),
        "p95": percentile(clean, 95),
        "p99": percentile(clean, 99),
        "mean": mean,
        "std": std,
        "min": clean[0],
        "max": clean[-1],
    }


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return "-"
    return f"{value:,.{digits}f}"


def stats_row(label: str, stats: dict[str, float], digits: int = 2) -> str:
    if not stats or stats.get("n", 0) == 0:
        return f"| {label} | 0 | - | - | - | - | - | - | - |"
    return (
        f"| {label} | {int(stats['n'])} | {fmt(stats['p50'], digits)} | {fmt(stats['p95'], digits)} | "
        f"{fmt(stats['p99'], digits)} | {fmt(stats['mean'], digits)} | {fmt(stats['std'], digits)} | "
        f"{fmt(stats['min'], digits)} | {fmt(stats['max'], digits)} |"
    )


STATS_HEADER = (
    "| Measurement | n | p50 | p95 | p99 | mean | std | min | max |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
)


# --------------------------------------------------------------------------------------
# Host / environment capture
# --------------------------------------------------------------------------------------
def _run_cmd(cmd: list[str], timeout: float = 20.0) -> str:
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return completed.stdout or ""
    except Exception:
        return ""


def _cpu_model() -> str:
    if sys.platform.startswith("win"):
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if value:
                    return " ".join(str(value).split())
        except Exception:
            pass
    elif sys.platform == "darwin":
        out = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if out:
            return out
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _physical_cores() -> int | None:
    if sys.platform.startswith("win"):
        out = _run_cmd(["wmic", "cpu", "get", "NumberOfCores", "/value"])
        values = [int(line.split("=", 1)[1]) for line in out.splitlines() if line.strip().startswith("NumberOfCores=") and line.split("=", 1)[1].strip().isdigit()]
        if values:
            return sum(values)
        out = _run_cmd(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"])
        if out.strip().isdigit():
            return int(out.strip())
    elif sys.platform == "darwin":
        out = _run_cmd(["sysctl", "-n", "hw.physicalcpu"]).strip()
        if out.isdigit():
            return int(out)
    else:
        out = _run_cmd(["lscpu", "-p=Core,Socket"])
        pairs = {tuple(line.split(",")) for line in out.splitlines() if line and not line.startswith("#")}
        if pairs:
            return len(pairs)
    return None


def _total_ram_gb() -> float | None:
    try:
        if sys.platform.startswith("win"):
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
            return round(status.ullTotalPhys / (1024 ** 3), 2)
        if sys.platform == "darwin":
            out = _run_cmd(["sysctl", "-n", "hw.memsize"]).strip()
            return round(int(out) / (1024 ** 3), 2) if out.isdigit() else None
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024 ** 2), 2)
    except Exception:
        return None
    return None


def _pkg_version(*dist_names: str) -> str:
    for name in dist_names:
        try:
            return importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return "not installed"


def capture_host(args: argparse.Namespace, n_runs: int, n_socp_runs: int, n_scenarios: int) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "physical_cores": _physical_cores(),
        "logical_cores": os.cpu_count(),
        "total_ram_gb": _total_ram_gb(),
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "perf_counter_resolution_s": time.get_clock_info("perf_counter").resolution,
        "device": "cpu",
        "packages": {
            "torch": _pkg_version("torch"),
            "numpy": _pkg_version("numpy"),
            "pandas": _pkg_version("pandas"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "scipy": _pkg_version("scipy"),
            "pandapower": _pkg_version("pandapower"),
            "cvxpy": _pkg_version("cvxpy"),
            "clarabel": _pkg_version("clarabel"),
            "scs": _pkg_version("scs"),
            "geopandas": _pkg_version("geopandas"),
            "pydantic": _pkg_version("pydantic"),
            "pyarrow": _pkg_version("pyarrow"),
        },
        "n_scenarios": n_scenarios,
        "n_timed_runs_path1_path2": n_runs,
        "n_timed_runs_path3": n_socp_runs,
        "warmup_runs_path1_path2": args.warmup,
        "warmup_runs_path3": args.socp_warmup,
        "seed": args.seed,
        "run_mode": "smoke" if args.smoke else "full",
        "script_version": SCRIPT_VERSION,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command_line": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
    }
    try:
        import torch  # noqa: WPS433

        info["torch_num_threads"] = int(torch.get_num_threads())
        info["torch_num_interop_threads"] = int(torch.get_num_interop_threads())
        info["torch_version_runtime"] = str(torch.__version__)
    except Exception as exc:  # pragma: no cover - torch is required for Path 1
        info["torch_num_threads"] = None
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info


# --------------------------------------------------------------------------------------
# Input extraction (temp dir, minimal members, cleaned on exit)
# --------------------------------------------------------------------------------------
def find_archive() -> Path:
    candidates = sorted(ARCHIVE_GLOB_ROOT.rglob("*.tar.zst"))
    if not candidates:
        raise FileNotFoundError(f"zip-040 archive not found under {ARCHIVE_GLOB_ROOT}")
    return candidates[0]


def _open_tar_zst(path: Path) -> tarfile.TarFile:
    try:
        return tarfile.open(path, "r:zst")  # Python >= 3.14
    except Exception as first_error:
        try:
            import zstandard  # type: ignore

            reader = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
            return tarfile.open(fileobj=reader, mode="r|")
        except Exception as second_error:
            raise RuntimeError(
                "cannot read .tar.zst (need Python >= 3.14 or the 'zstandard' package): "
                f"{type(first_error).__name__}: {first_error}; {type(second_error).__name__}: {second_error}"
            ) from second_error


def extract_inputs(archive: Path) -> tuple[Path, Path, Path, list[str]]:
    """Extract only the six needed parquet members. Returns (tmp, scenario_root, topology_root, members)."""
    tmp = Path(tempfile.mkdtemp(prefix="latbench_zip040_"))
    TEMP_DIRS.append(tmp)
    scenario_root = tmp / "scenario"
    topology_root = tmp / "topology"
    scenario_root.mkdir()
    topology_root.mkdir()
    found: dict[tuple[str, str], str] = {}
    extracted: list[str] = []
    with _open_tar_zst(archive) as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = member.name.replace("\\", "/").split("/")
            if len(parts) < 2 or not member.name.endswith(".parquet"):
                continue
            basename = parts[-1]
            # parent directory chain must be the scenario-factory or topology snapshot, never a partial/derived file
            if "scenario_factory" in parts[:-1]:
                kind = "scenario_factory"
            elif "topology" in parts[:-1]:
                kind = "topology"
            else:
                continue
            key = (kind, basename)
            if key not in NEEDED_MEMBERS or key in found:
                continue
            handle = tf.extractfile(member)
            if handle is None:
                continue
            dest = (scenario_root if NEEDED_MEMBERS[key] == "scenario" else topology_root) / basename
            with open(dest, "wb") as out:
                shutil.copyfileobj(handle, out)
            found[key] = member.name
            extracted.append(member.name)
            if len(found) == len(NEEDED_MEMBERS):
                break
    missing = sorted(set(NEEDED_MEMBERS) - set(found))
    if missing:
        raise FileNotFoundError(f"archive is missing required members: {missing}")
    return tmp, scenario_root, topology_root, extracted


# --------------------------------------------------------------------------------------
# Scenario contexts
# --------------------------------------------------------------------------------------
@dataclass
class ScenarioCtx:
    scenario_id: str
    short_id: str
    area_id: str
    family: str
    manifest_row: Any
    area_nodes: Any
    area_edges: Any
    injections: Any
    step_groups: list = field(default_factory=list)
    transformer_kva: float = 630.0
    n_nodes: int = 0
    n_edges: int = 0
    snapshot: Any = None
    proposal: Any = None
    ev_peak_kw: float = 0.0
    ev_energy_kwh: float = 0.0


def _short_id(scenario_id: str, area_id: str, family: str) -> str:
    area = str(area_id).split(":")[-1]
    return f"{area}::{family}"


def select_scenario_ids(manifest: Any, scenarios: Any, injections: Any, n: int, seed: int) -> list[str]:
    import numpy as np
    import pandas as pd

    merged = manifest.merge(
        scenarios[[c for c in ("scenario_id", "total_ev_energy_kwh", "total_ev_peak_kw") if c in scenarios.columns]],
        on="scenario_id", how="left",
    )
    forced = merged.get("force_classification_infeasible", pd.Series(False, index=merged.index)).fillna(False).astype(bool)
    has_ev = pd.to_numeric(merged.get("total_ev_energy_kwh", 0.0), errors="coerce").fillna(0.0) > 0.0
    steps = injections.groupby("scenario_id")["time_index"].nunique()
    complete = merged["scenario_id"].map(steps).fillna(0).astype(int).eq(48)
    eligible = merged[(~forced) & has_ev & complete].copy()
    if eligible.empty:
        raise RuntimeError("no eligible 48-step scenarios with EV energy in the archive")
    if "eligible_for_opf_proxy" in eligible.columns:
        opf_ok = eligible["eligible_for_opf_proxy"].fillna(False).astype(bool)
        if bool(opf_ok.any()):
            eligible = eligible[opf_ok].copy()
    rng = np.random.default_rng(seed)
    by_area: dict[str, list[str]] = {}
    for area_id, group in eligible.sort_values(["secondary_area_id", "scenario_id"]).groupby("secondary_area_id", sort=True):
        ids = group["scenario_id"].astype(str).tolist()
        by_area[str(area_id)] = [ids[i] for i in rng.permutation(len(ids))]
    areas = list(by_area)
    area_order = [areas[i] for i in rng.permutation(len(areas))]
    chosen: list[str] = []
    round_index = 0
    while len(chosen) < n and any(len(by_area[a]) > round_index for a in area_order):
        for area_id in area_order:
            if len(chosen) >= n:
                break
            if len(by_area[area_id]) > round_index:
                chosen.append(by_area[area_id][round_index])
        round_index += 1
    return chosen


def build_scenario_contexts(scenario_root: Path, topology_root: Path, n_scenarios: int, seed: int) -> list[ScenarioCtx]:
    import pandas as pd

    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    scenarios = pd.read_parquet(scenario_root / "scenarios.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")
    candidate_by_area = candidates.set_index("secondary_area_id").to_dict("index")
    nodes_by_area = {str(a): g.copy() for a, g in nodes.groupby("secondary_area_id", sort=False)}
    edges_by_area = {str(a): g.copy() for a, g in edges.groupby("secondary_area_id", sort=False)}
    ids = select_scenario_ids(manifest, scenarios, injections, n_scenarios, seed)
    if len(ids) < n_scenarios:
        log(f"WARNING: only {len(ids)} eligible scenarios available (requested {n_scenarios})")
    ctxs: list[ScenarioCtx] = []
    manifest_by_id = manifest.set_index("scenario_id", drop=False)
    for scenario_id in ids:
        row = manifest_by_id.loc[scenario_id].copy()
        row["source_root_id"] = "zip-040"
        area_id = str(row["secondary_area_id"])
        family = str(row.get("scenario_family", ""))
        inj = injections[injections["scenario_id"].astype(str).eq(scenario_id)].copy()
        try:
            kva = float(candidate_by_area.get(area_id, {}).get("onan_kva_total"))
            if not math.isfinite(kva) or kva <= 0:
                kva = 630.0
        except (TypeError, ValueError):
            kva = 630.0
        a_nodes = nodes_by_area.get(area_id)
        a_edges = edges_by_area.get(area_id)
        if a_nodes is None or a_edges is None or a_nodes.empty or a_edges.empty:
            raise RuntimeError(f"topology missing for area {area_id}")
        ctxs.append(
            ScenarioCtx(
                scenario_id=scenario_id,
                short_id=_short_id(scenario_id, area_id, family),
                area_id=area_id,
                family=family,
                manifest_row=row,
                area_nodes=a_nodes,
                area_edges=a_edges,
                injections=inj,
                step_groups=[(int(t), g) for t, g in inj.groupby("time_index", sort=True)],
                transformer_kva=kva,
                n_nodes=int(len(a_nodes)),
                n_edges=int(len(a_edges)),
            )
        )
    return ctxs


# --------------------------------------------------------------------------------------
# Path 1 : surrogate + advisory pipeline
# --------------------------------------------------------------------------------------
class StageClock:
    def __init__(self) -> None:
        self.acc: dict[str, float] = {}
        self.depth: dict[str, int] = {}

    def reset(self) -> None:
        self.acc = {}
        self.depth = {}


def _timed(fn: Callable[..., Any], clock: StageClock, stage: str) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        outer = clock.depth.get(stage, 0) == 0
        clock.depth[stage] = clock.depth.get(stage, 0) + 1
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            clock.depth[stage] -= 1
            if outer:
                clock.acc[stage] = clock.acc.get(stage, 0.0) + elapsed

    wrapper.__wrapped_timer__ = True  # type: ignore[attr-defined]
    return wrapper


def _import_advisory():
    sys.path.insert(0, str(GEAS_ROOT))
    from implementation_root.advisory_service import snapshot_store as ss
    from implementation_root.advisory_service.audit_log import AuditLogger
    from implementation_root.advisory_service.config import AdvisorySettings
    from implementation_root.advisory_service.model_registry import ModelRegistry
    from implementation_root.advisory_service.schemas import ProposalRequest, ScheduleStep
    from implementation_root.advisory_service.service import AdvisoryService
    from implementation_root.advisory_service.surrogate_adapters import TemporalCheckpointAdapter

    return {
        "ss": ss, "AuditLogger": AuditLogger, "AdvisorySettings": AdvisorySettings, "ModelRegistry": ModelRegistry,
        "ProposalRequest": ProposalRequest, "ScheduleStep": ScheduleStep, "AdvisoryService": AdvisoryService,
        "TemporalCheckpointAdapter": TemporalCheckpointAdapter,
    }


def build_snapshots_and_proposals(adv: dict[str, Any], ctxs: list[ScenarioCtx], scenario_root: Path, topology_root: Path) -> None:
    ss = adv["ss"]
    manifest_dict = {"dataset_name": "zip-040_recovery_eb48rec026_batch_0"}
    for ctx in ctxs:
        row = {
            "secondary_area_id": ctx.area_id,
            "scenario_id": ctx.scenario_id,
            "scenario_root_path": str(scenario_root),
            "topology_root_path": str(topology_root),
            "sequence_id": ctx.short_id,
            "scenario_family": ctx.family,
        }
        snapshot = ss._snapshot_from_sequence_row(row, manifest_dict, scenario_root.parent)
        ev_profile = [float(v) for v in snapshot.existing_ev_kw_by_step]
        # The scenario's EV demand is submitted as the *proposal*; the snapshot keeps base load only
        # (otherwise the same EV energy would be counted twice).
        snapshot = snapshot.model_copy(update={"existing_ev_kw_by_step": [0.0] * 48})
        ctx.snapshot = snapshot
        ctx.ev_peak_kw = max(ev_profile) if ev_profile else 0.0
        ctx.ev_energy_kwh = sum(ev_profile) * 0.5
        ctx.proposal = adv["ProposalRequest"](
            proposal_id=f"latbench-{ctx.short_id}",
            client_id="latency-benchmark",
            area_id=ctx.area_id,
            snapshot_id=snapshot.snapshot_id,
            submitted_schedule=[adv["ScheduleStep"](step=i, ev_kw=max(ev_profile[i], 0.0)) for i in range(48)],
            requested_energy_kwh=ctx.ev_energy_kwh,
            metadata={"scenario_id": ctx.scenario_id, "origin": "run_latency_benchmark"},
        )


def _sha256_hex(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def prepare_registry(tmp: Path) -> tuple[Path, list[str]]:
    """Copy the provisional model registry into the temp folder (the repository copy is never touched).

    The model manifest pins SHA-256 hashes of ``calibration.json`` / ``ood_support.json`` that were
    computed on CRLF (Windows) versions of those files, while the files in this checkout have LF line
    endings, so ``ModelRegistry`` marks the checkpoint ``checkpoint_failed`` (``*_hash_mismatch``) and
    the surrogate would never run.  If, and only if, converting a file to CRLF reproduces the pinned hash,
    the temp copy is written with CRLF endings.  The bytes are otherwise identical.
    """
    src_dir = REGISTRY_DIR / "edge_temporal_pfnet_20260604_provisional"
    dest_root = tmp / "model_registry"
    dest_dir = dest_root / src_dir.name
    dest_dir.mkdir(parents=True)
    shutil.copy2(REGISTRY_DIR / "active_model_manifest.json", dest_root / "active_model_manifest.json")
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dest_dir / item.name)
    manifest = json.loads((src_dir / "model_manifest.json").read_text(encoding="utf-8"))
    notes: list[str] = []
    for hash_key, file_name in (("calibration_hash", "calibration.json"), ("ood_support_hash", "ood_support.json")):
        expected = str(manifest[hash_key]).split(":")[-1].lower()
        data = (src_dir / file_name).read_bytes()
        if _sha256_hex(data) == expected:
            notes.append(f"{file_name}: pinned SHA-256 matches the repository file as-is")
            continue
        crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if _sha256_hex(crlf) == expected:
            (dest_dir / file_name).write_bytes(crlf)
            notes.append(f"{file_name}: pinned SHA-256 only matches with CRLF line endings; temp copy written with CRLF (repository file has LF)")
        else:
            notes.append(f"{file_name}: pinned SHA-256 does NOT match even after CRLF normalisation (model will be marked checkpoint_failed)")
    return dest_root, notes


def make_service(adv: dict[str, Any], ctxs: list[ScenarioCtx], audit_path: Path, warm: bool, clock: StageClock) -> Any:
    store = adv["ss"].SnapshotStore({(c.snapshot.snapshot_id, c.snapshot.area_id): c.snapshot for c in ctxs})
    registry = adv["ModelRegistry"](REGISTRY_USED)
    status = registry.active_manifest()
    if status.model_status not in {"checkpoint_provisional", "checkpoint_approved"}:
        raise RuntimeError(
            f"checkpoint is not runnable (status={status.model_status}, errors={status.validation_errors}); "
            "refusing to benchmark the model-failure fallback path"
        )
    settings = adv["AdvisorySettings"](
        runtime_mode="checkpoint",
        model_registry_dir=REGISTRY_USED,
        opf_overlay_manifest_path=OVERLAY_MANIFEST,
        audit_log_path=audit_path,
        fallback_output_root=audit_path.parent / "fallback_jobs",
    )
    service = adv["AdvisoryService"](
        settings=settings,
        snapshot_store=store,
        model_registry=registry,
        audit_logger=adv["AuditLogger"](audit_path),
    )
    if warm:
        cached_adapter = registry.adapter()
        cached_manifest = registry.active_manifest()
        cached_adapter._load_model()  # model resident in memory before any timed request
        registry.adapter = lambda: cached_adapter  # type: ignore[method-assign]
        registry.active_manifest = lambda: cached_manifest  # type: ignore[method-assign]
    # instance-level timers
    registry.adapter = _timed(registry.adapter, clock, "registry")  # type: ignore[method-assign]
    registry.active_manifest = _timed(registry.active_manifest, clock, "registry")  # type: ignore[method-assign]
    service.snapshot_store.load = _timed(service.snapshot_store.load, clock, "snapshot_load")  # type: ignore[method-assign]
    service.feature_builder.build = _timed(service.feature_builder.build, clock, "feature_build")  # type: ignore[method-assign]
    for gate_name in ("uq_gate", "ood_gate", "physics_gate"):
        gate = getattr(service, gate_name)
        gate.evaluate = _timed(gate.evaluate, clock, "gates_policy")
    service.policy_engine.decide = _timed(service.policy_engine.decide, clock, "gates_policy")  # type: ignore[method-assign]
    service.counter_offer_engine.build = _timed(service.counter_offer_engine.build, clock, "gates_policy")  # type: ignore[method-assign]
    service.fallback_engine.evaluate = _timed(service.fallback_engine.evaluate, clock, "fallback")  # type: ignore[method-assign]
    service.fallback_jobs.submit = _timed(service.fallback_jobs.submit, clock, "fallback")  # type: ignore[method-assign]
    service.audit_logger.record = _timed(service.audit_logger.record, clock, "audit")  # type: ignore[method-assign]
    return service


def run_path1(adv: dict[str, Any], ctxs: list[ScenarioCtx], args: argparse.Namespace, n_runs: int, tmp: Path, writer: "RawWriter") -> dict[str, Any]:
    clock = StageClock()
    cls = adv["TemporalCheckpointAdapter"]
    originals = {"predict": cls.predict, "_load_model": cls._load_model}
    cls.predict = _timed(originals["predict"], clock, "model_inference")
    timed_load = _timed(originals["_load_model"], clock, "checkpoint_load")

    def load_and_instrument(self: Any, *a: Any, **k: Any) -> Any:
        result = timed_load(self, *a, **k)
        model = result[0]
        # EdgeTemporalPFNet(...) is a factory returning an nn.Module instance, so its forward is timed per instance.
        if not getattr(model.forward, "__wrapped_timer__", False):
            model.forward = _timed(model.forward, clock, "model_forward_only")
        return result

    cls._load_model = load_and_instrument
    results: dict[str, Any] = {}
    try:
        for variant, warm in (("1a_warm_model_resident", True), ("1b_service_as_shipped", False)):
            audit_path = tmp / f"audit_sink_{variant}.jsonl"
            service = make_service(adv, ctxs, audit_path, warm, clock)
            records: list[dict[str, Any]] = []
            total_runs = args.warmup + n_runs
            log(f"Path {variant}: {args.warmup} warm-up + {n_runs} timed runs over {len(ctxs)} scenarios")
            for k in range(total_runs):
                phase = "warmup" if k < args.warmup else "timed"
                idx = k if phase == "warmup" else k - args.warmup
                ctx = ctxs[idx % len(ctxs)]
                clock.reset()
                gc.collect()
                row = _base_row(args, "1", variant, phase, idx, ctx)
                start = time.perf_counter()
                try:
                    response = service.evaluate(ctx.proposal)
                    total = time.perf_counter() - start
                except Exception as exc:  # noqa: BLE001
                    row.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                    records.append(row)
                    writer.write(row)
                    continue
                acc = clock.acc
                if acc.get("model_forward_only", 0.0) <= 0.0:
                    row.update({"status": "error", "error": "model forward did not execute (service fell back to the model-failure path)"})
                    records.append(row)
                    writer.write(row)
                    continue
                total_ms = total * 1000.0
                intake = acc.get("snapshot_load", 0.0) + acc.get("feature_build", 0.0)
                accounted = (
                    intake + acc.get("registry", 0.0) + acc.get("model_inference", 0.0) + acc.get("gates_policy", 0.0)
                    + acc.get("fallback", 0.0) + acc.get("audit", 0.0)
                )
                row.update(
                    {
                        "status": "ok",
                        "total_ms": total_ms,
                        "stage_intake_snapshot_load_ms": acc.get("snapshot_load", 0.0) * 1000.0,
                        "stage_intake_feature_build_ms": acc.get("feature_build", 0.0) * 1000.0,
                        "stage_registry_resolve_ms": acc.get("registry", 0.0) * 1000.0,
                        "stage_model_inference_ms": acc.get("model_inference", 0.0) * 1000.0,
                        "stage_model_forward_only_ms": acc.get("model_forward_only", 0.0) * 1000.0,
                        "stage_checkpoint_load_ms": acc.get("checkpoint_load", 0.0) * 1000.0,
                        "stage_gates_policy_ms": acc.get("gates_policy", 0.0) * 1000.0,
                        "stage_fallback_ms": acc.get("fallback", 0.0) * 1000.0,
                        "stage_audit_ms": acc.get("audit", 0.0) * 1000.0,
                        "stage_other_ms": max(total - accounted, 0.0) * 1000.0,
                        "service_reported_latency_ms": response.latency_ms,
                        "verdict": response.verdict,
                        "fallback_triggered": bool(acc.get("fallback", 0.0) > 0.0),
                        "gate_uq": response.gates.uq.status,
                        "gate_ood": response.gates.ood.status,
                        "gate_physics": response.gates.physics.status,
                        "n_steps": 48,
                    }
                )
                records.append(row)
                writer.write(row)
            results[variant] = records
            audit_lines = sum(1 for _ in open(audit_path, "r", encoding="utf-8")) if audit_path.exists() else 0
            log(f"Path {variant}: audit sink recorded {audit_lines} records (temp file, removed on exit)")
    finally:
        cls.predict = originals["predict"]
        cls._load_model = originals["_load_model"]
    return results


def measure_cold_start(adv: dict[str, Any], reps: int = 5) -> dict[str, list[float]]:
    """One-time costs: registry validation (sha256 of artifacts) and checkpoint load (torch.load + state dict)."""
    registry = adv["ModelRegistry"](REGISTRY_USED)
    manifest_ms: list[float] = []
    load_ms: list[float] = []
    for _ in range(reps):
        gc.collect()
        start = time.perf_counter()
        registry.active_manifest()
        manifest_ms.append((time.perf_counter() - start) * 1000.0)
    for _ in range(reps):
        adapter = registry.adapter()
        gc.collect()
        start = time.perf_counter()
        adapter._load_model()
        load_ms.append((time.perf_counter() - start) * 1000.0)
    return {"registry_manifest_validation_ms": manifest_ms, "checkpoint_load_ms": load_ms}


# --------------------------------------------------------------------------------------
# Path 2 / Path 3
# --------------------------------------------------------------------------------------
def probe_solver_dependencies() -> dict[str, Any]:
    """Return which dependencies are available; never raises."""
    report: dict[str, Any] = {"pf_ready": False, "socp_ready": False, "pf_missing": [], "socp_missing": [], "messages": []}
    # --- pandapower + geopandas (needed to import the PF/OPF solver modules)
    try:
        import pandapower  # noqa: F401
    except Exception as exc:
        report["pf_missing"].append("pandapower")
        report["messages"].append(f"pandapower import failed: {type(exc).__name__}: {exc}")
    sys.path.insert(0, str(GEAS_ROOT))
    pf_module = None
    try:
        pf_module = importlib.import_module("implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels")
    except Exception as exc:
        missing_name = getattr(exc, "name", None) or type(exc).__name__
        report["pf_missing"].append(str(missing_name))
        report["messages"].append(f"PF solver module import failed: {type(exc).__name__}: {exc}")
    report["pf_missing"] = sorted(set(report["pf_missing"]))
    report["pf_ready"] = pf_module is not None and not report["pf_missing"]
    report["pf_module"] = pf_module if report["pf_ready"] else None
    # --- cvxpy / clarabel / scs
    socp_missing: list[str] = []
    installed: list[str] = []
    try:
        import cvxpy as cp  # noqa: F401

        installed = list(cp.installed_solvers())
    except Exception as exc:
        socp_missing.append("cvxpy")
        report["messages"].append(f"cvxpy import failed: {type(exc).__name__}: {exc}")
    for module_name, solver_name in (("clarabel", "CLARABEL"), ("scs", "SCS")):
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            socp_missing.append(module_name)
            report["messages"].append(f"{module_name} import failed: {type(exc).__name__}: {exc}")
        else:
            if installed and solver_name not in installed:
                socp_missing.append(f"{module_name} (not registered in cvxpy)")
    report["cvxpy_installed_solvers"] = installed
    opf_module = None
    if not report["pf_missing"] and "cvxpy" not in socp_missing:
        try:
            opf_module = importlib.import_module("implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels")
        except Exception as exc:
            socp_missing.append(str(getattr(exc, "name", None) or type(exc).__name__))
            report["messages"].append(f"OPF solver module import failed: {type(exc).__name__}: {exc}")
    # SOCP needs: pandapower stack + cvxpy + at least one of clarabel/scs
    usable_solver = any(name in installed for name in ("CLARABEL", "SCS"))
    report["socp_missing"] = sorted(set(socp_missing) | set(report["pf_missing"]))
    report["socp_ready"] = opf_module is not None and usable_solver and "cvxpy" not in socp_missing and not report["pf_missing"]
    if opf_module is not None and not usable_solver and "cvxpy" not in socp_missing:
        report["socp_missing"] = sorted(set(report["socp_missing"]) | {"clarabel or scs"})
    report["opf_module"] = opf_module if report["socp_ready"] else None
    return report


def run_path2(pf_module: Any, ctxs: list[ScenarioCtx], args: argparse.Namespace, n_runs: int, writer: "RawWriter") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    total_runs = args.warmup + n_runs
    log(f"Path 2 (48-step AC-PF): {args.warmup} warm-up + {n_runs} timed runs over {len(ctxs)} scenarios")
    for k in range(total_runs):
        phase = "warmup" if k < args.warmup else "timed"
        idx = k if phase == "warmup" else k - args.warmup
        ctx = ctxs[idx % len(ctxs)]
        row = _base_row(args, "2", "ac_pf_48_steps", phase, idx, ctx)
        gc.collect()
        converged = 0
        try:
            start = time.perf_counter()
            for _, step_injections in ctx.step_groups:
                out = pf_module._run_single_pf(
                    ctx.area_nodes, ctx.area_edges, step_injections, ctx.transformer_kva,
                    source_vm_pu=1.0, return_details=False,
                )
                converged += int(bool(out.get("converged")))
            total = time.perf_counter() - start
            row.update(
                {"status": "ok", "total_ms": total * 1000.0, "n_steps": len(ctx.step_groups), "n_converged": converged}
            )
        except Exception as exc:  # noqa: BLE001
            row.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        records.append(row)
        writer.write(row)
    return records


def run_path3(opf_module: Any, ctxs: list[ScenarioCtx], args: argparse.Namespace, n_runs: int, writer: "RawWriter") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    policy = opf_module.OpfConstraintPolicy(v_max_hard=1.05)
    total_runs = args.socp_warmup + n_runs
    log(f"Path 3 (48-step SOCP repair): {args.socp_warmup} warm-up + {n_runs} timed runs over {len(ctxs)} scenarios")
    for k in range(total_runs):
        phase = "warmup" if k < args.socp_warmup else "timed"
        idx = k if phase == "warmup" else k - args.socp_warmup
        ctx = ctxs[idx % len(ctxs)]
        row = _base_row(args, "3", "socp_branch_flow_48_steps", phase, idx, ctx)
        gc.collect()
        try:
            start = time.perf_counter()
            frames = opf_module.solve_all48_radial_branch_flow_socp(
                scenario=ctx.manifest_row,
                area_nodes=ctx.area_nodes,
                area_edges=ctx.area_edges,
                scenario_injections=ctx.injections,
                transformer_kva=ctx.transformer_kva,
                source_vm_pu=1.02,
                expected_steps=48,
                time_step_hours=0.5,
                policy=policy,
                availability_mode="session_aware_then_terminal_aggregate",
                solver_timeout_seconds=args.socp_timeout,
                write_post_pf_details=True,
                radialization_mode="auto_spanning_tree",
            )
            total = time.perf_counter() - start
            status_frame = frames.get("opf_ac_solver_status.parquet")
            status_row = status_frame.iloc[0].to_dict() if status_frame is not None and len(status_frame) else {}
            row.update(
                {
                    "status": "ok",
                    "total_ms": total * 1000.0,
                    "n_steps": 48,
                    "solver_name": status_row.get("solver_name"),
                    "solver_status": status_row.get("solver_status_detail"),
                    "solver_runtime_s": status_row.get("runtime_seconds"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            row.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        records.append(row)
        writer.write(row)
    return records


# --------------------------------------------------------------------------------------
# Raw CSV writer
# --------------------------------------------------------------------------------------
def _base_row(args: argparse.Namespace, path: str, variant: str, phase: str, idx: int, ctx: ScenarioCtx) -> dict[str, Any]:
    return {
        "run_mode": "smoke" if args.smoke else "full",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
        "path": path,
        "variant": variant,
        "phase": phase,
        "run_index": idx,
        "scenario_short_id": ctx.short_id,
        "area_id": ctx.area_id,
        "n_nodes": ctx.n_nodes,
        "n_edges": ctx.n_edges,
    }


class RawWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=RAW_FIELDS, extrasaction="ignore")
        self._writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        clean = {}
        for key in RAW_FIELDS:
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.6f}" if math.isfinite(value) else ""
            clean[key] = "" if value is None else value
        self._writer.writerow(clean)
        self._handle.flush()

    def write_skip(self, args: argparse.Namespace, path: str, variant: str, reason: str) -> None:
        self.write(
            {
                "run_mode": "smoke" if args.smoke else "full",
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
                "path": path, "variant": variant, "phase": "skipped", "status": "skipped_missing_dependency", "error": reason,
            }
        )

    def write_cold(self, args: argparse.Namespace, name: str, values: list[float]) -> None:
        for i, value in enumerate(values):
            self.write(
                {
                    "run_mode": "smoke" if args.smoke else "full", "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
                    "path": "1", "variant": f"cold_start_{name}", "phase": "timed", "run_index": i, "status": "ok", "total_ms": value,
                }
            )

    def close(self) -> None:
        self._handle.close()


# --------------------------------------------------------------------------------------
# Historical reference (246 OPF runtimes recorded in extra/final_twin_opf_overlay_manifest.json)
# --------------------------------------------------------------------------------------
def historical_reference() -> dict[str, Any]:
    if not OVERLAY_MANIFEST.exists():
        return {"available": False, "reason": f"{OVERLAY_MANIFEST} not found"}
    data = json.loads(OVERLAY_MANIFEST.read_text(encoding="utf-8"))
    runtimes_all: list[float] = []
    runtimes_accepted: list[float] = []
    solver_counts: dict[str, int] = {}
    for record in data.get("records", []):
        summary = record.get("summary") or {}
        value = summary.get("runtime_seconds")
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        runtimes_all.append(value)
        solver = str(summary.get("solver_name") or "unknown")
        solver_counts[solver] = solver_counts.get(solver, 0) + 1
        if record.get("safe_for_dashboard_overlay") is True:
            runtimes_accepted.append(value)
    return {
        "available": True,
        "record_count": len(data.get("records", [])),
        "all_s": summarize(runtimes_all),
        "accepted_s": summarize(runtimes_accepted),
        "solver_counts": solver_counts,
        "manifest_hash": data.get("manifest_hash"),
        "generated_at": data.get("generated_at"),
    }


# --------------------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------------------
def _col(records: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for rec in records:
        if rec.get("phase") != "timed" or rec.get("status") != "ok":
            continue
        try:
            values.append(float(rec[key]))
        except (KeyError, TypeError, ValueError):
            continue
    return values


def _count(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        if rec.get("phase") != "timed" or rec.get("status") != "ok":
            continue
        counts[str(rec.get(key))] = counts.get(str(rec.get(key)), 0) + 1
    return counts


def write_markdown(
    path: Path,
    host: dict[str, Any],
    args: argparse.Namespace,
    ctxs: list[ScenarioCtx],
    results: dict[str, Any],
    dependency: dict[str, Any],
    cold: dict[str, list[float]] | None,
    hist: dict[str, Any],
    extracted: list[str],
    errors: list[str],
) -> None:
    lines: list[str] = []
    add = lines.append
    mode = host["run_mode"]
    add("# Latency Benchmark Results")
    add("")
    if mode == "smoke":
        add("> **SMOKE RUN - NOT FOR REPORTING.** 2 scenarios x 2 repeats; sample sizes are far too small for meaningful p95/p99. "
            "Re-run without `--smoke` to obtain reportable numbers.")
        add("")
    add(f"Generated by `run_latency_benchmark.py` v{SCRIPT_VERSION} on {host['started_utc']} (UTC). Command: `{host['command_line']}`")
    add("")
    add("All latencies are wall-clock milliseconds measured with `time.perf_counter()` after discarded warm-up executions. "
        "Percentiles use linear interpolation; std is the sample standard deviation (n-1).")
    add("")
    add("## 1. Host and software environment")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| OS | {host['os']} |")
    add(f"| CPU model | {host['cpu_model']} |")
    add(f"| Physical / logical cores | {host['physical_cores']} / {host['logical_cores']} |")
    add(f"| Total RAM | {host['total_ram_gb']} GB |")
    add(f"| Device | {host['device']} (no GPU used) |")
    add(f"| Python | {host['python_version']} |")
    add(f"| PyTorch | {host['packages']['torch']} (runtime `torch.get_num_threads()` = {host.get('torch_num_threads')}, interop threads = {host.get('torch_num_interop_threads')}) |")
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "pandapower", "cvxpy", "clarabel", "scs", "geopandas", "pydantic", "pyarrow"):
        add(f"| {pkg} | {host['packages'][pkg]} |")
    add(f"| Scenarios sampled | {host['n_scenarios']} (seed {host['seed']}) |")
    add(f"| Timed executions (Path 1a, 1b, 2) | {host['n_timed_runs_path1_path2']} each (+ {host['warmup_runs_path1_path2']} discarded warm-ups) |")
    add(f"| Timed executions (Path 3) | {host['n_timed_runs_path3']} (+ {host['warmup_runs_path3']} discarded warm-ups) |")
    add("")
    add("## 2. What was measured")
    add("")
    add("**Inputs.** 48-step scenarios from the local archive `hf_audit/GEAS_Database/Compressed/00_scenarios/zip-040/...tar.zst` "
        "(recovery snapshot `..._recovery_eb48rec026_batch_0`; 140 scenarios over 10 areas). Only six parquet members were extracted to a temporary "
        "folder (removed on exit): `scenario_manifest`, `scenarios`, `injection_timeseries`, `electrical_nodes`, `electrical_edges`, `topology_candidates`. "
        "Scenarios were drawn round-robin across areas with a fixed seed, restricted to complete 48-step sequences with EV energy that are not "
        "`force_classification_infeasible` and `eligible_for_opf_proxy`. Every path is timed on the **same scenario list**, cycled in order.")
    add("")
    add("**Model registry (temp copy).** " + " ".join(f"{n}." for n in REGISTRY_NOTES) +
        " The repository registry under `outputs/advisory/model_registry/` was not modified; the benchmark used a temporary copy (deleted on exit) so that "
        "`ModelRegistry` validates the provisional checkpoint as runnable (`checkpoint_provisional`). Without this the unmodified registry reports `calibration_hash_mismatch` / "
        "`ood_support_hash_mismatch` on this checkout and the surrogate is never executed.")
    add("")
    add("**Path 1 input representation (no `.pt` tensors).** The zip-040 recovery sequences have no cached tensors in "
        "`extra/runs/temporal_pf_opf_full_20260531T194317Z/cache/sequences/`, so none were paired. Instead each scenario is converted (outside the timed region) to a "
        "`GridSnapshot` with the repository's own `snapshot_store._snapshot_from_sequence_row`, and the scenario's EV demand profile is submitted as the "
        "48-step proposal (`ProposalRequest`, EV kW applied at the default/last node; the snapshot's existing-EV profile is zeroed so the EV energy is not counted twice). "
        "The timed pipeline then builds the model tensors itself with `FeatureBuilder.build` (31 node features x 48 steps, 26 edge features, 6-dim injection summary).")
    add("")
    add("**Path 1 (timed call = `AdvisoryService.evaluate`).** Checkpoint "
        "`edge_temporal_pfnet_20260604_provisional/edge_temporal_pfnet_best.pt` on CPU under `torch.no_grad()`; full 48-step inference; `UQGate`, `OODGate`, `PhysicsGate`, "
        "`PolicyEngine`; counter-offer construction; fallback-eligibility check (`fallback_required` -> `OpfEvidenceFallbackEngine.evaluate` + `FallbackJobCoordinator.submit`, "
        "with the fallback queue disabled as in the default settings, so **no OPF job is ever launched**); audit record written to a temporary JSONL sink. Two variants:")
    add("")
    add("* **1a - model resident:** registry manifest and adapter (with the checkpoint already loaded) are cached before timing, i.e. the steady-state latency of a service that keeps the model in memory.")
    add("* **1b - service as shipped:** `AdvisoryService.evaluate` unmodified: it calls `ModelRegistry.active_manifest()` (SHA-256 re-validation of artifacts) and `ModelRegistry.adapter()` "
        "(a fresh adapter -> `torch.load` of the checkpoint) on every request.")
    add("")
    add("Stage timers are attached to the real component methods at run time (instance/class monkey-patching inside this script only; no repository file is modified). "
        "`other` = total minus all attributed stages (request/response hashing, pydantic response assembly, job bookkeeping).")
    add("")
    add("**Path 2.** 48 sequential `_run_single_pf(...)` calls (pandapower AC power flow, `numba=False`, `source_vm_pu=1.0`, `return_details=False`) from "
        "`run_pylovo_backbone_uprn_simbench_pf_labels.py`, one per time step; each run builds the pandapower network again, exactly as the repository function does. "
        "Reading parquet and per-step grouping are done before timing.")
    add("")
    add("**Path 3.** `solve_all48_radial_branch_flow_socp(...)` from `run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels.py` "
        f"(`source_vm_pu=1.02`, `time_step_hours=0.5`, `v_max_hard=1.05`, `solver_timeout_seconds={args.socp_timeout}`, `write_post_pf_details=True`, `auto_spanning_tree`), "
        "which includes the post-SOCP AC-PF validation.")
    add("")

    # ---- summary table
    add("## 3. Summary (milliseconds)")
    add("")
    add(STATS_HEADER)
    p1a = results.get("1a_warm_model_resident") or []
    p1b = results.get("1b_service_as_shipped") or []
    if p1a:
        add(stats_row("Path 1a - surrogate + advisory pipeline, model resident (end-to-end)", summarize(_col(p1a, "total_ms"))))
    if p1b:
        add(stats_row("Path 1b - surrogate + advisory pipeline, `evaluate()` as shipped (end-to-end)", summarize(_col(p1b, "total_ms"))))
    p2 = results.get("ac_pf_48_steps")
    p3 = results.get("socp_branch_flow_48_steps")
    if p2:
        add(stats_row("Path 2 - 48-step pandapower AC-PF", summarize(_col(p2, "total_ms"))))
    elif "2" in results.get("skipped", {}):
        add("| Path 2 - 48-step pandapower AC-PF | SKIPPED (missing dependency, see Section 5) | | | | | | | |")
    if p3:
        add(stats_row("Path 3 - 48-step branch-flow SOCP repair", summarize(_col(p3, "total_ms"))))
    elif "3" in results.get("skipped", {}):
        add("| Path 3 - 48-step branch-flow SOCP repair | SKIPPED (missing dependency, see Section 5) | | | | | | | |")
    add("")
    add("Note: with n timed runs, p99 is bounded by the largest observed value (for n=50 it lies between the two slowest runs); treat p99 from small n as indicative only.")
    add("")

    # ---- Path 1 stage breakdown
    add("## 4. Path 1 per-stage breakdown (milliseconds)")
    add("")
    add("Stage groups requested: (A) model forward pass, (B) gates + policy + fallback eligibility, (C) audit logging. Intake (snapshot load + feature build), registry resolution and `other` are listed so the stages add up to the total.")
    stage_rows = [
        ("Total end-to-end", "total_ms"),
        ("(A) model inference = tensor build + forward + post-processing (`adapter.predict`)", "stage_model_inference_ms"),
        ("&nbsp;&nbsp;of which: pure `EdgeTemporalPFNet.forward`", "stage_model_forward_only_ms"),
        ("&nbsp;&nbsp;of which: checkpoint load inside `predict`", "stage_checkpoint_load_ms"),
        ("(B) gates + policy + counter-offer (UQ, OOD, Physics, PolicyEngine)", "stage_gates_policy_ms"),
        ("(B) fallback-eligibility check", "stage_fallback_ms"),
        ("(C) audit logging (`AuditLogger.record`, temp JSONL sink)", "stage_audit_ms"),
        ("Intake: snapshot load", "stage_intake_snapshot_load_ms"),
        ("Intake: feature build (`FeatureBuilder.build`)", "stage_intake_feature_build_ms"),
        ("Registry resolve (`active_manifest` + `adapter`)", "stage_registry_resolve_ms"),
        ("Other (hashing, response assembly)", "stage_other_ms"),
    ]
    for variant, label in (("1a_warm_model_resident", "Path 1a - model resident"), ("1b_service_as_shipped", "Path 1b - `evaluate()` as shipped")):
        records = results.get(variant) or []
        if not records:
            continue
        add("")
        add(f"### {label}")
        add("")
        add(STATS_HEADER)
        total_mean = summarize(_col(records, "total_ms")).get("mean", float("nan"))
        for stage_label, key in stage_rows:
            add(stats_row(stage_label, summarize(_col(records, key))))
        add("")
        share_labels = {
            "stage_model_inference_ms": "(A) model inference",
            "stage_gates_policy_ms": "(B) gates+policy+counter-offer",
            "stage_fallback_ms": "(B) fallback eligibility",
            "stage_audit_ms": "(C) audit logging",
            "stage_intake_snapshot_load_ms": "snapshot load",
            "stage_intake_feature_build_ms": "feature build",
            "stage_registry_resolve_ms": "registry resolve",
            "stage_other_ms": "other",
        }
        shares = []
        for key, short in share_labels.items():
            mean = summarize(_col(records, key)).get("mean")
            if mean is not None and total_mean and math.isfinite(total_mean):
                shares.append(f"{short}: {100.0 * mean / total_mean:.1f}%")
        add("Share of mean total: " + "; ".join(shares))
        add("")
        add(f"Verdicts: {_count(records, 'verdict')}; fallback eligibility triggered: {_count(records, 'fallback_triggered')}; "
            f"gate status (uq/ood/physics): {_count(records, 'gate_uq')} / {_count(records, 'gate_ood')} / {_count(records, 'gate_physics')}.")
    add("")
    if cold:
        add("### One-time (cold-start) costs, not part of the per-request numbers for Path 1a")
        add("")
        add(STATS_HEADER)
        add(stats_row("Registry manifest validation (SHA-256 of checkpoint/calibration/OOD files)", summarize(cold["registry_manifest_validation_ms"])))
        add(stats_row("Checkpoint load (`torch.load` + model build + `load_state_dict`)", summarize(cold["checkpoint_load_ms"])))
        add("")
        add("Model status: provisional / unaccepted checkpoint; the policy engine therefore never returns `OK` for it (verdict is capped at CAUTIOUS). Latency is independent of verdict.")
        add("")

    # ---- Paths 2/3 details
    add("## 5. Path 2 / Path 3 details and dependency status")
    add("")
    for path_key, label, recs in (("2", "Path 2 (AC-PF)", p2), ("3", "Path 3 (SOCP repair)", p3)):
        skipped = (results.get("skipped") or {}).get(path_key)
        if skipped:
            add(f"* **{label}: SKIPPED.** {skipped}")
        elif recs:
            ok = [r for r in recs if r.get("phase") == "timed"]
            errs = [r for r in ok if r.get("status") != "ok"]
            if path_key == "2":
                total_steps = sum(int(r.get("n_steps") or 0) for r in ok if r.get("status") == "ok")
                conv = sum(int(r.get("n_converged") or 0) for r in ok if r.get("status") == "ok")
                add(f"* **{label}:** {len(ok)} timed runs, {len(errs)} errors; AC-PF converged on {conv}/{total_steps} time steps. "
                    f"Mean per-step time = {fmt(summarize(_col(recs, 'total_ms')).get('mean', float('nan')) / 48.0)} ms.")
            else:
                add(f"* **{label}:** {len(ok)} timed runs, {len(errs)} errors; solver status counts {_count(recs, 'solver_status')}; solver names {_count(recs, 'solver_name')}.")
    if dependency.get("messages"):
        add("")
        add("Dependency probe log:")
        for message in dependency["messages"]:
            add(f"* `{message}`")
    add("")
    add(f"cvxpy-registered solvers: {dependency.get('cvxpy_installed_solvers') or 'none (cvxpy missing)'}; "
        f"PF stack missing: {dependency.get('pf_missing') or 'none'}; SOCP stack missing: {dependency.get('socp_missing') or 'none'}.")
    add("")

    # ---- Historical reference
    add("## 6. HISTORICAL REFERENCE (not measured by this script; host unrecorded)")
    add("")
    if hist.get("available"):
        add("Source: `extra/final_twin_opf_overlay_manifest.json` (`records[].summary.runtime_seconds`). "
            "**The hardware, OS, solver version and threading of those runs were not recorded**, so these numbers are *not* comparable to the measurements above and must not be reported as measured on this host.")
        add("")
        add(f"Manifest hash: `{hist.get('manifest_hash')}`; generated_at: `{hist.get('generated_at')}`; solver names: {hist.get('solver_counts')}.")
        add("")
        add("| Subset (runtime in seconds) | n | p50 | p95 | p99 | mean | std | min | max |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        add(stats_row(f"All {hist['record_count']} recorded OPF runs (s)", hist["all_s"]).replace("| Measurement", "| Subset"))
        add(stats_row("Accepted / `safe_for_dashboard_overlay` subset (s)", hist["accepted_s"]))
        add("")
        add("Same values in milliseconds:")
        add("")
        add(STATS_HEADER)
        for label, key in (("All recorded OPF runs (ms)", "all_s"), ("Accepted subset (ms)", "accepted_s")):
            stats = hist[key]
            scaled = {k: (v * 1000.0 if k != "n" else v) for k, v in stats.items()}
            add(stats_row(label, scaled))
    else:
        add(f"Historical reference unavailable: {hist.get('reason')}")
    add("")
    add("## 7. Caveats")
    add("")
    add("* The paper's current latency constants (18 ms / 210 ms / 2.8 s) are hard-coded in `make_figures.py`; they are *not* produced by this script and should be replaced with the measured p50/p95/p99 above (with the host table).")
    add("* The measured host is a low-power laptop-class CPU; absolute numbers will differ on the deployment machine. Report the host table with every number.")
    add("* Path 1 includes Python/pydantic feature construction and service bookkeeping, not only the network forward pass; the pure forward pass is reported separately.")
    add("* Predictions were not evaluated for accuracy here (latency only); the provisional checkpoint is not accepted for confident `OK` decisions.")
    add("* Run-to-run variability from OS scheduling, CPU frequency scaling and thermal state is not controlled; each run is preceded by `gc.collect()` outside the timed region.")
    add("")
    add("## 8. Scenario sample and extracted inputs")
    add("")
    add("| # | Scenario (area::family) | Nodes | Edges | Transformer kVA | EV peak kW | EV energy kWh |")
    add("|---:|---|---:|---:|---:|---:|---:|")
    for i, ctx in enumerate(ctxs):
        add(f"| {i} | `{ctx.short_id}` | {ctx.n_nodes} | {ctx.n_edges} | {fmt(ctx.transformer_kva, 0)} | {fmt(ctx.ev_peak_kw, 1)} | {fmt(ctx.ev_energy_kwh, 1)} |")
    add("")
    add("Archive members extracted (to a temporary folder, deleted on exit):")
    add("")
    for member in extracted:
        add(f"* `{member}`")
    add("")
    add("Raw per-run timings: `revision_outputs/latency_benchmark_raw.csv` (includes discarded warm-up rows with `phase=warmup`; summaries use `phase=timed` only).")
    if errors:
        add("")
        add("## 9. Errors encountered")
        add("")
        for error in errors:
            add(f"* `{error}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end decision-latency benchmark (Path 1 surrogate+advisory, Path 2 AC-PF, Path 3 SOCP).")
    parser.add_argument("--n-runs", type=int, default=50, help="timed executions for Path 1 (1a and 1b) and Path 2 (default 50)")
    parser.add_argument("--n-socp-runs", type=int, default=10, help="timed executions for Path 3 (default 10)")
    parser.add_argument("--smoke", action="store_true", help="2 scenarios x 2 repeats per path for a quick verification run")
    parser.add_argument("--n-scenarios", type=int, default=10, help="number of distinct scenarios sampled and cycled (default 10; smoke forces 2)")
    parser.add_argument("--warmup", type=int, default=3, help="discarded warm-up executions for Path 1/2 (default 3)")
    parser.add_argument("--socp-warmup", type=int, default=3, help="discarded warm-up executions for Path 3 (default 3; smoke uses 1)")
    parser.add_argument("--socp-timeout", type=int, default=120, help="per-solve SOCP timeout seconds (default 120 = service default)")
    parser.add_argument("--seed", type=int, default=20260615, help="scenario-sampling seed")
    parser.add_argument("--paths", default="1,2,3", help="comma-separated subset of paths to run (default 1,2,3)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="directory for the raw CSV/meta JSON (default revision_outputs/)")
    parser.add_argument("--results-md", default=str(DEFAULT_RESULTS_MD), help="summary markdown path (default LATENCY_BENCHMARK_RESULTS.md)")
    args = parser.parse_args(argv)
    if args.smoke:
        args.n_scenarios = 2
        args.n_runs = 4  # 2 scenarios x 2 repeats
        args.n_socp_runs = 4
        args.socp_warmup = min(args.socp_warmup, 1)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    warnings.filterwarnings("ignore")
    paths = {p.strip() for p in args.paths.split(",") if p.strip()}
    out_dir = Path(args.out_dir)
    results_md = Path(args.results_md)
    errors: list[str] = []
    results: dict[str, Any] = {"skipped": {}}
    cold: dict[str, list[float]] | None = None
    host = capture_host(args, args.n_runs, args.n_socp_runs, args.n_scenarios)
    log(f"mode={host['run_mode']} host={host['cpu_model']} cores={host['physical_cores']}/{host['logical_cores']} ram={host['total_ram_gb']} GB "
        f"python={platform.python_version()} torch={host['packages']['torch']} threads={host.get('torch_num_threads')}")
    writer = RawWriter(out_dir / "latency_benchmark_raw.csv")
    extracted: list[str] = []
    ctxs: list[ScenarioCtx] = []
    dependency: dict[str, Any] = {"messages": [], "pf_missing": [], "socp_missing": []}
    try:
        archive = find_archive()
        log(f"reading inputs from {(archive.relative_to(ROOT) if archive.is_relative_to(ROOT) else archive)}")
        tmp, scenario_root, topology_root, extracted = extract_inputs(archive)
        log(f"extracted {len(extracted)} members into temporary folder {tmp}")
        ctxs = build_scenario_contexts(scenario_root, topology_root, args.n_scenarios, args.seed)
        log(f"selected {len(ctxs)} scenarios: " + ", ".join(c.short_id for c in ctxs))

        dependency = probe_solver_dependencies()

        # ---------------- Path 1
        if "1" in paths:
            try:
                global REGISTRY_USED, REGISTRY_NOTES
                REGISTRY_USED, REGISTRY_NOTES = prepare_registry(tmp)
                for note in REGISTRY_NOTES:
                    log("registry: " + note)
                adv = _import_advisory()
                build_snapshots_and_proposals(adv, ctxs, scenario_root, topology_root)
                cold = measure_cold_start(adv)
                writer.write_cold(args, "registry_manifest_validation", cold["registry_manifest_validation_ms"])
                writer.write_cold(args, "checkpoint_load", cold["checkpoint_load_ms"])
                results.update(run_path1(adv, ctxs, args, args.n_runs, tmp, writer))
                for variant in ("1a_warm_model_resident", "1b_service_as_shipped"):
                    bad = [r for r in results.get(variant, []) if r.get("status") != "ok"]
                    if bad:
                        errors.append(f"Path {variant}: {len(bad)} failed runs, first: {bad[0].get('error')}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Path 1 setup/run failed: {type(exc).__name__}: {exc}")
                log("ERROR in Path 1:\n" + traceback.format_exc())

        # ---------------- Path 2
        if "2" in paths:
            if dependency.get("pf_ready"):
                try:
                    results["ac_pf_48_steps"] = run_path2(dependency["pf_module"], ctxs, args, args.n_runs, writer)
                    bad = [r for r in results["ac_pf_48_steps"] if r.get("status") != "ok"]
                    if bad:
                        errors.append(f"Path 2: {len(bad)} failed runs, first: {bad[0].get('error')}")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Path 2 failed: {type(exc).__name__}: {exc}")
                    log("ERROR in Path 2:\n" + traceback.format_exc())
            else:
                reason = (
                    "Missing dependency for the AC-PF path: " + ", ".join(dependency.get("pf_missing") or ["unknown"])
                    + ". Install them (e.g. `pip install pandapower geopandas`) and re-run."
                )
                results["skipped"]["2"] = reason
                writer.write_skip(args, "2", "ac_pf_48_steps", reason)
                log("SKIP Path 2: " + reason)

        # ---------------- Path 3
        if "3" in paths:
            if dependency.get("socp_ready"):
                try:
                    results["socp_branch_flow_48_steps"] = run_path3(dependency["opf_module"], ctxs, args, args.n_socp_runs, writer)
                    bad = [r for r in results["socp_branch_flow_48_steps"] if r.get("status") != "ok"]
                    if bad:
                        errors.append(f"Path 3: {len(bad)} failed runs, first: {bad[0].get('error')}")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Path 3 failed: {type(exc).__name__}: {exc}")
                    log("ERROR in Path 3:\n" + traceback.format_exc())
            else:
                reason = (
                    "Missing solver dependency for the SOCP path: " + ", ".join(dependency.get("socp_missing") or ["unknown"])
                    + ". Install them (e.g. `pip install cvxpy clarabel scs pandapower geopandas`) and re-run. "
                    "See the clearly labeled HISTORICAL REFERENCE block for the 246 recorded OPF runtimes (host specs unrecorded)."
                )
                results["skipped"]["3"] = reason
                writer.write_skip(args, "3", "socp_branch_flow_48_steps", reason)
                log("SKIP Path 3: " + reason)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"fatal: {type(exc).__name__}: {exc}")
        log("FATAL ERROR:\n" + traceback.format_exc())
    finally:
        writer.close()
        hist = historical_reference()
        host["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "host": host,
            "dependency_status": {k: v for k, v in dependency.items() if k not in {"pf_module", "opf_module"}},
            "skipped_paths": results.get("skipped"),
            "scenarios": [c.short_id for c in ctxs],
            "registry_notes": REGISTRY_NOTES,
            "errors": errors,
            "historical_reference": hist,
        }
        (out_dir / "latency_benchmark_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        try:
            write_markdown(results_md, host, args, ctxs, results, dependency, cold, hist, extracted, errors)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"markdown writer failed: {type(exc).__name__}: {exc}")
            log("ERROR writing markdown:\n" + traceback.format_exc())
        cleanup_temp()
        log(f"temporary extraction folder cleaned up (remaining tracked temp dirs: {len(TEMP_DIRS)})")
    log(f"raw timings : {writer.path}")
    log(f"summary     : {results_md}")
    if errors:
        log("COMPLETED WITH ERRORS:")
        for error in errors:
            log("  - " + error)
        return 1
    log("COMPLETED with zero errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
