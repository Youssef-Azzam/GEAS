"""Normalized SimBench profile library for the PyLoVo/UPRN hybrid pilot.

SimBench is used here only as a temporal shape source.  The raw pLoad/qLoad
magnitudes, German topology, coordinates, cable data, and transformer data are
not used for UK demand magnitude or London topology.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
SIMBENCH_LOADPROFILE_PATH = (
    REPO_ROOT
    / "implementation_root"
    / "canonical"
    / "simbench"
    / "simbench.1_complete_data_mixed_all_0_sw.loadprofile"
    / "snapshot=20260423T082255Z"
)
SIMBENCH_LOAD_METADATA_PATH = (
    REPO_ROOT
    / "implementation_root"
    / "canonical"
    / "simbench"
    / "simbench.1_complete_data_mixed_all_0_sw.load"
    / "snapshot=20260423T082255Z"
)
SCENARIO_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "scenario_factory"
    / "snapshot=pylovo_backbone_uprn_simbench_scenarios_5area_001"
)

SIMBENCH_TIME_FORMAT = "%d.%m.%Y %H:%M"
PROFILE_SOURCE = "simbench_normalized_shape"
PROFILE_CAVEAT = "SimBench profile used only as normalized temporal shape; not UK load magnitude."


@dataclass(frozen=True)
class ProfileConfig:
    """Profile-materialization options."""

    solver_resolution_minutes: int = 30
    normalization_method: str = "unit_peak"
    representative_days: int = 1


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def load_simbench_loadprofile(path: Path = SIMBENCH_LOADPROFILE_PATH) -> pd.DataFrame:
    """Load the canonical SimBench LoadProfile parquet snapshot."""

    if not path.exists():
        raise FileNotFoundError(f"Canonical SimBench LoadProfile path not found: {path}")
    frame = pd.read_parquet(path)
    if "time" not in frame.columns:
        raise ValueError("SimBench LoadProfile table is missing the time column")
    return frame


def paired_profile_ids(frame: pd.DataFrame) -> list[str]:
    """Return profile ids that have both *_pload and *_qload columns."""

    p_ids = {column.removesuffix("_pload") for column in frame.columns if column.endswith("_pload")}
    q_ids = {column.removesuffix("_qload") for column in frame.columns if column.endswith("_qload")}
    return sorted(p_ids & q_ids)


def profile_class(profile_id: str) -> str:
    """Infer a broad profile class from SimBench profile naming."""

    if profile_id.startswith("H"):
        return "household_like"
    if profile_id.startswith("G"):
        return "commercial_like"
    if profile_id.startswith("L"):
        return "agricultural_or_light_industrial_like"
    if profile_id.startswith("lv_urban"):
        return "lv_urban_aggregate"
    if profile_id.startswith("lv_semiurb"):
        return "lv_semiurban_aggregate"
    if profile_id.startswith("lv_rural"):
        return "lv_rural_aggregate"
    if profile_id.startswith("WB"):
        return "heat_pump_or_special_like"
    return "other_simbench_shape"


def parse_simbench_timestamps(frame: pd.DataFrame) -> pd.Series:
    """Parse timestamps and keep duplicate DST-like rows explicit."""

    timestamps = pd.to_datetime(frame["time"], format=SIMBENCH_TIME_FORMAT, errors="coerce")
    if timestamps.isna().any():
        missing = int(timestamps.isna().sum())
        raise ValueError(f"Could not parse {missing} SimBench timestamps")
    return timestamps


def _representative_window(frame: pd.DataFrame, timestamps: pd.Series, days: int) -> pd.DataFrame:
    """Select the first complete representative window for a bounded pilot."""

    work = frame.copy()
    work["ts"] = timestamps
    work = work.sort_values("ts").drop_duplicates("ts", keep="first")
    start = work["ts"].min()
    stop = start + pd.Timedelta(int(days), unit="D")
    window = work[(work["ts"] >= start) & (work["ts"] < stop)].copy()
    if window.empty:
        raise ValueError("No SimBench profile rows were available after timestamp parsing")
    return window.set_index("ts")


def _normalize(values: pd.Series, method: str) -> tuple[pd.Series, float]:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    if method == "unit_energy":
        denominator = float(numeric.abs().sum())
    else:
        denominator = float(numeric.abs().max())
    if not math.isfinite(denominator) or denominator <= 0:
        denominator = 1.0
    return numeric / denominator, denominator


def build_profile_library(
    loadprofile_path: Path = SIMBENCH_LOADPROFILE_PATH,
    output_root: Path = SCENARIO_ROOT,
    config: ProfileConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and write the normalized profile library."""

    cfg = config or ProfileConfig()
    source = load_simbench_loadprofile(loadprofile_path)
    timestamps = parse_simbench_timestamps(source)
    profile_ids = paired_profile_ids(source)
    if not profile_ids:
        raise ValueError("No paired *_pload/*_qload SimBench profiles found")

    native_diffs = timestamps.sort_values().diff().dropna()
    native_resolution = int(native_diffs.mode().iloc[0].total_seconds() // 60) if len(native_diffs) else 15
    representative = _representative_window(source, timestamps, cfg.representative_days)
    rule = f"{int(cfg.solver_resolution_minutes)}min"

    rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []
    for pid in profile_ids:
        p_native = pd.to_numeric(representative[f"{pid}_pload"], errors="coerce").fillna(0.0)
        q_native = pd.to_numeric(representative[f"{pid}_qload"], errors="coerce").fillna(0.0)
        p_resampled = p_native.resample(rule).mean()
        q_resampled = q_native.resample(rule).mean()
        p_shape, p_den = _normalize(p_resampled, cfg.normalization_method)
        q_shape, q_den = _normalize(q_resampled, cfg.normalization_method)
        registry_rows.append(
            {
                "profile_id": pid,
                "profile_source": PROFILE_SOURCE,
                "profile_class": profile_class(pid),
                "profile_prefix": pid.split("-")[0].split("_")[0],
                "normalization_method": cfg.normalization_method,
                "native_resolution_minutes": native_resolution,
                "solver_resolution_minutes": cfg.solver_resolution_minutes,
                "p_normalization_denominator": p_den,
                "q_normalization_denominator": q_den,
                "source_file": "LoadProfile.csv",
                "source_path": str(loadprofile_path),
                "caveat": PROFILE_CAVEAT,
            }
        )
        for idx, (ts, p_value) in enumerate(p_shape.items()):
            rows.append(
                {
                    "profile_id": pid,
                    "time_index": int(idx),
                    "timestamp": ts,
                    "p_shape": float(p_value),
                    "q_shape": float(q_shape.iloc[idx]) if idx < len(q_shape) else 0.0,
                    "profile_source": PROFILE_SOURCE,
                    "profile_class": profile_class(pid),
                    "normalization_method": cfg.normalization_method,
                    "native_resolution_minutes": native_resolution,
                    "solver_resolution_minutes": cfg.solver_resolution_minutes,
                    "p_normalization_denominator": p_den,
                    "q_normalization_denominator": q_den,
                    "source_file": "LoadProfile.csv",
                    "source_path": str(loadprofile_path),
                    "caveat": PROFILE_CAVEAT,
                }
            )

    library = pd.DataFrame(rows)
    registry = pd.DataFrame(registry_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    library.to_parquet(output_root / "profile_library.parquet", index=False)
    registry.to_parquet(output_root / "profile_registry.parquet", index=False)

    report = {
        "artifact": "pylovo_backbone_uprn_simbench_profile_library_report",
        "generated_at_utc": now_utc(),
        "source_path": str(loadprofile_path),
        "profile_count": int(len(profile_ids)),
        "row_count": int(len(library)),
        "native_resolution_minutes": native_resolution,
        "solver_resolution_minutes": cfg.solver_resolution_minutes,
        "timesteps_per_profile": int(library.groupby("profile_id")["time_index"].nunique().max()),
        "normalization_method": cfg.normalization_method,
        "uses_raw_simbench_magnitudes_as_uk_demand": False,
        "caveat": PROFILE_CAVEAT,
        "profile_class_distribution": registry["profile_class"].value_counts().to_dict(),
        "dst_irregularity_handling": "parsed timestamps, sorted rows, duplicate timestamps kept first for representative pilot window",
    }
    write_json(output_root / "profile_library_report.json", report)
    write_profile_library_report_md(output_root / "profile_library_report.md", report)
    return library, report


def write_profile_library_report_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# PyLoVo Backbone UPRN SimBench Profile Library",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"- Source: `{report['source_path']}`",
        f"- Profile count: `{report['profile_count']}`",
        f"- Native resolution minutes: `{report['native_resolution_minutes']}`",
        f"- Solver resolution minutes: `{report['solver_resolution_minutes']}`",
        f"- Timesteps per profile: `{report['timesteps_per_profile']}`",
        f"- Normalization: `{report['normalization_method']}`",
        f"- Uses raw SimBench magnitudes as UK demand: `{report['uses_raw_simbench_magnitudes_as_uk_demand']}`",
        f"- Caveat: {report['caveat']}",
        "",
        "## Profile Classes",
        "",
    ]
    for key, value in report["profile_class_distribution"].items():
        lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines), encoding="utf-8")


def select_profile_for_terminal(row: pd.Series, registry: pd.DataFrame, seed: int = 7) -> str:
    """Choose a deterministic normalized profile id for one service terminal."""

    residential = registry[registry["profile_class"].eq("household_like")]
    urban = registry[registry["profile_class"].eq("lv_urban_aggregate")]
    fallback = registry
    pool = residential if not residential.empty else (urban if not urban.empty else fallback)
    key = f"{row.get('service_terminal_id', '')}:{seed}"
    idx = abs(hash(key)) % max(len(pool), 1)
    return str(pool.iloc[idx]["profile_id"])


def assign_profiles_to_terminals(
    service_terminals: pd.DataFrame,
    profile_library: pd.DataFrame,
    output_root: Path = SCENARIO_ROOT,
    seed: int = 7,
) -> pd.DataFrame:
    """Assign normalized profile ids to service terminals."""

    registry = (
        profile_library[
            [
                "profile_id",
                "profile_source",
                "profile_class",
                "normalization_method",
                "native_resolution_minutes",
                "solver_resolution_minutes",
                "p_normalization_denominator",
                "q_normalization_denominator",
                "source_file",
                "source_path",
                "caveat",
            ]
        ]
        .drop_duplicates("profile_id")
        .reset_index(drop=True)
    )
    rows = []
    for _, terminal in service_terminals.iterrows():
        profile_id = select_profile_for_terminal(terminal, registry, seed=seed)
        meta = registry[registry["profile_id"].eq(profile_id)].iloc[0].to_dict()
        rows.append(
            {
                "service_terminal_id": terminal["service_terminal_id"],
                "secondary_area_id": terminal["secondary_area_id"],
                "profile_id": profile_id,
                "profile_source": PROFILE_SOURCE,
                "base_profile_source": PROFILE_SOURCE,
                "profile_class": meta.get("profile_class"),
                "normalization_method": meta.get("normalization_method"),
                "p_base_kw": float(terminal.get("p_base_kw", 0.0)),
                "q_base_kvar": float(terminal.get("q_base_kvar", 0.0)),
                "customer_count_proxy": int(terminal.get("customer_count_proxy", 0)),
                "uprn_count_proxy": int(terminal.get("uprn_count_proxy", 0)),
                "building_count_proxy": int(terminal.get("building_count_proxy", 0)),
                "caveat": PROFILE_CAVEAT,
            }
        )
    assignments = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    assignments.to_parquet(output_root / "profile_assignments.parquet", index=False)
    return assignments


def build_base_load_timeseries(
    profile_assignments: pd.DataFrame,
    profile_library: pd.DataFrame,
    output_root: Path = SCENARIO_ROOT,
) -> pd.DataFrame:
    """Expand terminal base demand to the solver time grid."""

    rows: list[dict[str, Any]] = []
    library_by_profile = {pid: group.sort_values("time_index") for pid, group in profile_library.groupby("profile_id")}
    for _, assignment in profile_assignments.iterrows():
        profile = library_by_profile[str(assignment["profile_id"])]
        p_base = float(assignment["p_base_kw"])
        q_base = float(assignment["q_base_kvar"])
        for _, step in profile.iterrows():
            rows.append(
                {
                    "secondary_area_id": assignment["secondary_area_id"],
                    "service_terminal_id": assignment["service_terminal_id"],
                    "profile_id": assignment["profile_id"],
                    "time_index": int(step["time_index"]),
                    "p_kw": p_base * float(step["p_shape"]),
                    "q_kvar": q_base * float(step["q_shape"]),
                    "profile_source": PROFILE_SOURCE,
                    "base_profile_source": PROFILE_SOURCE,
                    "caveat": PROFILE_CAVEAT,
                }
            )
    base_ts = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    base_ts.to_parquet(output_root / "base_load_timeseries.parquet", index=False)
    return base_ts


def assert_no_raw_simbench_magnitude_use(base_load_timeseries: pd.DataFrame, service_terminals: pd.DataFrame) -> None:
    """Guardrail used by tests and runner reports."""

    if base_load_timeseries.empty or service_terminals.empty:
        return
    terminal_base = service_terminals.set_index("service_terminal_id")["p_base_kw"].astype(float)
    max_by_terminal = base_load_timeseries.groupby("service_terminal_id")["p_kw"].max()
    joined = max_by_terminal.to_frame("max_profiled_kw").join(terminal_base.to_frame("p_base_kw"))
    if (joined["max_profiled_kw"] - joined["p_base_kw"]).abs().max() > 1e-6:
        raise AssertionError("Base load timeseries exceeds assigned UK-scaled terminal base demand")
