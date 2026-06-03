from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections import defaultdict

import numpy as np
import pandas as pd

from implementation_root.solver.opf_ac_ev_contract import (
    EXPECTED_OPF_AC_EV_FILES,
    required_columns_by_file,
    validate_frame_columns,
)


DEFAULT_HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
DEFAULT_HF_PATH_PREFIX = (
    "pylovo_backbone_uprn_simbench/"
    "v3_physical_empirical_balanced_v2_all48_full4395/"
    "opf_ac_ev_labels_v1"
)

LEAKAGE_PREFIXES = (
    "post_control_",
    "optimized_",
    "total_optimized_",
    "total_served_",
    "total_unserved_",
    "objective_",
    "solver_termination",
)

TARGET_COLUMNS = {
    "optimized_ev_p_kw",
    "optimized_ev_q_kvar",
    "served_energy_kwh",
    "unserved_energy_kwh",
    "total_optimized_ev_kwh",
    "total_served_ev_kwh",
    "total_unserved_ev_kwh",
    "post_control_primary_class_canonical",
    "post_control_primary_subclass",
    "post_control_v_min_pu",
    "post_control_v_max_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
}

POST_SOLVER_FEATURE_COLUMNS = {
    "timesteps_solved",
    "timesteps_post_pf_converged",
    "socp_max_slack",
    "socp_mean_slack",
}


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def normalize_hf_path(path: str) -> str:
    return str(path).replace("\\", "/").strip("/")


def worker_id_from_hf_path(path: str) -> str:
    parts = normalize_hf_path(path).split("/")
    for part in parts:
        if re.match(r"opf_ac_ev_\d+", part):
            return part
    return ""


def zip_stem(path: str | Path) -> str:
    return Path(str(path).replace("\\", "/")).name.removesuffix(".zip")


def zip_role_from_name(zip_name: str, worker_id: str = "") -> str:
    """Classify remote OPF overlay ZIP role without opening/downloading it."""

    if worker_id and zip_name == f"opf_ac_ev_output_{worker_id}.zip":
        return "worker_combined"
    if re.match(r"opf_ac_ev_output_opf_ac_ev_\d+_\d+_.+\.zip$", zip_name):
        return "worker_split"
    return "unknown"


def deduplicate_hf_opf_ac_ev_inventory(
    inventory: pd.DataFrame,
    *,
    policy: str = "prefer_worker_combined",
) -> pd.DataFrame:
    """Select non-duplicated OPF overlay ZIPs for download.

    Worker uploads can contain both a combined worker ZIP and per-root/per-part
    ZIPs. Downloading both double-counts the same OPF overlay rows. The default
    policy keeps one combined ZIP when present; for workers that only uploaded
    split ZIPs, it keeps every split ZIP.
    """

    if inventory.empty:
        return inventory.copy()
    if policy not in {"prefer_worker_combined", "prefer_worker_split", "none"}:
        raise ValueError(f"Unknown OPF ZIP dedupe policy: {policy}")
    frame = inventory.copy().drop_duplicates("hf_path").reset_index(drop=True)
    frame["zip_role"] = [
        zip_role_from_name(str(zip_name), str(worker_id))
        for zip_name, worker_id in zip(frame["zip_name"], frame["worker_id"])
    ]
    frame["dedupe_policy"] = policy
    if policy == "none":
        frame["dedupe_selected"] = True
        frame["dedupe_reason"] = "dedupe disabled"
        return frame

    selected_indices: list[int] = []
    reasons: dict[int, str] = {}
    for worker_id, group in frame.groupby("worker_id", dropna=False, sort=True):
        combined = group[group["zip_role"].eq("worker_combined")]
        split = group[group["zip_role"].eq("worker_split")]
        if policy == "prefer_worker_combined":
            if not combined.empty:
                idx = int(combined.sort_values("hf_path").index[0])
                selected_indices.append(idx)
                reasons[idx] = "selected combined worker ZIP; split ZIPs treated as duplicate worker overlays"
            elif not split.empty:
                for idx in split.sort_values("hf_path").index:
                    selected_indices.append(int(idx))
                    reasons[int(idx)] = "selected split ZIP because no combined worker ZIP exists"
            else:
                idx = int(group.sort_values("hf_path").index[0])
                selected_indices.append(idx)
                reasons[idx] = "selected unknown ZIP role because it is the only worker artifact"
        else:
            if not split.empty:
                for idx in split.sort_values("hf_path").index:
                    selected_indices.append(int(idx))
                    reasons[int(idx)] = "selected split ZIP; combined worker ZIP treated as duplicate overlay"
            elif not combined.empty:
                idx = int(combined.sort_values("hf_path").index[0])
                selected_indices.append(idx)
                reasons[idx] = "selected combined worker ZIP because no split ZIP exists"
            else:
                idx = int(group.sort_values("hf_path").index[0])
                selected_indices.append(idx)
                reasons[idx] = "selected unknown ZIP role because it is the only worker artifact"

    selected = set(selected_indices)
    frame["dedupe_selected"] = frame.index.isin(selected)
    frame["dedupe_reason"] = [
        reasons.get(int(idx), "not selected; duplicate worker overlay under selected dedupe policy")
        for idx in frame.index
    ]
    return frame[frame["dedupe_selected"]].sort_values("hf_path").reset_index(drop=True)


def list_hf_opf_ac_ev_zips(
    repo_id: str = DEFAULT_HF_REPO_ID,
    path_prefix: str = DEFAULT_HF_PATH_PREFIX,
    *,
    token: str | None = None,
    repo_type: str = "model",
) -> pd.DataFrame:
    """List OPF AC-EV label ZIPs on Hugging Face without downloading them."""

    from huggingface_hub import HfApi

    prefix = normalize_hf_path(path_prefix)
    api = HfApi(token=token or None)
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type)
    except Exception:
        fallback = "dataset" if repo_type == "model" else "model"
        files = api.list_repo_files(repo_id=repo_id, repo_type=fallback)
        repo_type = fallback
    rows = []
    for path in files:
        path = normalize_hf_path(path)
        if not path.startswith(prefix) or not path.endswith(".zip"):
            continue
        rows.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "hf_path": path,
                "zip_name": Path(path).name,
                "zip_stem": zip_stem(path),
                "worker_id": worker_id_from_hf_path(path),
            }
        )
    frame = pd.DataFrame(rows).drop_duplicates("hf_path").sort_values("hf_path").reset_index(drop=True)
    return frame


def local_zip_inventory(download_dir: str | Path) -> pd.DataFrame:
    download_dir = Path(download_dir)
    rows = []
    for path in sorted(download_dir.rglob("*.zip")) if download_dir.exists() else []:
        rows.append(
            {
                "local_zip_path": str(path),
                "zip_name": path.name,
                "zip_stem": zip_stem(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path) if path.stat().st_size < 512 * 1024 * 1024 else "",
            }
        )
    return pd.DataFrame(rows)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_hf_zips(
    inventory: pd.DataFrame,
    download_dir: str | Path,
    *,
    token: str | None = None,
    max_files: int | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """Download selected HF ZIPs, reusing existing local files when possible."""

    from huggingface_hub import hf_hub_download

    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    selected = inventory.copy()
    if max_files is not None:
        selected = selected.head(int(max_files)).copy()
    rows: list[dict[str, Any]] = []
    for row in selected.to_dict(orient="records"):
        local_path = download_dir / row["zip_name"]
        reused = local_path.exists() and local_path.stat().st_size > 0 and not force_download
        if not reused:
            downloaded = hf_hub_download(
                repo_id=row["repo_id"],
                repo_type=row.get("repo_type") or "model",
                filename=row["hf_path"],
                token=token or None,
                local_dir=download_dir,
                local_dir_use_symlinks=False,
                force_download=force_download,
            )
            downloaded_path = Path(downloaded)
            if downloaded_path.name != row["zip_name"]:
                local_path = downloaded_path
            elif not local_path.exists():
                local_path = downloaded_path
        rows.append({**row, "local_zip_path": str(local_path), "download_reused": reused, "size_bytes": local_path.stat().st_size})
    return pd.DataFrame(rows)


def extract_zip_overlays(
    zip_manifest: pd.DataFrame,
    extract_dir: str | Path,
    *,
    force: bool = False,
) -> pd.DataFrame:
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for row in zip_manifest.to_dict(orient="records"):
        zip_path = Path(row["local_zip_path"])
        out_dir = extract_dir / zip_path.stem
        marker = out_dir / ".extract_complete.json"
        reused = marker.exists() and not force
        if not reused:
            if out_dir.exists():
                # Leave existing files in place; overwritten members are fine and this avoids
                # an expensive recursive delete on Windows.
                out_dir.mkdir(parents=True, exist_ok=True)
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(out_dir)
            write_json(marker, {"zip_path": str(zip_path), "extracted_at_utc": datetime.now(timezone.utc).isoformat()})
        rows.append({**row, "extract_dir": str(out_dir), "extract_reused": reused})
    return pd.DataFrame(rows)


def discover_opf_ac_ev_dirs(search_roots: list[str | Path]) -> pd.DataFrame:
    """Find directories that contain at least one OPF AC-EV contract parquet."""

    rows = []
    expected = set(EXPECTED_OPF_AC_EV_FILES)
    for root in [Path(p) for p in search_roots]:
        if not root.exists():
            continue
        candidates = {path.parent for name in expected for path in root.rglob(name)}
        for directory in sorted(candidates):
            present = sorted(name for name in expected if (directory / name).exists())
            rows.append(
                {
                    "opf_dir": str(directory),
                    "search_root": str(root),
                    "present_file_count": len(present),
                    "present_files": ";".join(present),
                    "is_complete_contract_dir": len(present) == len(expected),
                }
            )
    return pd.DataFrame(rows).drop_duplicates("opf_dir").sort_values("opf_dir").reset_index(drop=True) if rows else pd.DataFrame()


def _read_parquet_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _parquet_path(output_root: str | Path, file_name: str) -> Path:
    return Path(output_root) / file_name


def _read_aggregated_parquet(root: str | Path, file_name: str, *, columns: list[str] | None = None) -> pd.DataFrame:
    path = _parquet_path(root, file_name)
    if not path.exists():
        return pd.DataFrame()
    if path.is_dir():
        parts = sorted(path.glob("part_*.parquet"))
        if not parts:
            return pd.DataFrame()
        frames = [pd.read_parquet(part, columns=columns) for part in parts]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True, copy=False)
    return pd.read_parquet(path, columns=columns)


def _write_parquet_part(path: Path, frame: pd.DataFrame, part_idx: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path / f"part_{part_idx:05d}.parquet", index=False)


def _prepare_parquet_dataset_path(path: Path) -> None:
    if path.is_file():
        path.unlink()
    elif path.is_dir():
        for part in path.glob("part_*.parquet"):
            part.unlink()
    path.mkdir(parents=True, exist_ok=True)


def aggregate_opf_ac_ev_labels(
    opf_dirs: pd.DataFrame | list[str | Path],
    output_root: str | Path,
    *,
    max_dirs: int | None = None,
    batch_size_dirs: int = 12,
    return_tables: bool = True,
    table_return_max_rows: int = 250_000,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    """Aggregate nested OPF contract parquet files into lake-level tables."""

    if isinstance(opf_dirs, pd.DataFrame):
        dirs = [Path(p) for p in opf_dirs["opf_dir"].astype(str).tolist()]
    else:
        dirs = [Path(p) for p in opf_dirs]
    if max_dirs is not None:
        dirs = dirs[: int(max_dirs)]
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    required = required_columns_by_file()
    manifest_rows: list[dict[str, Any]] = []
    schema_reports: list[dict[str, Any]] = []
    part_counts: dict[str, int] = {name: 0 for name in EXPECTED_OPF_AC_EV_FILES}
    row_counts: dict[str, int] = {name: 0 for name in EXPECTED_OPF_AC_EV_FILES}
    column_counts: dict[str, int] = {name: 0 for name in EXPECTED_OPF_AC_EV_FILES}

    # Stream files by contract type. This avoids retaining every worker parquet
    # in RAM before a single huge concat.
    for file_name in EXPECTED_OPF_AC_EV_FILES:
        part_path = output_root / file_name
        _prepare_parquet_dataset_path(part_path)
        batch_frames: list[pd.DataFrame] = []
        batch_dir_counter = 0
        for directory in dirs:
            path = directory / file_name
            if not path.exists():
                continue
            frame = _read_parquet_if_exists(path)
            report = validate_frame_columns(frame, file_name)
            schema_reports.append({"opf_dir": str(directory), "file_name": file_name, **report})
            if file_name in required:
                for col in required[file_name]:
                    if col not in frame.columns:
                        frame[col] = np.nan
            frame["_source_opf_dir"] = str(directory)
            frame["_source_file"] = file_name
            batch_frames.append(frame)
            batch_dir_counter += 1
            if batch_dir_counter >= max(1, int(batch_size_dirs)):
                batch = pd.concat(batch_frames, ignore_index=True, copy=False)
                _write_parquet_part(part_path, batch, part_counts[file_name])
                row_counts[file_name] += int(len(batch))
                column_counts[file_name] = max(column_counts[file_name], int(len(batch.columns)))
                part_counts[file_name] += 1
                batch_frames.clear()
                batch_dir_counter = 0
        if batch_frames:
            batch = pd.concat(batch_frames, ignore_index=True, copy=False)
            _write_parquet_part(part_path, batch, part_counts[file_name])
            row_counts[file_name] += int(len(batch))
            column_counts[file_name] = max(column_counts[file_name], int(len(batch.columns)))
            part_counts[file_name] += 1
            batch_frames.clear()

    for directory in dirs:
        manifest_row = {"opf_dir": str(directory)}
        for file_name in EXPECTED_OPF_AC_EV_FILES:
            path = directory / file_name
            exists = path.exists()
            manifest_row[f"{file_name}_exists"] = exists
        manifest_rows.append(manifest_row)

    tables: dict[str, pd.DataFrame] = {}
    for file_name in EXPECTED_OPF_AC_EV_FILES:
        key = file_name.replace(".parquet", "")
        if return_tables and row_counts[file_name] <= table_return_max_rows:
            tables[key] = _read_aggregated_parquet(output_root, file_name)
        else:
            tables[key] = pd.DataFrame(columns=list(required.get(file_name, [])))

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(output_root / "opf_ac_ev_aggregate_manifest.csv", index=False)
    schema_report = pd.DataFrame(schema_reports)
    schema_report.to_csv(output_root / "opf_ac_ev_schema_report.csv", index=False)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "opf_dir_count": len(dirs),
        "tables": {
            name.replace(".parquet", ""): {
                "rows": int(row_counts[name]),
                "columns": int(column_counts[name]),
                "parts": int(part_counts[name]),
                "returned_in_memory": bool(return_tables and row_counts[name] <= table_return_max_rows),
            }
            for name in EXPECTED_OPF_AC_EV_FILES
        },
        "schema_pass": bool(schema_report["pass"].all()) if not schema_report.empty and "pass" in schema_report else False,
        "streaming_aggregation": True,
        "batch_size_dirs": int(batch_size_dirs),
    }
    write_json(output_root / "opf_ac_ev_aggregate_report.json", report)
    return tables, manifest, report


def load_aggregated_tables(root: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(root)
    tables: dict[str, pd.DataFrame] = {}
    for file_name in EXPECTED_OPF_AC_EV_FILES:
        key = file_name.replace(".parquet", "")
        tables[key] = _read_aggregated_parquet(root, file_name)
    return tables


def summarize_terminal_by_scenario(terminal: pd.DataFrame) -> pd.DataFrame:
    if terminal.empty:
        return pd.DataFrame()
    group_cols = ["scenario_id"]
    aggregations = {
        "controllable_terminal_id": pd.NamedAgg("controllable_terminal_id", "nunique"),
        "time_index": pd.NamedAgg("time_index", "nunique"),
        "original_ev_p_kw": pd.NamedAgg("original_ev_p_kw", "sum"),
        "optimized_ev_p_kw": pd.NamedAgg("optimized_ev_p_kw", "sum"),
        "ev_cap_kw": pd.NamedAgg("ev_cap_kw", "sum"),
        "served_energy_kwh": pd.NamedAgg("served_energy_kwh", "sum"),
        "unserved_energy_kwh": pd.NamedAgg("unserved_energy_kwh", "sum"),
        "availability_window_active": pd.NamedAgg("availability_window_active", "mean"),
    }
    cols = {k: v for k, v in aggregations.items() if v.column in terminal.columns}
    summary = terminal.groupby(group_cols, dropna=False).agg(**cols).reset_index()
    summary = summary.rename(
        columns={
            "controllable_terminal_id": "terminal_count",
            "time_index": "terminal_time_step_count",
            "original_ev_p_kw": "terminal_original_ev_kw_sum",
            "optimized_ev_p_kw": "terminal_optimized_ev_kw_sum",
            "ev_cap_kw": "terminal_ev_cap_kw_sum",
            "served_energy_kwh": "terminal_served_energy_kwh_sum",
            "unserved_energy_kwh": "terminal_unserved_energy_kwh_sum",
            "availability_window_active": "terminal_availability_active_rate",
        }
    )
    return summary


def summarize_constraints_by_scenario(constraints: pd.DataFrame) -> pd.DataFrame:
    if constraints.empty:
        return pd.DataFrame()
    numeric = [
        "post_control_v_min_pu",
        "post_control_v_max_pu",
        "post_control_max_line_loading_percent",
        "post_control_max_trafo_loading_percent",
        "socp_max_step_slack",
        "post_pf_step_validation_gap",
    ]
    bool_cols = [
        "post_control_pf_converged",
        "voltage_constraints_satisfied",
        "thermal_constraints_satisfied",
        "line_constraints_satisfied",
        "trafo_constraints_satisfied",
    ]
    aggs: dict[str, Any] = {}
    for col in numeric:
        if col in constraints.columns:
            aggs[f"{col}_min"] = pd.NamedAgg(col, "min")
            aggs[f"{col}_max"] = pd.NamedAgg(col, "max")
            aggs[f"{col}_mean"] = pd.NamedAgg(col, "mean")
    for col in bool_cols:
        if col in constraints.columns:
            aggs[f"{col}_rate"] = pd.NamedAgg(col, "mean")
    if not aggs:
        return pd.DataFrame({"scenario_id": constraints["scenario_id"].drop_duplicates()})
    return constraints.groupby("scenario_id", dropna=False).agg(**aggs).reset_index()


def build_scenario_learning_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    schedule = tables.get("opf_ac_schedule_labels", pd.DataFrame()).copy()
    if schedule.empty:
        return pd.DataFrame()
    objective = tables.get("opf_ac_objective_labels", pd.DataFrame()).copy()
    solver = tables.get("opf_ac_solver_status", pd.DataFrame()).copy()
    terminal_summary = summarize_terminal_by_scenario(tables.get("opf_ac_terminal_labels", pd.DataFrame()))
    constraint_summary = summarize_constraints_by_scenario(tables.get("opf_ac_constraint_labels", pd.DataFrame()))
    for frame, suffix in [(objective, "_objective"), (solver, "_solver"), (terminal_summary, ""), (constraint_summary, "")]:
        if frame.empty or "scenario_id" not in frame.columns:
            continue
        use = frame.drop_duplicates("scenario_id").copy()
        duplicate_cols = [c for c in use.columns if c in schedule.columns and c != "scenario_id"]
        if suffix:
            use = use.rename(columns={c: f"{c}{suffix}" for c in duplicate_cols})
        else:
            use = use.drop(columns=duplicate_cols, errors="ignore")
        schedule = schedule.merge(use, on="scenario_id", how="left")
    return schedule


def build_terminal_learning_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    terminal = tables.get("opf_ac_terminal_labels", pd.DataFrame()).copy()
    scenario = build_scenario_learning_table(tables)
    if terminal.empty:
        return pd.DataFrame()
    scenario_cols = [
        "scenario_id",
        "pre_control_primary_class_canonical",
        "pre_control_primary_subclass",
        "pre_control_v_min_pu",
        "pre_control_v_max_pu",
        "pre_control_max_line_loading_percent",
        "pre_control_max_trafo_loading_percent",
        "total_original_ev_kwh",
        "solver_status_detail",
        "valid_for_regression",
        "valid_for_policy_training",
    ]
    available = [c for c in scenario_cols if c in scenario.columns]
    if available:
        terminal = terminal.merge(scenario[available].drop_duplicates("scenario_id"), on="scenario_id", how="left", suffixes=("", "_scenario"))
    return terminal


def clean_learning_tables(
    scenario_table: pd.DataFrame,
    terminal_table: pd.DataFrame,
    *,
    energy_tolerance_kwh: float = 1e-3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    scenario = scenario_table.copy()
    terminal = terminal_table.copy()
    report: dict[str, Any] = {
        "scenario_input_rows": int(len(scenario)),
        "terminal_input_rows": int(len(terminal)),
    }
    if not scenario.empty:
        scenario["regression_eligible"] = scenario.get("valid_for_regression", False).fillna(False).astype(bool)
        if "energy_conservation_error_kwh" in scenario.columns:
            scenario["energy_accounting_ok"] = scenario["energy_conservation_error_kwh"].abs().fillna(np.inf) <= energy_tolerance_kwh
        else:
            scenario["energy_accounting_ok"] = False
        scenario["policy_eligible"] = scenario.get("valid_for_policy_training", False).fillna(False).astype(bool)
        scenario["status_eligible"] = scenario.get("valid_for_status_classification", True).fillna(True).astype(bool)
    if not terminal.empty:
        terminal["regression_eligible"] = terminal.get("valid_for_regression", False).fillna(False).astype(bool)
        terminal["policy_eligible"] = terminal.get("valid_for_policy_training", False).fillna(False).astype(bool)
        required_numeric = ["original_ev_p_kw", "optimized_ev_p_kw", "ev_cap_kw", "time_index"]
        terminal["terminal_numeric_ok"] = terminal[[c for c in required_numeric if c in terminal.columns]].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        if "energy_conservation_satisfied" in terminal.columns:
            terminal["energy_accounting_ok"] = terminal["energy_conservation_satisfied"].fillna(False).astype(bool)
        else:
            terminal["energy_accounting_ok"] = True
    report.update(
        {
            "scenario_regression_rows": int(scenario.get("regression_eligible", pd.Series(dtype=bool)).sum()),
            "scenario_policy_rows": int(scenario.get("policy_eligible", pd.Series(dtype=bool)).sum()),
            "terminal_regression_rows": int(terminal.get("regression_eligible", pd.Series(dtype=bool)).sum()),
            "terminal_policy_rows": int(terminal.get("policy_eligible", pd.Series(dtype=bool)).sum()),
        }
    )
    return scenario, terminal, report


def _bool_series(frame: pd.DataFrame, column: str, default: bool) -> pd.Series:
    if column in frame.columns:
        return frame[column].fillna(default).astype(bool)
    return pd.Series(default, index=frame.index, dtype=bool)


def _parquet_dataset_columns(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        return []
    import pyarrow.dataset as ds

    return list(ds.dataset(str(path), format="parquet").schema.names)


def _iter_parquet_dataset_batches(
    path: str | Path,
    *,
    columns: list[str] | None = None,
    batch_size: int = 100_000,
):
    path = Path(path)
    if not path.exists():
        return
    import pyarrow.dataset as ds

    dataset = ds.dataset(str(path), format="parquet")
    available = list(dataset.schema.names)
    use_columns = [col for col in (columns or available) if col in available]
    if not use_columns:
        return
    for batch in dataset.to_batches(columns=use_columns, batch_size=int(batch_size)):
        yield batch.to_pandas()


def _parquet_part_paths(path: str | Path) -> list[Path]:
    path = Path(path)
    if not path.exists():
        return []
    if path.is_file():
        return [path]
    return sorted(part for part in path.rglob("*.parquet") if part.is_file())


def _select_evenly_spaced_parts(parts: list[Path], max_parts: int | None) -> list[Path]:
    if max_parts is None or int(max_parts) <= 0 or len(parts) <= int(max_parts):
        return parts
    indices = np.linspace(0, len(parts) - 1, num=int(max_parts), dtype=int)
    return [parts[int(index)] for index in np.unique(indices)]


def _sample_informative_terminal_rows(frame: pd.DataFrame, n: int, *, random_state: int) -> pd.DataFrame:
    if len(frame) <= int(n):
        return frame
    if int(n) <= 0:
        return frame.head(0)
    def numeric_series(column: str) -> pd.Series:
        if column not in frame.columns:
            return pd.Series(0.0, index=frame.index)
        return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    original = numeric_series("original_ev_p_kw")
    optimized = numeric_series("optimized_ev_p_kw")
    ev_cap = numeric_series("ev_cap_kw")
    delta = (optimized - original).abs()
    changed = delta > 1e-4
    active = original.abs().gt(1e-6) | optimized.abs().gt(1e-6) | ev_cap.abs().gt(1e-6)

    quotas = {
        "changed": int(np.ceil(n * 0.45)),
        "active": int(np.ceil(n * 0.40)),
    }
    selected_indices: list[Any] = []
    used: set[Any] = set()
    for mask, quota, seed_offset in [
        (changed, quotas["changed"], 11),
        (active & ~changed, quotas["active"], 23),
    ]:
        candidates = frame.loc[mask & ~frame.index.isin(used)]
        if candidates.empty or quota <= 0:
            continue
        take = min(int(quota), int(n) - len(selected_indices), len(candidates))
        if take <= 0:
            continue
        picked = candidates.sample(n=take, random_state=random_state + seed_offset) if len(candidates) > take else candidates
        selected_indices.extend(picked.index.tolist())
        used.update(picked.index.tolist())
    remaining = int(n) - len(selected_indices)
    if remaining > 0:
        rest = frame.loc[~frame.index.isin(used)]
        if not rest.empty:
            picked = rest.sample(n=min(remaining, len(rest)), random_state=random_state + 37) if len(rest) > remaining else rest
            selected_indices.extend(picked.index.tolist())
    return frame.loc[selected_indices].sample(frac=1.0, random_state=random_state + 53).reset_index(drop=True)


def _read_parquet_dataset_part_stratified_sample(
    path: str | Path,
    *,
    max_rows: int,
    columns: list[str] | None = None,
    filter_regression_eligible: bool = False,
    prefer_informative: bool = False,
    max_parts: int | None = None,
    random_state: int = 20260615,
) -> pd.DataFrame:
    parts = _select_evenly_spaced_parts(_parquet_part_paths(path), max_parts)
    if not parts:
        return pd.DataFrame()
    available = set(_parquet_dataset_columns(path))
    use_columns = [col for col in (columns or sorted(available)) if col in available]
    if not use_columns:
        return pd.DataFrame()
    per_part = max(1, int(np.ceil(int(max_rows) / max(1, len(parts)))))
    sampled_parts: list[pd.DataFrame] = []
    for part_idx, part in enumerate(parts):
        try:
            chunk = pd.read_parquet(part, columns=use_columns)
        except Exception:
            continue
        if chunk.empty:
            continue
        if filter_regression_eligible and "valid_for_regression" in chunk.columns:
            chunk = chunk[chunk["valid_for_regression"].fillna(False).astype(bool)]
        if chunk.empty:
            continue
        take = min(per_part, len(chunk))
        if prefer_informative:
            sampled = _sample_informative_terminal_rows(chunk, take, random_state=random_state + part_idx)
        else:
            sampled = chunk.sample(n=take, random_state=random_state + part_idx) if len(chunk) > take else chunk
        sampled_parts.append(sampled.reset_index(drop=True))
    if not sampled_parts:
        return pd.DataFrame(columns=use_columns)
    result = pd.concat(sampled_parts, ignore_index=True)
    if len(result) > int(max_rows):
        if prefer_informative:
            result = _sample_informative_terminal_rows(result, int(max_rows), random_state=random_state + 101)
        else:
            result = result.sample(n=int(max_rows), random_state=random_state + 101).reset_index(drop=True)
    return result.reset_index(drop=True)


def read_parquet_dataset_sample(
    path: str | Path,
    *,
    max_rows: int | None = None,
    columns: list[str] | None = None,
    batch_size: int = 100_000,
    sample_strategy: str = "head",
    filter_regression_eligible: bool = False,
    prefer_informative: bool = False,
    max_parts: int | None = None,
    random_state: int = 20260615,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    if max_rows is None:
        return pd.read_parquet(path, columns=columns)
    if sample_strategy == "part_stratified":
        return _read_parquet_dataset_part_stratified_sample(
            path,
            max_rows=int(max_rows),
            columns=columns,
            filter_regression_eligible=filter_regression_eligible,
            prefer_informative=prefer_informative,
            max_parts=max_parts,
            random_state=random_state,
        )
    parts: list[pd.DataFrame] = []
    remaining = int(max_rows)
    for chunk in _iter_parquet_dataset_batches(path, columns=columns, batch_size=min(batch_size, max(1, remaining))) or []:
        if chunk.empty:
            continue
        if filter_regression_eligible and "valid_for_regression" in chunk.columns:
            chunk = chunk[chunk["valid_for_regression"].fillna(False).astype(bool)]
            if chunk.empty:
                continue
        take = chunk.head(remaining)
        parts.append(take)
        remaining -= int(len(take))
        if remaining <= 0:
            break
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summarize_terminal_by_scenario_from_parquet(
    terminal_path: str | Path,
    *,
    batch_size: int = 100_000,
) -> pd.DataFrame:
    terminal_path = Path(terminal_path)
    if not terminal_path.exists():
        return pd.DataFrame()
    wanted = [
        "scenario_id",
        "controllable_terminal_id",
        "time_index",
        "original_ev_p_kw",
        "optimized_ev_p_kw",
        "ev_cap_kw",
        "served_energy_kwh",
        "unserved_energy_kwh",
        "availability_window_active",
    ]
    terminal_ids: dict[str, set[str]] = defaultdict(set)
    time_indices: dict[str, set[int]] = defaultdict(set)
    sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[str, int] = defaultdict(int)
    availability_sum: dict[str, float] = defaultdict(float)
    availability_count: dict[str, int] = defaultdict(int)

    for chunk in _iter_parquet_dataset_batches(terminal_path, columns=wanted, batch_size=batch_size) or []:
        if chunk.empty or "scenario_id" not in chunk.columns:
            continue
        chunk["scenario_id"] = chunk["scenario_id"].astype(str)
        for scenario_id, part in chunk.groupby("scenario_id", dropna=False):
            sid = str(scenario_id)
            counts[sid] += int(len(part))
            if "controllable_terminal_id" in part.columns:
                terminal_ids[sid].update(part["controllable_terminal_id"].dropna().astype(str).tolist())
            if "time_index" in part.columns:
                time_indices[sid].update(pd.to_numeric(part["time_index"], errors="coerce").dropna().astype(int).tolist())
            for col in ["original_ev_p_kw", "optimized_ev_p_kw", "ev_cap_kw", "served_energy_kwh", "unserved_energy_kwh"]:
                if col in part.columns:
                    sums[sid][col] += float(pd.to_numeric(part[col], errors="coerce").fillna(0.0).sum())
            if "availability_window_active" in part.columns:
                values = pd.to_numeric(part["availability_window_active"], errors="coerce").dropna()
                availability_sum[sid] += float(values.sum())
                availability_count[sid] += int(len(values))

    rows = []
    for sid in sorted(counts):
        active_count = availability_count.get(sid, 0)
        rows.append(
            {
                "scenario_id": sid,
                "terminal_count": len(terminal_ids.get(sid, set())),
                "terminal_time_step_count": len(time_indices.get(sid, set())),
                "terminal_original_ev_kw_sum": sums[sid].get("original_ev_p_kw", 0.0),
                "terminal_optimized_ev_kw_sum": sums[sid].get("optimized_ev_p_kw", 0.0),
                "terminal_ev_cap_kw_sum": sums[sid].get("ev_cap_kw", 0.0),
                "terminal_served_energy_kwh_sum": sums[sid].get("served_energy_kwh", 0.0),
                "terminal_unserved_energy_kwh_sum": sums[sid].get("unserved_energy_kwh", 0.0),
                "terminal_availability_active_rate": availability_sum.get(sid, 0.0) / active_count if active_count else np.nan,
                "terminal_row_count": counts[sid],
            }
        )
    return pd.DataFrame(rows)


def build_scenario_learning_table_from_aggregated_root(aggregated_root: str | Path) -> pd.DataFrame:
    aggregated_root = Path(aggregated_root)
    tables = {
        "opf_ac_schedule_labels": _read_aggregated_parquet(aggregated_root, "opf_ac_schedule_labels.parquet"),
        "opf_ac_objective_labels": _read_aggregated_parquet(aggregated_root, "opf_ac_objective_labels.parquet"),
        "opf_ac_solver_status": _read_aggregated_parquet(aggregated_root, "opf_ac_solver_status.parquet"),
        "opf_ac_constraint_labels": _read_aggregated_parquet(aggregated_root, "opf_ac_constraint_labels.parquet"),
        "opf_ac_terminal_labels": pd.DataFrame(),
    }
    scenario = build_scenario_learning_table(tables)
    terminal_summary = summarize_terminal_by_scenario_from_parquet(aggregated_root / "opf_ac_terminal_labels.parquet")
    if not scenario.empty and not terminal_summary.empty:
        duplicate_cols = [col for col in terminal_summary.columns if col in scenario.columns and col != "scenario_id"]
        scenario = scenario.merge(terminal_summary.drop(columns=duplicate_cols, errors="ignore"), on="scenario_id", how="left")
    return scenario


def write_terminal_learning_table_from_aggregated_root(
    aggregated_root: str | Path,
    scenario_table: pd.DataFrame,
    output_root: str | Path,
    *,
    batch_size: int = 100_000,
    preview_rows: int = 1_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    aggregated_root = Path(aggregated_root)
    output_path = Path(output_root) / "terminal_learning_table.parquet"
    _prepare_parquet_dataset_path(output_path)
    terminal_path = aggregated_root / "opf_ac_terminal_labels.parquet"
    available = _parquet_dataset_columns(terminal_path)
    base_columns = [
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "solver_status_detail",
        "availability_model",
        "valid_for_regression",
        "valid_for_policy_training",
        "controllable_terminal_id",
        "time_index",
        "original_ev_p_kw",
        "optimized_ev_p_kw",
        "optimized_ev_q_kvar",
        "ev_cap_kw",
        "served_energy_kwh",
        "unserved_energy_kwh",
        "availability_window_active",
        "session_window_enforced",
        "energy_conservation_satisfied",
    ]
    read_columns = [col for col in base_columns if col in available]
    scenario_cols = [
        "scenario_id",
        "pre_control_primary_class_canonical",
        "pre_control_primary_subclass",
        "pre_control_v_min_pu",
        "pre_control_v_max_pu",
        "pre_control_max_line_loading_percent",
        "pre_control_max_trafo_loading_percent",
        "total_original_ev_kwh",
    ]
    if "valid_for_regression" not in read_columns:
        scenario_cols.append("valid_for_regression")
    if "valid_for_policy_training" not in read_columns:
        scenario_cols.append("valid_for_policy_training")
    if "solver_status_detail" not in read_columns:
        scenario_cols.append("solver_status_detail")
    merge_cols = [col for col in scenario_cols if col in scenario_table.columns]
    scenario_merge = scenario_table[merge_cols].drop_duplicates("scenario_id") if merge_cols else pd.DataFrame()

    part_idx = 0
    row_count = 0
    preview_parts: list[pd.DataFrame] = []
    for chunk in _iter_parquet_dataset_batches(terminal_path, columns=read_columns, batch_size=batch_size) or []:
        if chunk.empty:
            continue
        if not scenario_merge.empty and "scenario_id" in chunk.columns:
            add_cols = [col for col in scenario_merge.columns if col == "scenario_id" or col not in chunk.columns]
            chunk = chunk.merge(scenario_merge[add_cols], on="scenario_id", how="left")
        chunk["regression_eligible"] = _bool_series(chunk, "valid_for_regression", False)
        chunk["policy_eligible"] = _bool_series(chunk, "valid_for_policy_training", False)
        required_numeric = ["original_ev_p_kw", "optimized_ev_p_kw", "ev_cap_kw", "time_index"]
        present_numeric = [col for col in required_numeric if col in chunk.columns]
        chunk["terminal_numeric_ok"] = chunk[present_numeric].replace([np.inf, -np.inf], np.nan).notna().all(axis=1) if present_numeric else False
        chunk["energy_accounting_ok"] = _bool_series(chunk, "energy_conservation_satisfied", True)
        _write_parquet_part(output_path, chunk, part_idx)
        row_count += int(len(chunk))
        part_idx += 1
        if sum(len(part) for part in preview_parts) < preview_rows:
            preview_parts.append(chunk.head(max(0, preview_rows - sum(len(part) for part in preview_parts))))
    preview = pd.concat(preview_parts, ignore_index=True) if preview_parts else pd.DataFrame()
    report = {
        "terminal_input_rows": int(row_count),
        "terminal_parts": int(part_idx),
        "terminal_regression_rows_preview": int(preview.get("regression_eligible", pd.Series(dtype=bool)).sum()),
        "terminal_policy_rows_preview": int(preview.get("policy_eligible", pd.Series(dtype=bool)).sum()),
        "terminal_learning_table_path": str(output_path),
        "streamed": True,
    }
    return preview, report


TERMINAL_LEARNING_REQUIRED_COLUMNS = [
    "scenario_id",
    "optimized_ev_p_kw",
    "original_ev_p_kw",
    "ev_cap_kw",
    "time_index",
]


def terminal_learning_table_has_required_columns(path: str | Path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        if path.is_dir():
            columns = set(_parquet_dataset_columns(path))
        else:
            import pyarrow.parquet as pq

            columns = set(pq.read_schema(path).names)
    except Exception:
        try:
            sample = read_parquet_dataset_sample(path, max_rows=1)
            columns = set(sample.columns)
        except Exception:
            return False
    return set(TERMINAL_LEARNING_REQUIRED_COLUMNS).issubset(columns)


def build_terminal_learning_sample_from_aggregated_root(
    aggregated_root: str | Path,
    scenario_table: pd.DataFrame,
    *,
    max_rows: int | None = 100_000,
    batch_size: int = 50_000,
    sample_strategy: str = "head",
    filter_regression_eligible: bool = False,
    prefer_informative: bool = False,
    max_parts: int | None = None,
    random_state: int = 20260615,
) -> pd.DataFrame:
    """Build an in-memory terminal learning sample from raw aggregated labels.

    This is a fast recovery path when a full derived
    `terminal_learning_table.parquet` was written stale/empty. It avoids
    rewriting tens of millions of rows just to start a smoke/canary training run.
    """

    aggregated_root = Path(aggregated_root)
    terminal_path = aggregated_root / "opf_ac_terminal_labels.parquet"
    if not terminal_path.exists():
        return pd.DataFrame()
    base_columns = [
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "solver_status_detail",
        "availability_model",
        "valid_for_regression",
        "valid_for_policy_training",
        "controllable_terminal_id",
        "time_index",
        "original_ev_p_kw",
        "optimized_ev_p_kw",
        "optimized_ev_q_kvar",
        "ev_cap_kw",
        "served_energy_kwh",
        "unserved_energy_kwh",
        "availability_window_active",
        "session_window_enforced",
        "energy_conservation_satisfied",
    ]
    terminal = read_parquet_dataset_sample(
        terminal_path,
        max_rows=max_rows,
        columns=base_columns,
        batch_size=batch_size,
        sample_strategy=sample_strategy,
        filter_regression_eligible=filter_regression_eligible,
        prefer_informative=prefer_informative,
        max_parts=max_parts,
        random_state=random_state,
    )
    if terminal.empty:
        return terminal
    scenario_cols = [
        "scenario_id",
        "pre_control_primary_class_canonical",
        "pre_control_primary_subclass",
        "pre_control_v_min_pu",
        "pre_control_v_max_pu",
        "pre_control_max_line_loading_percent",
        "pre_control_max_trafo_loading_percent",
        "total_original_ev_kwh",
        "valid_for_regression",
        "valid_for_policy_training",
        "solver_status_detail",
    ]
    merge_cols = [col for col in scenario_cols if col in scenario_table.columns]
    if merge_cols and "scenario_id" in terminal.columns:
        scenario_merge = scenario_table[merge_cols].drop_duplicates("scenario_id")
        add_cols = [col for col in scenario_merge.columns if col == "scenario_id" or col not in terminal.columns]
        terminal = terminal.merge(scenario_merge[add_cols], on="scenario_id", how="left")
    terminal["regression_eligible"] = _bool_series(terminal, "valid_for_regression", False)
    terminal["policy_eligible"] = _bool_series(terminal, "valid_for_policy_training", False)
    present_numeric = [col for col in ["original_ev_p_kw", "optimized_ev_p_kw", "ev_cap_kw", "time_index"] if col in terminal.columns]
    terminal["terminal_numeric_ok"] = terminal[present_numeric].replace([np.inf, -np.inf], np.nan).notna().all(axis=1) if present_numeric else False
    terminal["energy_accounting_ok"] = _bool_series(terminal, "energy_conservation_satisfied", True)
    return terminal


def build_learning_tables_from_aggregated_root(
    aggregated_root: str | Path,
    output_root: str | Path,
    *,
    terminal_batch_size: int = 100_000,
    terminal_preview_rows: int = 1_000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    scenario = build_scenario_learning_table_from_aggregated_root(aggregated_root)
    scenario, _terminal_empty, scenario_cleaning = clean_learning_tables(scenario, pd.DataFrame())
    scenario.to_parquet(output_root / "scenario_learning_table.parquet", index=False)
    terminal_preview, terminal_report = write_terminal_learning_table_from_aggregated_root(
        aggregated_root,
        scenario,
        output_root,
        batch_size=terminal_batch_size,
        preview_rows=terminal_preview_rows,
    )
    report = {
        **scenario_cleaning,
        **terminal_report,
        "scenario_learning_table_path": str(output_root / "scenario_learning_table.parquet"),
    }
    write_json(output_root / "cleaning_report.json", report)
    return scenario, terminal_preview, report


def safe_feature_columns(frame: pd.DataFrame, preferred: list[str]) -> list[str]:
    columns: list[str] = []
    for col in preferred:
        if col not in frame.columns or col in TARGET_COLUMNS or col in POST_SOLVER_FEATURE_COLUMNS:
            continue
        if any(col.startswith(prefix) for prefix in LEAKAGE_PREFIXES):
            continue
        if not frame[col].notna().any():
            continue
        columns.append(col)
    return columns


def write_dataset_artifacts(
    output_root: str | Path,
    scenario_table: pd.DataFrame,
    terminal_table: pd.DataFrame,
    report: dict[str, Any],
) -> None:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    scenario_table.to_parquet(output_root / "scenario_learning_table.parquet", index=False)
    terminal_table.to_parquet(output_root / "terminal_learning_table.parquet", index=False)
    write_json(output_root / "cleaning_report.json", report)


@dataclass(frozen=True)
class RunMode:
    max_hf_zips: int | None
    max_terminal_rows: int | None
    neural_epochs: int


RUN_MODES: dict[str, RunMode] = {
    "smoke": RunMode(max_hf_zips=2, max_terminal_rows=5000, neural_epochs=1),
    "canary": RunMode(max_hf_zips=40, max_terminal_rows=100000, neural_epochs=5),
    "full": RunMode(max_hf_zips=None, max_terminal_rows=None, neural_epochs=30),
}
