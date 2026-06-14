from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild"
OUT_PATH = DOC_DIR / "42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md"


def _try_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w.+/%-]+\b", text))


def _load_manifest_summaries() -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    try:
        import pandas as pd
    except Exception:
        return summaries

    dataset_root = (
        ROOT
        / "data"
        / "digital_twin_outputs"
        / "training_datasets"
        / "v3_empirical_balanced_plus_older_v3"
        / "20260603T_strict_primary_20942"
    )
    run_root = (
        ROOT
        / "data"
        / "digital_twin_outputs"
        / "surrogate_outputs"
        / "temporal_pf_opf"
        / "runs"
        / "temporal_pf_opf_full_20260603T025502Z"
    )
    pointer = dataset_root.parent / "latest_balanced_training_dataset.json"

    summaries["pointer"] = _try_read_json(pointer)
    summaries["dataset_root"] = str(dataset_root)
    summaries["run_root"] = str(run_root)

    manifest_specs = {
        "balanced_temporal": dataset_root / "balanced_temporal_sequence_manifest.parquet",
        "balanced_static": dataset_root / "balanced_static_graph_manifest.parquet",
        "classification_pool": dataset_root / "classification_only_manifest.parquet",
        "all_temporal_candidates": dataset_root / "temporal_sequence_manifest_all_candidates.parquet",
    }
    for key, path in manifest_specs.items():
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        entry: dict[str, Any] = {"rows": int(len(df)), "columns": list(df.columns)}
        for col in [
            "primary_class",
            "worst_primary_class",
            "primary_subclass",
            "worst_primary_subclass",
            "source_group",
            "split",
        ]:
            if col in df.columns:
                entry[col] = {
                    str(k): int(v)
                    for k, v in df[col].value_counts(dropna=False).to_dict().items()
                }
        summaries[key] = entry

    baseline_path = run_root / "temporal_statistical_baseline_metrics.csv"
    if baseline_path.exists():
        df = pd.read_csv(baseline_path)
        cols = [
            "model_name",
            "graph_v_min_pu_mae",
            "graph_max_line_loading_percent_mae",
            "graph_max_trafo_loading_percent_mae",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "near_f1",
            "violation_recall",
            "false_safe_rate",
        ]
        summaries["statistical_baselines"] = df[[c for c in cols if c in df.columns]].to_dict(
            orient="records"
        )

    histories: dict[str, Any] = {}
    for history in run_root.glob("*_history.csv"):
        df = pd.read_csv(history)
        model = history.name.replace("_history.csv", "")
        if df.empty:
            continue
        entry: dict[str, Any] = {
            "epochs_recorded": int(len(df)),
            "last_epoch": int(df["epoch"].iloc[-1]) if "epoch" in df.columns else int(len(df)),
            "last": {},
            "best": {},
        }
        metric_direction = {
            "train_loss": "min",
            "graph_v_min_pu_mae": "min",
            "graph_max_line_loading_percent_mae": "min",
            "graph_max_trafo_loading_percent_mae": "min",
            "graph_stress_score_mae": "min",
            "accuracy": "max",
            "balanced_accuracy": "max",
            "macro_f1": "max",
            "near_f1": "max",
            "violation_recall": "max",
            "false_safe_rate": "min",
        }
        for metric, direction in metric_direction.items():
            if metric not in df.columns:
                continue
            series = df[metric]
            idx = series.idxmin() if direction == "min" else series.idxmax()
            entry["last"][metric] = float(series.iloc[-1])
            entry["best"][metric] = {
                "epoch": int(df.loc[idx, "epoch"]) if "epoch" in df.columns else int(idx + 1),
                "value": float(series.loc[idx]),
            }
        histories[model] = entry
    summaries["torch_histories"] = histories

    checkpoint_status: dict[str, Any] = {}
    for status_path in run_root.glob("*_checkpoint_status.json"):
        checkpoint_status[status_path.name] = _try_read_json(status_path)
    summaries["checkpoint_status"] = checkpoint_status
    summaries.update(_collect_training_inventory())

    return summaries


def _fmt_counts(counts: dict[str, Any] | None) -> str:
    if not counts:
        return "not available"
    parts = [f"{key}: {value:,}" for key, value in counts.items()]
    return "; ".join(parts)


def _rel(path: str | Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(path)


def _fmt_number(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        return f"{value:.6f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "No rows were available at generation time.\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        clean = []
        for value in row:
            text = _fmt_number(value).replace("|", "\\|").replace("\n", " ")
            clean.append(text)
        lines.append("| " + " | ".join(clean) + " |")
    return "\n".join(lines) + "\n"


def _dir_stats(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"file_count": 0, "size_mb": 0.0}
    total = 0
    files = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for filename in filenames:
            file_path = Path(dirpath) / filename
            try:
                total += file_path.stat().st_size
                files += 1
            except OSError:
                continue
    return {"file_count": files, "size_mb": total / (1024 * 1024)}


def _read_parquet_counts(path: Path) -> dict[str, Any]:
    try:
        import pandas as pd

        df = pd.read_parquet(path)
    except Exception:
        return {}
    out: dict[str, Any] = {"rows": int(len(df))}
    for col in ("primary_class", "worst_primary_class", "primary_subclass", "worst_primary_subclass", "source_group", "split"):
        if col in df.columns:
            out[col] = {str(k): int(v) for k, v in df[col].value_counts(dropna=False).to_dict().items()}
    return out


def _history_summary(path: Path) -> dict[str, Any]:
    try:
        import pandas as pd

        df = pd.read_csv(path)
    except Exception:
        return {}
    if df.empty:
        return {"rows": 0}
    metrics = [
        "train_loss",
        "graph_v_min_pu_mae",
        "graph_max_line_loading_percent_mae",
        "graph_max_trafo_loading_percent_mae",
        "macro_f1",
        "near_f1",
        "violation_recall",
        "false_safe_rate",
    ]
    directions = {
        "train_loss": "min",
        "graph_v_min_pu_mae": "min",
        "graph_max_line_loading_percent_mae": "min",
        "graph_max_trafo_loading_percent_mae": "min",
        "macro_f1": "max",
        "near_f1": "max",
        "violation_recall": "max",
        "false_safe_rate": "min",
    }
    out: dict[str, Any] = {
        "rows": int(len(df)),
        "last_epoch": int(df["epoch"].iloc[-1]) if "epoch" in df.columns else int(len(df)),
        "last": {},
        "best": {},
    }
    for metric in metrics:
        if metric not in df.columns:
            continue
        series = df[metric]
        idx = series.idxmin() if directions[metric] == "min" else series.idxmax()
        out["last"][metric] = float(series.iloc[-1])
        out["best"][metric] = {
            "epoch": int(df.loc[idx, "epoch"]) if "epoch" in df.columns else int(idx + 1),
            "value": float(series.loc[idx]),
        }
    return out


def _checkpoint_model_name(path: Path) -> str:
    name = path.name
    for suffix in ("_latest.pt", "_best.pt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    match = re.match(r"(.+)_interrupted_epoch_\d+\.pt$", name)
    if match:
        return match.group(1)
    match = re.match(r"(.+)_epoch_\d+\.pt$", name)
    if match:
        return match.group(1)
    return ""


def _checkpoint_epoch(path: Path) -> int | None:
    match = re.search(r"_(?:interrupted_epoch|epoch)_(\d+)\.pt$", path.name)
    if match:
        return int(match.group(1))
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        return int(payload.get("epoch")) if payload.get("epoch") is not None else None
    except Exception:
        return None


def _read_metric_summary(path: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd

        df = pd.read_csv(path)
    except Exception:
        return []
    preferred = [
        "model_name",
        "family",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "near_f1",
        "violation_recall",
        "false_safe_rate",
        "node_voltage_mae",
        "edge_loading_mae",
        "graph_v_min_pu_mae",
        "graph_max_line_loading_percent_mae",
        "graph_max_trafo_loading_percent_mae",
    ]
    cols = [col for col in preferred if col in df.columns]
    return df[cols].head(20).to_dict(orient="records") if cols else []


def _collect_training_inventory() -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    output_root = ROOT / "data" / "digital_twin_outputs" / "surrogate_outputs"
    training_root = ROOT / "data" / "digital_twin_outputs" / "training_datasets" / "v3_empirical_balanced_plus_older_v3"

    datasets: list[dict[str, Any]] = []
    if training_root.exists():
        for dataset_dir in sorted([path for path in training_root.iterdir() if path.is_dir()], key=lambda path: path.stat().st_mtime, reverse=True):
            stats = _dir_stats(dataset_dir)
            record = {
                "name": dataset_dir.name,
                "path": _rel(dataset_dir),
                **stats,
                "mtime_utc": datetime.fromtimestamp(dataset_dir.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
            for manifest_name in ("balanced_temporal_sequence_manifest.parquet", "balanced_static_graph_manifest.parquet", "classification_only_manifest.parquet", "temporal_sequence_manifest_all_candidates.parquet"):
                manifest_path = dataset_dir / manifest_name
                if manifest_path.exists():
                    record[manifest_name] = _read_parquet_counts(manifest_path)
            report = _try_read_json(dataset_dir / "balanced_dataset_report.json")
            if report:
                record["report_keys"] = sorted(report.keys())
            datasets.append(record)
    inventory["dataset_snapshots"] = datasets

    runs: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for family_root in (output_root / "pf_opf_v2" / "runs", output_root / "temporal_pf_opf" / "runs"):
        if not family_root.exists():
            continue
        for run_root in sorted([path for path in family_root.iterdir() if path.is_dir()], key=lambda path: path.stat().st_mtime, reverse=True):
            stats = _dir_stats(run_root)
            checkpoints = sorted((run_root / "checkpoints").glob("*.pt")) if (run_root / "checkpoints").exists() else []
            histories = sorted(run_root.glob("*_history.csv"))
            metrics = sorted(run_root.glob("*metrics*.csv")) + sorted(run_root.glob("*scoreboard*.csv"))
            cache_reports = []
            for report_path in (
                run_root / "cache" / "temporal_sequence_cache_report.json",
                run_root / "cache" / "graph_cache_report.json",
                run_root / "temporal_cache_build_report.json",
                run_root / "graph_cache_report.json",
            ):
                if report_path.exists():
                    cache_reports.append({"name": report_path.name, "payload": _try_read_json(report_path)})
            runs.append(
                {
                    "family": family_root.parent.name,
                    "run_name": run_root.name,
                    "path": _rel(run_root),
                    **stats,
                    "checkpoint_count": len(checkpoints),
                    "history_count": len(histories),
                    "metric_count": len(metrics),
                    "metrics": [path.name for path in metrics],
                    "histories": [path.name for path in histories],
                    "cache_reports": cache_reports,
                    "mtime_utc": datetime.fromtimestamp(run_root.stat().st_mtime, tz=timezone.utc).isoformat(),
                }
            )
            for checkpoint in checkpoints:
                checkpoint_rows.append(
                    {
                        "family": family_root.parent.name,
                        "run_name": run_root.name,
                        "model_name": _checkpoint_model_name(checkpoint),
                        "checkpoint": checkpoint.name,
                        "epoch": _checkpoint_epoch(checkpoint),
                        "size_kb": checkpoint.stat().st_size / 1024,
                        "mtime_utc": datetime.fromtimestamp(checkpoint.stat().st_mtime, tz=timezone.utc).isoformat(),
                    }
                )
            for history in histories:
                summary = _history_summary(history)
                history_rows.append(
                    {
                        "family": family_root.parent.name,
                        "run_name": run_root.name,
                        "model_name": history.name.replace("_history.csv", ""),
                        "history": history.name,
                        **summary,
                    }
                )
            for metric in metrics:
                metric_rows.append(
                    {
                        "family": family_root.parent.name,
                        "run_name": run_root.name,
                        "metric_file": metric.name,
                        "rows": _read_metric_summary(metric),
                    }
                )
    inventory["run_inventory"] = runs
    inventory["checkpoint_inventory"] = sorted(checkpoint_rows, key=lambda row: row.get("mtime_utc", ""), reverse=True)
    inventory["history_inventory"] = sorted(history_rows, key=lambda row: (row.get("run_name", ""), row.get("model_name", "")))
    inventory["metric_inventory"] = metric_rows

    cache_root = output_root / "temporal_pf_opf" / "cache"
    cache_snapshots: list[dict[str, Any]] = []
    if cache_root.exists():
        for cache_dir in sorted([path for path in cache_root.iterdir() if path.is_dir()], key=lambda path: path.stat().st_mtime, reverse=True):
            stats = _dir_stats(cache_dir)
            manifest_path = cache_dir / "temporal_sequence_cache_manifest.csv"
            manifest_rows = None
            if manifest_path.exists():
                try:
                    import pandas as pd

                    manifest_rows = int(len(pd.read_csv(manifest_path, usecols=["sequence_id"])))
                except Exception:
                    manifest_rows = None
            cache_snapshots.append(
                {
                    "name": cache_dir.name,
                    "path": _rel(cache_dir),
                    **stats,
                    "manifest_rows": manifest_rows,
                    "mtime_utc": datetime.fromtimestamp(cache_dir.stat().st_mtime, tz=timezone.utc).isoformat(),
                }
            )
    inventory["temporal_cache_snapshots"] = cache_snapshots
    return inventory


def _metric_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No metrics were available at generation time.\n"
    preferred = [
        "model_name",
        "graph_v_min_pu_mae",
        "graph_max_line_loading_percent_mae",
        "graph_max_trafo_loading_percent_mae",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "near_f1",
        "violation_recall",
        "false_safe_rate",
    ]
    header = "| " + " | ".join(preferred) + " |"
    sep = "| " + " | ".join(["---"] * len(preferred)) + " |"
    lines = [header, sep]
    for row in rows:
        vals = []
        for key in preferred:
            value = row.get(key, "")
            if isinstance(value, float):
                vals.append(f"{value:.6f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _torch_table(histories: dict[str, Any]) -> str:
    if not histories:
        return "No temporal neural-model histories were available at generation time.\n"
    lines = [
        "| model | epochs recorded | last epoch | best v-min MAE | best line MAE | best trafo MAE | best macro F1 | best near F1 | best violation recall | best false-safe rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, entry in sorted(histories.items()):
        def best(metric: str) -> str:
            item = entry.get("best", {}).get(metric)
            if not item:
                return ""
            return f"{item['value']:.6f} (e{item['epoch']})"

        lines.append(
            "| "
            + " | ".join(
                [
                    model,
                    str(entry.get("epochs_recorded", "")),
                    str(entry.get("last_epoch", "")),
                    best("graph_v_min_pu_mae"),
                    best("graph_max_line_loading_percent_mae"),
                    best("graph_max_trafo_loading_percent_mae"),
                    best("macro_f1"),
                    best("near_f1"),
                    best("violation_recall"),
                    best("false_safe_rate"),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
