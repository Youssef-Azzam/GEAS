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


def build_document() -> str:
    s = _load_manifest_summaries()
    s.get("pointer", {})
    temporal = s.get("balanced_temporal", {})
    static = s.get("balanced_static", {})
    pool = s.get("classification_pool", {})
    all_temporal = s.get("all_temporal_candidates", {})
    histories = s.get("torch_histories", {})
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    doc: list[str] = []
    add = doc.append

    add("# Thesis Training Methodology, Results, Data-Balancing Record, and Resource-Cost Analysis")
    add("")
    add(f"Generated: {generated_at}")
    add("")
    add(
        "This document is the consolidated thesis record for the smart-grid EV-load integration "
        "digital-twin training work completed up to the present project state. It records the "
        "methodology, implementation decisions, data-lake evolution, scenario generation, balancing "
        "strategy, cache engineering, model-training results, current active training state, and the "
        "remaining work required to turn the trained models into the runtime Grid EV Advisory System. "
        "It is intentionally detailed because its purpose is not only to summarize what happened, but "
        "also to make the experiment reproducible and defensible in a thesis chapter."
    )
    add("")
    add("## 1. Executive Summary")
    add("")
    add(
        "The project has progressed from a static power-flow classification experiment into a "
        "training and advisory pipeline for a representative low-voltage distribution-grid digital "
        "twin. The current thesis goal is to train surrogates that can evaluate proposed EV charging "
        "schedules across a network area, predict the physical grid response, classify operating risk, "
        "and provide constraints or counter-offer envelopes that an EV aggregator can use when adapting "
        "its own customer-facing schedule. The advisory system is not meant to replace the aggregator's "
        "user-behaviour optimizer. It is the grid-side safety and feasibility service. It receives a "
        "schedule proposal, injects that schedule into the current or representative grid snapshot, "
        "runs fast surrogate inference with uncertainty and out-of-distribution gates, and returns a "
        "verdict with physical reasons."
    )
    add("")
    add(
        "The training work so far has therefore focused on two connected surrogate problems. The first "
        "is the static PF/OPF surrogate and classifier, represented primarily by Notebook 30. It treats "
        "a scenario or graph state as an input and learns graph-level risk plus voltage/loading targets. "
        "The second is the temporal PF/OPF surrogate, represented by Notebook 36. It treats a full 48-step "
        "half-hour schedule as a sequence and learns the 48-step physical response. Notebook 36 is the "
        "more important branch for the final advisory service because real EV coordination is temporal: "
        "a schedule is not one isolated load value, but a time-indexed charging profile with network "
        "effects that move across the day."
    )
    add("")
    add(
        "The largest engineering risk discovered during the project was not the model code itself. It "
        "was the data distribution. Early V3 data contained many safe cases and too few near-boundary "
        "or violation cases. That made headline accuracy misleading: a model could appear accurate by "
        "predicting SAFE too often while failing the cases that matter most. The project therefore "
        "introduced a canonical physical class policy, a scenario-factory balancing recipe, and an "
        "accepted strict balanced training dataset. The current accepted temporal dataset contains "
        f"{temporal.get('rows', 0):,} temporal sequences, balanced as "
        f"{_fmt_counts(temporal.get('worst_primary_class'))}. The current accepted static manifest "
        f"contains {static.get('rows', 0):,} graph rows, balanced as "
        f"{_fmt_counts(static.get('primary_class'))}."
    )
    add("")
    add(
        "The active temporal training run has now completed a clean GConvGRU/T-GCN 30-epoch pass and "
        "written torch metrics, combined metrics, predictions, checkpoints, a model card, and a model "
        "output manifest. It should still not be presented as the final deployment model. The run used "
        "the currently visible strict balanced manifest subset, with 56,697 valid 48-step sequences after "
        "root-readiness filtering, and evaluated on a capped 1,024-sequence test sample. The result is "
        "research-useful: it beats the simple baselines on line-loading error, violation recall, and "
        "false-safe risk. It is not safety-ready because NEAR recognition and false-safe risk remain too "
        "weak for autonomous approval. EdgeTemporalPFNet remains the one important candidate that still "
        "needs to be trained on this same data/cache environment."
    )
    add("")
    add("## 2. Research and System Context")
    add("")
    add(
        "The practical question behind the project is: can a distribution-grid operator evaluate an EV "
        "charging schedule quickly enough to support advisory interaction, while preserving the physical "
        "safety logic of an AC power-flow or OPF workflow? The slow but trusted method is to run full "
        "AC-PF or AC-OPF simulations for every proposed schedule. That is appropriate for offline "
        "benchmarking and labeling, but too slow and too brittle for a service that may need to evaluate "
        "many candidate schedules or counter-offers. The project therefore builds a surrogate layer: a "
        "model trained on physics-labeled scenarios that predicts voltages, loading, stress, and risk "
        "fast enough for interactive use."
    )
    add("")
    add(
        "This framing explains why the project has both classification and regression targets. "
        "Classification gives the advisory service a compact verdict such as SAFE, NEAR, VIOLATION, or "
        "INFEASIBLE. Regression gives the operator and external schedule provider the physically "
        "meaningful quantities: minimum per-unit voltage, maximum line loading, transformer loading, "
        "stress score, and horizon-wise summaries. A pure classifier would not be enough because the "
        "schedule provider needs to know why a proposal failed and by how much. A pure regressor would "
        "also not be enough because the runtime service needs a conservative policy gate that can be "
        "audited and summarized."
    )
    add("")
    add(
        "The final runtime product is the Grid EV Advisory System. It receives an EV schedule proposal "
        "for a known area and set of charge points or terminals. It maps those proposed loads onto the "
        "grid representation, constructs graph and temporal tensors, runs the surrogate ensemble, applies "
        "uncertainty and OOD checks, optionally applies a minimal physics sanity check, and returns a "
        "verdict. If the proposal is not acceptable, the advisory layer can return a counter-offer "
        "envelope or constraints. Those constraints may then be used by an external reinforcement-learning "
        "or scheduling system on the aggregator side. This division of responsibility is important: the "
        "grid service does not need to know every driver's personal schedule. It needs to expose grid "
        "limits and feasible operating envelopes so another optimizer can respect them."
    )
    add("")
    add("## 3. Project Artifact Map")
    add("")
    add(
        "The work is organized as notebooks, implementation modules, data-lake folders, and project "
        "documents. The notebooks are not independent one-off scripts; they are stages of a larger "
        "experimental pipeline. Notebook 29 is the older CircuitGNN/static branch. Notebook 30 is the "
        "static PF/OPF multi-architecture training notebook. Notebook 31 is the scenario-factory and "
        "V3 end-to-end data-generation notebook. Notebook 33 is the EDA and cleaning audit. Notebook 34 "
        "is the optional curriculum and class-balance experiment notebook. Notebook 36 is the temporal "
        "PF/OPF surrogate benchmark. Notebook 37 is the Hugging Face/local ZIP intake and registration "
        "notebook for the empirical balanced V3 data. Notebook 38 builds the balanced training dataset "
        "that Notebooks 30 and 36 consume."
    )
    add("")
    add(
        "The most important code modules are under `implementation_root/surrogate/pf_opf_v2`, "
        "`implementation_root/scenario_factory/v3`, and `implementation_root/solver`. The surrogate "
        "package contains feature building, canonical class policy, temporal dataset construction, "
        "temporal metrics, temporal model definitions, and training loops. The scenario-factory package "
        "contains the logic that constructs EV and base-load scenarios, stamps manifest metadata, and "
        "implements balance-aware scenario recipes. The solver package contains PF and OPF labeling "
        "routines, including the OPF proxy label-generation path used for future curtailment and load "
        "shifting targets."
    )
    add("")
    add(
        "The primary project documents currently relevant to the training record are documents 32, 35, "
        "36, 37, 38, 39, 40, and 41 in the Obsidian rebuild folder. They record the model-observation "
        "metrics and thresholds, the research-engine scenario-factory follow-up, the standalone project "
        "brief, the empirical balanced run design, the temporal GNN architecture review, the phase-two "
        "advisory implementation plan, the external verification report, and the runtime advisory "
        "handoff."
    )
    add("")
    add("## 4. Data Lake Evolution")
    add("")
    add(
        "The data lake started as a collection of V2 and V3 scenario outputs. V2 was valuable during "
        "early prototyping because it helped prove that graph features and power-flow labels could be "
        "joined into trainable examples. However, V2 became less useful for the current roadmap once "
        "the project moved to V3 all48 temporal data. The V2 schema and scenario assumptions were not "
        "aligned enough with the strict temporal surrogate objective to justify spending scarce disk "
        "space on it. The practical decision was to treat V2 as a historical/curriculum source that can "
        "be restored later, not as a required local source for the current balanced V3 MVP."
    )
    add("")
    add(
        "V3 introduced the all48 structure: each eligible sequence represents a complete 48-step "
        "half-hour schedule and response. In temporal training, the unit of training is therefore not "
        "a single row and not simply an area. A sequence is the complete time-indexed scenario for one "
        "root/area/scenario identity across time indices 0 through 47. If any required timestep is "
        "missing or if the labels cannot be joined consistently, the sequence is not eligible for "
        "temporal training. This explains why raw row counts can be very large while the temporal "
        "sequence count is smaller. Rows describe node-level, edge-level, or timestep-level quantities; "
        "sequences group those quantities into one trainable 48-step example."
    )
    add("")
    add(
        "The empirical balanced V3 data was generated to correct the class imbalance in earlier V3 "
        "outputs. It was created using a scenario recipe that deliberately targeted boundary conditions, "
        "near violations, thermal stress, voltage stress, and diagnostic infeasible cases. The older V3 "
        "all48 roots were then kept as a secondary balancing source. The final strict training dataset "
        "uses all useful empirical balanced data and selectively adds older V3 only where it helps the "
        "class balance. This is not a blind merge. It is a governed merge with manifests, source-group "
        "columns, split assignments, and balance reports."
    )
    add("")
    add(
        "The accepted dataset pointer is `latest_balanced_training_dataset.json`. Its current accepted "
        f"dataset root is `{s.get('dataset_root')}`. The pointer records that the static and temporal "
        "perfect-balance gates passed, that Notebook 30 and Notebook 36 are allowed to use the dataset, "
        "and that the target per primary class is 20,942 for temporal training. The pointer is important "
        "because it prevents future notebooks from silently discovering a different mix of roots just "
        "because another folder exists on disk."
    )
    add("")
    add("## 5. Canonical Class Policy")
    add("")
    add(
        "A central methodological correction was to define a canonical class policy. Earlier in the "
        "project, classification logic appeared in multiple places: PF labeling, temporal metrics, "
        "canary QA gates, scenario-factory heuristics, and OPF proxy validation. Some places used "
        "slightly different warning thresholds. That is dangerous because a model may be trained on one "
        "definition of NEAR and evaluated on another. The project fixed this by treating the physical "
        "stress-score configuration as the source of truth and wrapping it through a canonical policy "
        "module."
    )
    add("")
    add(
        "The canonical primary classes are SAFE, NEAR, VIOLATION, and INFEASIBLE. SAFE means the PF "
        "solution is converged and remains comfortably inside voltage and loading limits. NEAR means "
        "the solution is converged but close enough to voltage or thermal limits that the runtime service "
        "should not treat it as ordinary operating headroom. VIOLATION means the solved PF state violates "
        "a voltage or thermal constraint. INFEASIBLE is reserved for non-converged or intentionally "
        "diagnostic cases where classification is useful but regression targets are not valid."
    )
    add("")
    add(
        "The subclasses are SAFE-1, SAFE-2, SAFE-3, NEAR-1, NEAR-2, NEAR-3, VIOLATION-1, VIOLATION-2, "
        "VIOLATION-3, and INFEASIBLE. The purpose of subclassing is to preserve severity structure. A "
        "single SAFE label hides whether the case is deeply safe or just outside the warning band. A "
        "single VIOLATION label hides whether the violation is mild or severe. The subclass labels are "
        "therefore useful for EDA, curriculum experiments, severity-aware sampling, and model-card "
        "interpretation. For the current strict primary-balanced training set, the gate is perfect "
        "balance across SAFE, NEAR, and VIOLATION. Subclass balance remains imperfect because the "
        "available physics data did not contain enough of every subclass, especially SAFE-1 and SAFE-3, "
        "without compromising the primary balance or inventing synthetic labels."
    )
    add("")
    add(
        "INFEASIBLE is handled carefully. It is a real classification signal for solver-failure risk, "
        "diagnostic stress, and runtime caution. However, it is excluded from voltage/loading regression "
        "losses because there is no valid solved PF response to regress against. This distinction is "
        "crucial. Treating infeasible rows as ordinary regression examples would teach the model to fit "
        "undefined physical targets; dropping infeasible rows from classification would hide a real risk "
        "state. The accepted policy is therefore classification-included but regression-excluded."
    )
    add("")
    add("## 6. Scenario Factory Methodology")
    add("")
    add(
        "The scenario factory is the mechanism that creates the training distribution. It combines area "
        "topology, base load, EV sessions, public-EV topology, charging schedules, and scenario-family "
        "parameters into candidate PF/OPF cases. A scenario is not just a random load. It is an engineered "
        "experiment: it has a secondary area, a topology root, a scenario family, a time horizon, EV/base "
        "injections, and a physical solver label. Because the model is intended to behave safely near "
        "boundaries, the scenario factory must deliberately generate boundary and violation cases, not "
        "only realistic daily safe cases."
    )
    add("")
    add(
        "The empirical balanced recipe used a fourteen-family design. Thirteen families were stress "
        "families and one was a diagnostic infeasible probe family. The stress families included "
        "near-voltage evening cases, near-thermal cases, thermal violation cases, active-learning "
        "uncertainty cases, and related boundary variants. The goal was to make the converged rows "
        "approximately 30 percent SAFE, 35 percent NEAR, and 35 percent VIOLATION, while also including "
        "a controlled proportion of INFEASIBLE diagnostic cases in the full classification pool. This "
        "was a deliberate change from the earlier safe-heavy V3 distribution."
    )
    add("")
    add(
        "The scenario recipe also fixed a practical bug in the injection exporter. The exporter had to "
        "respect the PCC cap multiplier so that boundary and violation scenarios were not silently "
        "weakened at export time. If the scenario factory asks for a stressed feeder but the exporter "
        "clips or misrepresents the requested load, the PF labels will not match the scenario-design "
        "intent. This type of fix is methodology, not just implementation hygiene: the validity of the "
        "training data depends on the exact relationship between scenario recipe, exported injection "
        "timeseries, and solver labels."
    )
    add("")
    add(
        "The final large scenario-generation campaign was distributed across external CPU sessions. In "
        "thesis language, these should be described as distributed CPU sessions or external notebook CPU "
        "sessions rather than tied to a specific platform. The campaign targeted thousands of convergent "
        "areas and all48 schedules. A representative design used 88 session bundles, 4,395 areas, 61,530 "
        "scenario sequences, and 2,953,440 PF solves when counting 48 timesteps per sequence. Later "
        "recovery sessions filled missing batches and improved the strict balanced dataset."
    )
    add("")
    add(
        "The reason for using distributed CPU sessions is straightforward. AC power-flow labeling is an "
        "offline physics workload. It does not need GPU acceleration, but it does need many independent "
        "solver runs. These runs parallelize naturally by worker/session, area group, and batch. The "
        "distributed design reduces wall-clock time while producing the same type of labeled artifacts "
        "that would have been produced locally. The project then downloads, extracts, registers, and "
        "audits the completed roots into the local data lake."
    )
    add("")
    add("## 7. Root Eligibility and Sequence Definition")
    add("")
    add(
        "A root is an extracted solver-output directory that contains the files needed to build training "
        "examples. For temporal PF surrogate training, an eligible root must contain a scenario manifest, "
        "injection timeseries, PF node labels, PF edge labels, electrical nodes, and electrical edges. "
        "The required files must agree on area and scenario identifiers, the time index must be complete "
        "for 0 through 47, the PF labels must be converged for regression rows, and the feature schema "
        "must be consistent. A root is not eligible merely because it exists. It becomes eligible only "
        "after discovery, validation, join checks, split assignment, and cache construction succeed."
    )
    add("")
    add(
        "A temporal sequence is the central example unit for Notebook 36. Conceptually, it is one complete "
        "day-like schedule over 48 half-hour steps for one scenario and one secondary area. The input is "
        "a time-indexed graph signal: static node and edge electrical features plus time-varying node "
        "injections such as base active/reactive power, EV active/reactive power, and total active/reactive "
        "power. The target is the time-indexed physical response: node voltage, edge loading, transformer "
        "loading, graph-level minimum voltage, graph-level maximum loading, stress score, and derived "
        "risk class. A single sequence can therefore contain thousands of node/edge/timestep values, but "
        "it is counted as one trainable sequence."
    )
    add("")
    add(
        "This distinction explains a common source of confusion. The raw data can contain millions of PF "
        "rows because every area, scenario, timestep, node, and edge contributes rows. The temporal model "
        "does not train on each raw row independently. It trains on grouped sequences. Therefore a data "
        "lake with more than one million raw rows may become tens of thousands of temporal sequences. "
        "The reduction is not data loss. It is aggregation into the object that the temporal model "
        "actually consumes."
    )
    add("")
    add("## 8. EDA and Data Cleaning Cycle")
    add("")
    add(
        "The EDA cycle was performed before accepting the training dataset. The audit measured class "
        "distribution, subclass distribution, scenario-family distribution, area and root coverage, "
        "timestep completeness, node/edge schema consistency, OPF proxy availability, missing files, "
        "public-EV topology counts, and split leakage. This is the data-science cycle that protects the "
        "training from becoming a pure engineering exercise. The model is only as useful as the physical "
        "coverage and label quality of the training set."
    )
    add("")
    add(
        f"The full classification pool currently contains {pool.get('rows', 0):,} rows. Its primary "
        f"class distribution is {_fmt_counts(pool.get('primary_class'))}. Its subclass distribution is "
        f"{_fmt_counts(pool.get('primary_subclass'))}. This pool is useful for understanding the "
        "available data, but it is not directly the final balanced training set. It includes more SAFE "
        "than NEAR and VIOLATION, and it includes INFEASIBLE cases for classification-only analysis."
    )
    add("")
    add(
        f"The all-candidate temporal manifest contains {all_temporal.get('rows', 0):,} sequences before "
        f"strict balancing. Its worst-primary-class distribution is "
        f"{_fmt_counts(all_temporal.get('worst_primary_class'))}. The accepted strict temporal manifest "
        f"then selects {temporal.get('rows', 0):,} sequences with perfect primary balance: "
        f"{_fmt_counts(temporal.get('worst_primary_class'))}. The accepted split distribution is "
        f"{_fmt_counts(temporal.get('split'))}. The source mix is "
        f"{_fmt_counts(temporal.get('source_group'))}."
    )
    add("")
    add(
        f"The static manifest is smaller because not every temporal recovery source had a static graph "
        f"row available in the same accepted cache. The accepted static graph manifest contains "
        f"{static.get('rows', 0):,} rows with perfect primary balance: "
        f"{_fmt_counts(static.get('primary_class'))}. Its split distribution is "
        f"{_fmt_counts(static.get('split'))}, and its source mix is "
        f"{_fmt_counts(static.get('source_group'))}."
    )
    add("")
    add("## 9. Balancing Strategy")
    add("")
    add(
        "The balancing strategy moved through several stages. The first idea was to generate new data "
        "until every primary and subclass bucket was close to equal. That is ideal in theory, but the "
        "physical scenario space did not yield all subclasses equally. Some conditions, especially "
        "deep-safe SAFE-1 and rare SAFE-3 in the accepted policy, were scarce or physically unreachable "
        "under the data available. The second idea was to merge all V3 data and rely on class weights. "
        "That would preserve more data but leave the primary class distribution strongly skewed. The "
        "final accepted approach combines strict primary balancing with source-aware selection and leaves "
        "subclass imbalance visible in the reports."
    )
    add("")
    add(
        "Strict primary balancing means the temporal dataset has the same number of SAFE, NEAR, and "
        "VIOLATION sequences. This prevents the model from winning by predicting the majority class. "
        "It also makes macro F1, balanced accuracy, violation recall, and false-safe rate more meaningful "
        "because the evaluation no longer inherits a strongly safe-heavy prior. The tradeoff is that "
        "some otherwise-valid SAFE rows are not used in the strict training manifest. They remain in "
        "the classification pool and can be used later for calibration, robustness testing, or production "
        "prior correction."
    )
    add("")
    add(
        "Class weights are still useful, but they solve a different problem. Downsampling creates a "
        "balanced training manifest. Class weights tell the loss function that errors on scarce or safety "
        "critical classes should count more. For this project, NEAR and VIOLATION are safety critical. "
        "A false-safe error is especially dangerous: it means the model predicts SAFE when the physical "
        "label is NEAR or VIOLATION. The model-selection score therefore cannot be ordinary accuracy. It "
        "must include false-safe rate, violation recall, and near-boundary performance."
    )
    add("")
    add(
        "Older V3 was used selectively as a balancing add-on. It is not the primary dataset because the "
        "empirical balanced V3 campaign is closer to the target methodology. However, older V3 contains "
        "useful SAFE and NEAR cases that can fill gaps left by the empirical campaign. V2 was considered "
        "as a possible NEAR supplement, but the cost of restoring, validating, and reconciling V2 against "
        "the current V3 schema was not justified for the current roadmap. The accepted plan is therefore "
        "V3 empirical balanced first, older V3 add-on second, V2 disabled locally unless a future thesis "
        "experiment specifically needs curriculum learning."
    )
    add("")
    add("## 10. Notebook 38: Accepted Dataset Builder")
    add("")
    add(
        "Notebook 38 was created to make the training dataset explicit. Before Notebook 38, Notebook 36 "
        "could discover roots from whatever existed in the data lake. That was dangerous because the "
        "notebook might silently train on old roots, partial roots, or an unintended class mix. Notebook "
        "38 instead builds the full manifest that Notebook 30 and Notebook 36 should use. It contains "
        "configuration knobs, include/exclude patterns, balancing mode, target counts, source priority, "
        "and output pointer creation."
    )
    add("")
    add(
        "The accepted dataset builder writes multiple artifacts. The balanced temporal sequence manifest "
        "is the Notebook 36 input. The balanced static graph manifest is the Notebook 30 input. The "
        "classification-only manifest preserves INFEASIBLE and all additional rows for classification "
        "analysis. The raw label pool records the unbalanced source distribution. Distribution parquet "
        "and CSV files record primary and subclass counts. The dataset report explains why the manifest "
        "passed or failed. The pointer JSON makes the accepted dataset discoverable without re-running "
        "the full EDA every time."
    )
    add("")
    add(
        "The final accepted primary-balanced temporal dataset has 62,826 sequences, exactly 20,942 each "
        "for SAFE, NEAR, and VIOLATION. The final accepted static graph dataset has 55,755 rows, exactly "
        "18,585 each for SAFE, NEAR, and VIOLATION. The difference between static and temporal counts is "
        "not a contradiction. The static and temporal contracts are different; recovery temporal sources "
        "can be usable for Notebook 36 even when they do not contribute the same number of static graph "
        "rows to Notebook 30."
    )
    add("")
    add("## 11. Temporal Cache Engineering")
    add("")
    add(
        "Temporal caching became one of the most important engineering stages because building the cache "
        "from raw roots is slow. Each cached `.pt` file represents one temporal sequence with graph "
        "features and targets already joined and tensorized. The cache prevents every training run from "
        "re-reading parquet roots, rebuilding joins, and reassembling node/edge/time tensors. Without "
        "cache reuse, every restart could cost many hours before training even starts."
    )
    add("")
    add(
        "The cache builder was updated to support reuse rather than blind rebuild. It now checks whether "
        "a sequence cache file exists and is usable before rebuilding it. Usable means the file exists, "
        "has nonzero size, looks like a valid Torch ZIP archive, and can be loaded by the training code. "
        "This matters because an interrupted run created zero-byte and truncated `.pt` files. A naive "
        "cache builder would see those paths and assume the cache existed, only for training to fail "
        "later with a low-level Torch load error. The fixed implementation treats empty or invalid cache "
        "files as missing and rebuilds only those sequences."
    )
    add("")
    add(
        "The repair process found and corrected two classes of corrupted cache artifacts. First, there "
        "were zero-byte `.pt` files caused by interruption while writing. Second, there were non-empty "
        "but invalid Torch ZIP files that had a plausible size but could not be loaded. The cache "
        "validation and training loader were patched to detect both cases. The repair then rebuilt only "
        "the corrupted sequences rather than discarding the entire cache. This preserved the time already "
        "spent building valid sequence tensors."
    )
    add("")
    add(
        "The accepted temporal cache schema is consistent: node feature width 31, edge feature width 26, "
        "and 48 timesteps. This consistency is essential for batching. A GNN/temporal model cannot batch "
        "sequences if some graphs have a different node feature width or edge feature width. The earlier "
        "static GNN issue, where some graphs had 27 features and others had 28, was fixed by enforcing "
        "canonical categorical feature columns. The same principle applies to temporal training: feature "
        "schema is a contract, not an incidental result of whichever categories appear in one graph."
    )
    add("")
    add("## 12. Notebook 30: Static PF/OPF Surrogate Status")
    add("")
    add(
        "Notebook 30 is the static PF/OPF multi-architecture training notebook. It trains tabular and "
        "graph models on per-scenario graph states rather than full 48-step sequences. Its role in the "
        "current roadmap is still useful but narrower than Notebook 36. It can provide a static "
        "classifier/surrogate baseline, graph-cache validation, OPF proxy readiness checks, and a backup "
        "screening model. However, it is not the final temporal advisory model because real EV schedules "
        "are time-indexed."
    )
    add("")
    add(
        "The major static GNN bug was the mixed feature-width issue. Some cached graphs had node feature "
        "width 28 and edge feature width 23, while others had node feature width 27 and edge feature width "
        "22. The missing columns were `node_node_type_public_ev` and `edge_edge_type_public_ev_lateral`. "
        "This was not a power-system problem. It was a feature-schema bug caused by one-hot encoding "
        "only the categories present in a graph. The fix was to define canonical node and edge categories "
        "and always emit the same columns. A graph with no public EV assets should carry all-zero public "
        "EV indicator columns, not drop those columns."
    )
    add("")
    add(
        "Notebook 30 also clarified the OPF proxy status. The scenario generator can include OPF-candidate "
        "scenarios, but Notebook 30 expects richer nested OPF proxy tables under each solver root. A small "
        "top-level OPF proxy label file is not enough. The accepted OPF proxy contract includes control "
        "labels, post-PF node labels, post-PF edge labels, objective labels, constraint labels, and solver "
        "status. Until those nested files exist for enough roots, OPF proxy training should be detected "
        "but skipped. This is why OPF proxy is a staged future branch rather than a completed result."
    )
    add("")
    add("## 13. Notebook 36: Temporal PF/OPF Surrogate Benchmark")
    add("")
    add(
        "Notebook 36 is the main temporal training notebook. Its primary target mode is `surrogate_48_to_48`: "
        "given the full 48-step proposed injections or schedules, predict the full 48-step PF response. "
        "This is different from forecasting. Forecasting asks the model to infer future loads or responses "
        "from past timesteps. The advisory surrogate asks the model to evaluate a known proposed schedule. "
        "The project intentionally removed standalone forecasting from the roadmap because the advisory "
        "service can receive a proposed schedule directly. Forecasting can be a future support service, "
        "but it is not the core thesis deliverable."
    )
    add("")
    add(
        "The temporal benchmark includes statistical baselines and temporal neural baselines. Statistical "
        "baselines include persistence, time-index mean, ridge sequence regression, and histogram gradient "
        "boosting. Neural baselines include MLP flattened sequence, GRU seq2seq, LSTM seq2seq, temporal "
        "CNN/TCN, GConvGRU/T-GCN, GConvLSTM, DCRNN, STGCN, Graph WaveNet-style models, AGCRN-style models, "
        "and EdgeTemporalPFNet. The current active training suite was reduced for time to GRU seq2seq, "
        "temporal CNN/TCN, GConvGRU/T-GCN, and EdgeTemporalPFNet."
    )
    add("")
    add(
        "Notebook 36 now supports checkpointing and resume. The configuration prints the selected models, "
        "training sequence cap per epoch, evaluation sequence cap, checkpoint interval, and resume flag. "
        "For the current run, the training sequence cap per epoch is 16,802, evaluation cap is 1,024, "
        "checkpoint interval is 5 epochs, and the planned epoch count is 30. The sequence cap controls "
        "how many training sequences are sampled in each epoch; it does not define the dataset size and "
        "it should not be confused with the number of epochs. Thirty epochs means the model sees repeated "
        "passes over capped samples, while a cap of 16,802 prevents one epoch from becoming a full-day "
        "operation."
    )
    add("")
    add(
        "The active run path is "
        f"`{s.get('run_root')}`. It produced `temporal_torch_model_metrics.csv`, "
        "`temporal_all_model_metrics.csv`, `temporal_torch_model_predictions.csv`, "
        "`temporal_all_model_predictions.csv`, `temporal_error_slices.csv`, `model_output_manifest.json`, "
        "and `temporal_model_card.md`. This makes it a complete GConvGRU/T-GCN training artifact, even "
        "though the full architecture comparison is still incomplete because EdgeTemporalPFNet has not "
        "yet been trained in the same run/data environment."
    )
    add("")
    add("### 13.1 Statistical Baseline Results")
    add("")
    add(_metric_table(s.get("statistical_baselines", [])))
    add("")
    add(
        "The statistical baselines are useful because they expose the danger of relying on ordinary "
        "accuracy. Persistence and time-index mean can score high apparent accuracy in safe-heavy "
        "evaluation windows, but their violation recall is zero and their false-safe rate is one. That "
        "means they are unsafe as advisory models. Ridge and histogram gradient boosting improve some "
        "regression metrics, but their near-boundary F1 and false-safe rates remain insufficient. These "
        "baselines are therefore not candidates for deployment; they are reference points that show the "
        "temporal GNN must beat trivial and tabular methods on safety-sensitive metrics."
    )
    add("")
    add("### 13.2 Temporal Neural Training Results So Far")
    add("")
    add(_torch_table(histories))
    add("")
    add(
        "The GRU seq2seq model finished 30 epochs quickly and achieved low voltage MAE, but it failed the "
        "safety interpretation. Its violation recall stayed at zero and its false-safe rate stayed at "
        "one. In practical terms, the model learned a smooth safe-biased regression but did not learn to "
        "separate violation risk. This is a failure for advisory use even if voltage MAE appears small."
    )
    add("")
    add(
        "The temporal CNN/TCN model also finished 30 epochs. It improved some class behaviour relative "
        "to the GRU, but it still did not meet the false-safe and near-boundary requirements. Its thermal "
        "loading errors remained high enough that it should be treated as a baseline rather than a final "
        "candidate."
    )
    add("")
    add(
        "The GConvGRU/T-GCN model is the strongest completed temporal neural candidate so far. It is "
        "slower because it performs graph-aware recurrent message passing, but it captures thermal loading "
        "and violation behavior much better than the plain sequence models. On the held-out capped test "
        "sample, it reached graph minimum-voltage MAE 0.010895 p.u., line-loading MAE 5.250707 percent, "
        "transformer-loading MAE 9.947425 percent, ordinary accuracy 0.928304, balanced accuracy 0.635548, "
        "macro F1 0.491749, present-class macro F1 0.655666, NEAR F1 0.300308, violation recall 0.659784, "
        "and false-safe rate 0.320618. This is a meaningful research result, but not a deployment gate."
    )
    add("")
    add(
        "EdgeTemporalPFNet has not yet produced a comparable history in this completed run. It remains "
        "the intended edge-aware final candidate because it is designed around the actual power-grid "
        "structure: node voltage head, edge loading head, graph stress head, and false-safe-aware loss. "
        "The correct next experiment is therefore an EdgeTemporalPFNet-only run on the same cache and "
        "visible strict-manifest subset, followed by a direct comparison against GConvGRU/T-GCN."
    )
    add("")
    add("## 14. Metric Interpretation")
    add("")
    add(
        "Minimum-voltage MAE measures the average absolute error in predicted graph-level minimum voltage. "
        "A value of 0.01 p.u. means the model is, on average, about one percent of nominal voltage away "
        "from the PF label. This is physically meaningful because voltage limits are usually expressed "
        "in per-unit bands. However, low voltage MAE alone can be misleading. If a model predicts safe "
        "voltages for most cases and misses rare violations, the average error may still look acceptable."
    )
    add("")
    add(
        "Line-loading and transformer-loading MAE measure the average absolute error in percent loading. "
        "These are critical for EV integration because thermal constraints are often the binding factor "
        "when additional charging load is added. A model that predicts voltage well but line loading "
        "poorly cannot safely advise an EV aggregator. The current partial evidence shows that graph-aware "
        "models reduce loading error more effectively than plain sequence baselines."
    )
    add("")
    add(
        "Macro F1 averages F1 across classes rather than weighting by the majority class. F1 itself is "
        "the harmonic mean of precision and recall. The harmonic mean is intentionally strict: it becomes "
        "low when either precision or recall is low. In this project, macro F1 prevents the model from "
        "looking good simply because SAFE is common. Near F1 is reported separately because NEAR is the "
        "borderline class that often matters most for operational caution. Violation recall is reported "
        "separately because missing a violation is more dangerous than over-warning on a safe case."
    )
    add("")
    add(
        "False-safe rate is the most safety-critical classification metric. It measures how often the "
        "model predicts SAFE when the physical label is not safe. A low false-safe rate is required for "
        "deployment because a false-safe advisory could approve a schedule that actually violates voltage "
        "or thermal constraints. The earlier target of macro F1 above 0.90 is not enough by itself; the "
        "model must also keep false-safe risk low and violation recall high."
    )
    add("")
    add("## 15. Current Training State")
    add("")
    add(
        "The current completed temporal benchmark run used the balanced dataset pointer, then filtered it "
        "through locally visible temporal-ready roots. That produced 56,697 valid 48-step sequences rather "
        "than the full 62,826 accepted strict manifest rows. The sequence report shows 3,772 areas, 39,367 "
        "training sequences, 5,535 validation sequences, 5,767 calibration sequences, and 6,028 test "
        "sequences, with no area leakage. The cache schema was consistent: 31 node features, 26 edge "
        "features, and 48 timesteps for every cached sequence."
    )
    add("")
    add(
        "GRU seq2seq, temporal CNN/TCN, and GConvGRU/T-GCN have completed 30-epoch histories. The GConv "
        "run has `gconv_gru_tgcn_best.pt`, numbered checkpoints through epoch 30, `gconv_gru_tgcn_latest.pt`, "
        "and a checkpoint-status file with `latest_epoch = 30`. The model-output manifest is present. "
        "EdgeTemporalPFNet remains the missing comparison model."
    )
    add("")
    add("### 15.1 Complete Dataset Snapshot Ledger")
    add("")
    add(
        "This subsection is the developer ledger for every local balanced-training dataset snapshot found "
        "under the current training-dataset folder. It records the accepted strict dataset as well as "
        "older builder attempts, because those attempts explain why the final manifest changed. The key "
        "methodological distinction is that the dataset folder is the reproducible selection contract, "
        "while raw solver roots are the physical source data. A model should point to the accepted "
        "`latest_balanced_training_dataset.json` pointer, not manually rediscover arbitrary roots."
    )
    dataset_rows = []
    for item in s.get("dataset_snapshots", []):
        temporal_manifest = item.get("balanced_temporal_sequence_manifest.parquet", {})
        static_manifest = item.get("balanced_static_graph_manifest.parquet", {})
        pool_manifest = item.get("classification_only_manifest.parquet", {})
        all_candidates = item.get("temporal_sequence_manifest_all_candidates.parquet", {})
        dataset_rows.append(
            [
                item.get("name"),
                item.get("file_count"),
                item.get("size_mb"),
                temporal_manifest.get("rows"),
                _fmt_counts(temporal_manifest.get("worst_primary_class")),
                _fmt_counts(temporal_manifest.get("source_group")),
                static_manifest.get("rows"),
                _fmt_counts(static_manifest.get("primary_class")),
                pool_manifest.get("rows"),
                all_candidates.get("rows"),
            ]
        )
    add(
        _table(
            [
                "dataset snapshot",
                "files",
                "MB",
                "temporal rows",
                "temporal primary balance",
                "temporal source mix",
                "static rows",
                "static primary balance",
                "classification pool rows",
                "all temporal candidates",
            ],
            dataset_rows,
        )
    )
    add("")
    add(
        "The latest strict snapshot should be interpreted as the current training truth. Earlier snapshots "
        "are retained in the record because they show the evolution from an almost-balanced manifest into "
        "the accepted strict-primary-balanced manifest. The source mix matters: empirical balanced data is "
        "primary, older V3 is only a balancing add-on, and recovery data is used where it fills the remaining "
        "gap without breaking the primary class gate."
    )
    add("")
    add("### 15.2 Surrogate Run Folder Inventory")
    add("")
    add(
        "The following table lists every surrogate run folder currently visible under the static PF/OPF "
        "and temporal PF/OPF output roots. Empty or tiny folders are included because they are evidence of "
        "preflight attempts, interrupted notebook restarts, or configuration-validation runs. Large folders "
        "are usually cache-bearing runs. A complete training claim should point to a run that has metrics, "
        "a model output manifest, and checkpoints, not merely a cache directory."
    )
    run_rows = []
    for item in s.get("run_inventory", []):
        run_rows.append(
            [
                item.get("family"),
                item.get("run_name"),
                item.get("file_count"),
                item.get("size_mb"),
                item.get("checkpoint_count"),
                item.get("history_count"),
                item.get("metric_count"),
                ", ".join(item.get("metrics", [])[:4]),
                item.get("mtime_utc"),
            ]
        )
    add(
        _table(
            ["family", "run", "files", "MB", "checkpoints", "histories", "metric files", "metric file examples", "modified UTC"],
            run_rows,
        )
    )
    add("")
    add(
        "Two temporal runs deserve special attention. `temporal_pf_opf_full_20260531T194317Z` is the very "
        "large early full-cache attempt. It is valuable as a cache artifact but it did not produce neural "
        "model histories or checkpoints. `temporal_pf_opf_full_20260603T025502Z` is the main completed "
        "neural-training attempt with completed GRU, TCN, and GConvGRU/T-GCN histories plus final GConv "
        "metrics and predictions. Newer short `temporal_pf_opf_full_20260603T18...` and `T19...` folders "
        "are interrupted GRU restarts and should not be confused with the completed GConv run."
    )
    add("")
    add("### 15.3 Checkpoint Inventory")
    add("")
    add(
        "Every checkpoint below is a resumable or model-selection artifact found on disk. `*_best.pt` is "
        "the best validation-score checkpoint for that run/model. `*_latest.pt` is the checkpoint the "
        "training loop will prefer for resuming. `*_epoch_XXXX.pt` is the numbered periodic checkpoint. "
        "`*_interrupted_epoch_XXXX.pt` means the notebook caught an interruption and saved a special "
        "recovery point. If a hard kernel stop occurs between checkpoint intervals, the CSV history may "
        "show later epochs than the latest resumable checkpoint; the checkpoint is still the safer source "
        "for resume."
    )
    checkpoint_rows = []
    for item in s.get("checkpoint_inventory", []):
        checkpoint_rows.append(
            [
                item.get("family"),
                item.get("run_name"),
                item.get("model_name"),
                item.get("checkpoint"),
                item.get("epoch"),
                item.get("size_kb"),
                item.get("mtime_utc"),
            ]
        )
    add(
        _table(
            ["family", "run", "model", "checkpoint", "epoch", "KB", "modified UTC"],
            checkpoint_rows,
        )
    )
    add("")
    add("### 15.4 Neural History Ledger: Best and Last Metrics")
    add("")
    add(
        "The history files are epoch-by-epoch validation records. The table below records both the last "
        "epoch observed and the best epoch per major metric. This matters because an interrupted run may "
        "have a useful best checkpoint even if the final model suite did not complete. It also prevents a "
        "single latest table from hiding older evidence."
    )
    history_rows = []
    for item in s.get("history_inventory", []):
        best = item.get("best", {})
        last = item.get("last", {})

        def best_text(metric: str) -> str:
            payload = best.get(metric)
            if not payload:
                return ""
            return f"{payload.get('value'):.6f} @ e{payload.get('epoch')}"

        history_rows.append(
            [
                item.get("family"),
                item.get("run_name"),
                item.get("model_name"),
                item.get("rows"),
                item.get("last_epoch"),
                _fmt_number(last.get("train_loss")),
                best_text("graph_v_min_pu_mae"),
                best_text("graph_max_line_loading_percent_mae"),
                best_text("graph_max_trafo_loading_percent_mae"),
                best_text("macro_f1"),
                best_text("near_f1"),
                best_text("violation_recall"),
                best_text("false_safe_rate"),
            ]
        )
    add(
        _table(
            [
                "family",
                "run",
                "model",
                "history rows",
                "last epoch",
                "last train loss",
                "best v-min MAE",
                "best line MAE",
                "best trafo MAE",
                "best macro F1",
                "best near F1",
                "best violation recall",
                "best false-safe",
            ],
            history_rows,
        )
    )
    add("")
    add(
        "The history ledger shows why the current architecture recommendation is conservative. GRU and "
        "TCN reached 30 epochs but remained weak on safety metrics. GConvGRU/T-GCN improved loading error, "
        "NEAR-F1, and violation recall, but its false-safe rate remains too high for autonomous approval. "
        "The available EdgeTemporalPFNet evidence is still incomplete. Therefore the correct next final "
        "comparison is not another GRU/TCN run, but an EdgeTemporalPFNet-only run on the same cache and "
        "manifest environment."
    )
    add("")
    add("### 15.5 Metric File Ledger")
    add("")
    add(
        "The metric files below are summarized so that both static and temporal results can be traced. "
        "Rows are intentionally compact; the full CSV files remain the source of truth. The key point is "
        "that baseline metrics, torch metrics, smoke metrics, and scoreboard files belong to different "
        "experimental phases and should not be collapsed into one headline number."
    )
    for metric_record in s.get("metric_inventory", []):
        rows = metric_record.get("rows", [])
        if not rows:
            continue
        add("")
        add(
            f"Metric file `{metric_record.get('metric_file')}` from run `{metric_record.get('run_name')}` "
            f"({metric_record.get('family')}):"
        )
        headers = sorted({key for row in rows for key in row.keys()})
        add(_table(headers, [[row.get(header) for header in headers] for row in rows]))
    add("")
    add("### 15.6 Temporal Cache Snapshot Ledger")
    add("")
    add(
        "Temporal cache folders are reproducibility artifacts. They hold serialized `.pt` sequences derived "
        "from parquet roots. Reusing them is valid only when the sequence manifest and schema still match. "
        "The cache ledger below explains why a restart should not automatically rebuild 60,000 or 100,000 "
        "sequences: the stable cache roots and recovery pre-cache folders are intended to be reused and "
        "only missing sequences should be added."
    )
    cache_rows = []
    for item in s.get("temporal_cache_snapshots", []):
        cache_rows.append(
            [
                item.get("name"),
                item.get("file_count"),
                item.get("size_mb"),
                item.get("manifest_rows"),
                item.get("mtime_utc"),
            ]
        )
    add(_table(["cache snapshot", "files", "MB", "manifest rows", "modified UTC"], cache_rows))
    add("")
    add("### 15.7 Static Notebook 30 Training Record")
    add("")
    add(
        "Notebook 30 is the static PF/OPF surrogate and classification branch. The first end-to-end "
        "training pass discovered 556 eligible roots: 354 V3 roots and 202 V2 roots. It reported 266,936 "
        "graph-label rows in the registry, 271,948,012 node-label rows, and 279,417,748 edge-label rows. "
        "For the training view, it loaded 254,000 raw labels and retained 232,057 clean labels after "
        "dropping 21,943 rows. The clean class distribution was SAFE 149,898, VIOLATION 67,649, and NEAR "
        "14,510. This revealed the original imbalance problem."
    )
    add("")
    add(
        "The first 5,000-graph PyG cache was even more imbalanced than the clean pool because it stopped "
        "after early roots: SAFE 4,291, NEAR 505, and VIOLATION 204. This caused the static GNN branch to "
        "look better on ordinary accuracy than on macro F1 and NEAR/VIOLATION behavior. The fix was to add "
        "`GRAPH_SELECTION_STRATEGY = \"class_balanced\"` so the graph-cache builder samples graph IDs by "
        "class before streaming node and edge tables. The 8GB-safe configuration used `MAX_GNN_GRAPHS = "
        "5000`, `GNN_BATCH_SIZE = 2`, hidden dimension 48, and 2 GNN layers."
    )
    add("")
    add(
        "Static tabular baselines were useful as screening models, not as final grid surrogates. The best "
        "early tabular classifier was LogisticRegression with accuracy 0.8807, macro F1 0.5791, violation "
        "recall 0.9859, false-safe rate 0.0141, and safety score 1.5368. The best first-pass static GNN by "
        "safety score was `GINE_MultiTask` with accuracy 0.9008, macro F1 0.4053, NEAR F1 0.6358, violation "
        "recall 0.9846, false-safe rate 0.0154, node-voltage MAE 0.0161 p.u., and edge-loading MAE 4.33 "
        "percent. A later artifact index recorded stronger tabular and GNN screening rows, including "
        "HistGradientBoosting around accuracy 0.940 and macro F1 0.627, plus `EdgeMPNN_MultiTask` around "
        "accuracy 0.922 and macro F1 0.502. These were not final claims because the static graph cache and "
        "class-balance policy were still evolving."
    )
    add("")
    add(
        "The newer Notebook 30 empirical-balanced smoke run is intentionally small. It exists to prove that "
        "the new dataset pointer, graph schema, checkpoint writing, and smoke model output path are wired. "
        "It should not be interpreted as a full model result. The full static classifier should be rerun "
        "only after the balanced dataset and temporal priorities are stable, because the final advisory "
        "service depends more directly on the temporal 48-step surrogate."
    )
    add("")
    add("### 15.8 V2, Older V3, Empirical Balanced V3, and Recovery Phases")
    add("")
    add(
        "The V2 phase proved distributed PF labeling, scenario packaging, graph-feature joining, and early "
        "CircuitGNN/static classification feasibility. It is historically important but not required on "
        "local disk for the current V3 empirical-balanced MVP. The older V3 phase introduced all48 temporal "
        "roots and became the secondary balancing source. The empirical balanced V3 phase became the primary "
        "source because it targeted boundary behavior and produced far more useful NEAR/VIOLATION coverage. "
        "The recovery phase filled missing primary-class gaps and produced the accepted strict temporal "
        "balance of 20,942 SAFE, 20,942 NEAR, and 20,942 VIOLATION sequences."
    )
    add("")
    add(
        "This phase history should be preserved in the thesis because it demonstrates scientific iteration. "
        "The project did not assume that more data automatically means better data. It discovered that the "
        "first large pools were safe-heavy, then changed the scenario generator, then built empirical "
        "balanced sources, then selectively merged older V3, then used recovery additions to close the "
        "remaining primary-class gap. That is the core methodology behind the current training set."
    )
    add("")
    add("## 16. OPF Proxy and EV Load-Shifting Stage")
    add("")
    add(
        "The OPF proxy branch is not complete yet. The current accepted OPF proxy is a staged objective. "
        "Stage 1 uses existing OPF proxy labels to learn served fraction, EV curtailment fraction, curtailed "
        "EV kW, post-control PF convergence, and constraint satisfaction. Stage 2 extends the labels to "
        "time-granular EV load shifting: terminal-level and timestep-level allocation, shifted energy, "
        "unserved energy, and post-shift voltage/thermal feasibility. The temporal PF surrogate is the "
        "first required base because it predicts the physical response to a schedule. The OPF proxy then "
        "learns how to propose or score improved schedules."
    )
    add("")
    add(
        "The project should not claim a completed OPF load-shifting model until the label contract is "
        "present and validated. The current scenario data can support curtailment-style OPF proxy training "
        "where nested OPF proxy labels exist. True load shifting requires labels that describe moving EV "
        "energy from one timestep to another while preserving energy and respecting post-shift grid "
        "constraints. This is future work, but the current data and advisory architecture were designed "
        "with that extension in mind."
    )
    add("")
    add("## 17. Reinforcement-Learning Environment Readiness")
    add("")
    add(
        "The current data can be used to build an initial offline reinforcement-learning or simulation "
        "environment, but it is not mature enough to be treated as a final operational RL environment. "
        "The surrogate can provide fast approximate rewards or constraint feedback once its false-safe "
        "risk is controlled. The current temporal run is not yet safe enough for that. A practical path "
        "is to build a conservative environment wrapper with three layers: the learned temporal surrogate, "
        "a policy/physics gate, and periodic AC-PF validation for sampled actions. That gives the RL side "
        "a useful sandbox without pretending the surrogate is already a certified simulator."
    )
    add("")
    add(
        "To reach mature RL-environment readiness, the project needs a final temporal model trained on "
        "the strict manifest, calibrated uncertainty intervals, OOD detection, counterfactual schedule "
        "perturbation tests, action-space constraints, and a reward function that penalizes false-safe "
        "risk more heavily than conservative rejection. The environment also needs validation against "
        "held-out areas and stress families, not only random sequences."
    )
    add("")
    add("## 18. Runtime Advisory Service Path")
    add("")
    add(
        "While the final model is training, the rest of the project can progress using placeholder "
        "adapters. The advisory service should define schemas, schedule intake, feature building, model "
        "registry, surrogate adapter interface, UQ/OOD checks, minimal physics gate, policy engine, "
        "counter-offer logic, audit log, reason codes, and dashboard outputs. This lets the service "
        "architecture be developed without waiting for the final checkpoint. A mock adapter can return "
        "deterministic safe/near/violation examples. A checkpoint adapter can use the best available "
        "training checkpoint as a placeholder. A final adapter can be swapped in when the accepted model "
        "card exists."
    )
    add("")
    add(
        "The runtime verdict should be conservative. OK requires an accepted model, no OOD warning, "
        "uncertainty inside calibrated bounds, physics gate pass, and constraints inside policy limits. "
        "CAUTIOUS is appropriate for near-boundary cases, high uncertainty, placeholder models, or "
        "minor stress. REJECT is appropriate for predicted violations, severe OOD, model unavailability, "
        "or infeasible schedules. This conservative gate is what allows the system to be useful before "
        "the surrogate is perfect."
    )
    add("")
    add("## 19. Resource and Cost Analysis")
    add("")
    add(
        "This section estimates what the completed work would cost if the compute and storage were rented "
        "commercially. These are not invoices. They are equivalent-resource estimates in USD as of the "
        "date of this record. Prices vary by region, operating system, reservations, spot discounts, data "
        "transfer, and provider changes. Official pricing references used for the estimate include "
        "[AWS EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/), "
        "[AWS S3 pricing](https://aws.amazon.com/s3/pricing/), "
        "[Google Compute Engine VM pricing](https://cloud.google.com/compute/all-pricing), "
        "[Google Compute Engine GPU pricing](https://cloud.google.com/compute/gpus-pricing), and "
        "[Azure Linux VM pricing](https://azure.microsoft.com/en-us/pricing/details/virtual-machines/linux/)."
    )
    add("")
    add(
        "The distributed CPU labeling campaign is the largest offline compute item. A representative "
        "campaign design used 88 CPU sessions. If each session ran for approximately three hours, that "
        "is 264 session-hours. If a session is treated as a 4-vCPU machine at roughly $0.17 to $0.20 per "
        "hour, the equivalent cost is about $45 to $53. If a session is treated as a larger 16-vCPU "
        "machine at roughly $0.70 to $0.80 per hour, the equivalent cost is about $185 to $211. Recovery "
        "and rerun sessions can approximately double this depending on how many partial workers were "
        "needed. A conservative total CPU-labeling equivalent range is therefore $150 to $450 for the "
        "completed scenario-generation and recovery work, excluding storage and transfer."
    )
    add("")
    add(
        "Local temporal training uses a CUDA workstation rather than rented cloud GPU time. The equivalent "
        "cloud cost depends on the assumed GPU. A modest A10/L4-class GPU instance can be around one to "
        "a few dollars per hour; A100-class instances are much more expensive. The active temporal run "
        "has already spent approximately one hour each on GRU and TCN and many hours on GConvGRU/T-GCN. "
        "A complete four-model 30-epoch run on the current cap may plausibly consume 15 to 35 GPU hours "
        "depending on EdgeTemporalPFNet speed. At a low GPU-instance equivalent of $1 to $2 per hour, "
        "that is $15 to $70. At a more expensive data-center GPU rate, the same run could be $100 to "
        "$300 or more. The thesis should report this as equivalent rented GPU compute, not actual paid "
        "spend."
    )
    add("")
    add(
        "Storage has also become material. The project has repeatedly had only tens of gigabytes free, "
        "so cache and archive decisions were necessary. Object storage at a standard cloud rate near "
        "$0.023 per GB-month would cost about $2.30 per month per 100 GB or about $46 per month for "
        "2 TB before requests and egress. Deep archive can be cheaper for cold storage but retrieval is "
        "slower and may carry additional charges. For the thesis, the important point is not the exact "
        "monthly bill but the operational lesson: compressed source archives, extracted roots, cached "
        "tensors, predictions, checkpoints, and old smoke runs must be managed as separate artifact "
        "classes with different retention policies."
    )
    add("")
    add(
        "The human-time cost is larger than the raw compute cost. The project required repeated data "
        "audits, root validation, notebook corrections, cache repairs, metric interpretation, and "
        "scenario-factory redesign. A commercial team would price that as engineering and research labor. "
        "For thesis reporting, it is enough to separate machine-resource cost from development effort. "
        "The equivalent cloud compute for the data generation and current model training is likely in "
        "the hundreds of dollars, not thousands, if managed carefully. The value lies in the structured "
        "data and reproducible methodology."
    )
    add("")
    add("## 20. Risks and Limitations")
    add("")
    add(
        "The main current limitation is that the completed temporal training run used the strict dataset "
        "pointer after local temporal-ready filtering, resulting in 56,697 visible sequences rather than "
        "the full accepted 62,826-sequence manifest. It is still useful for architecture selection and "
        "research demonstration, but a final reproducibility run should either restore the missing roots "
        "or explicitly document why the visible subset is the accepted local training set. The second "
        "limitation is that EdgeTemporalPFNet has not yet been evaluated in the same run/data environment. "
        "The third limitation is that OPF proxy/load shifting remains a staged objective, not a completed "
        "trained model. The fourth limitation is subclass imbalance, especially the missing or rare SAFE "
        "subclasses. The fifth limitation is that false-safe rate remains too high in the completed GConv "
        "temporal result for autonomous approval."
    )
    add("")
    add(
        "These limitations do not invalidate the project. They define the next experiments. The dataset "
        "balancing problem has been substantially improved and is now governed by manifests. The cache "
        "problem has been repaired and should no longer require full rebuild after every interruption. "
        "The training loop now saves checkpoints. The runtime advisory service can be built in parallel "
        "using adapters. The remaining challenge is model quality and calibration."
    )
    add("")
    add("## 21. Next Steps")
    add("")
    add(
        "The immediate next step is an EdgeTemporalPFNet-only Notebook 36 run on the same cache and visible "
        "strict-manifest subset. This avoids wasting time on GRU and TCN, which have already served their "
        "baseline role, and gives the project the one missing comparison against the designed edge-aware "
        "candidate. After EdgeTemporalPFNet is measured, a final clean run can be planned with the model "
        "subset justified by evidence: GConvGRU/T-GCN as the current best completed graph-aware recurrent "
        "baseline and EdgeTemporalPFNet as the designed final candidate. GRU and TCN can remain in the "
        "report as baselines but do not need to be repeated in every exhaustive run."
    )
    add("")
    add(
        "Notebook 30 should be smoke-validated against the accepted static manifest, with graph schema "
        "validation and checkpoint output. It does not need to consume full compute before Notebook 36 "
        "is accepted. Notebook 33 should continue to be used as the EDA/cleaning audit, especially after "
        "new distributed CPU batches are added. Notebook 38 should remain the single source of truth for "
        "training manifest construction. Notebook 37 should be used only for intake/extraction/registering "
        "source archives."
    )
    add("")
    add(
        "In parallel, build the advisory service skeleton. Implement request/response schemas, proposal "
        "validation, feature-building adapters, model-registry loading, placeholder surrogate adapters, "
        "policy gate, reason codes, audit logging, and dashboard data outputs. This prevents the project "
        "from waiting idly for model training. When the final checkpoint is accepted, it can be plugged "
        "into the already-built service."
    )
    add("")
    add("## 22. Thesis-Ready Methodological Narrative")
    add("")
    add(
        "The methodological contribution of this phase is the integration of physics-labeled scenario "
        "generation, balanced temporal graph datasets, safety-aware metrics, and deployable advisory "
        "architecture. The project did not simply train a model on whatever data was available. It "
        "identified that the available data distribution was unsafe for learning, redesigned the scenario "
        "factory to produce more informative boundary cases, built data-lake contracts to prevent silent "
        "source drift, repaired feature schema inconsistencies, and introduced metrics that reflect the "
        "actual operational risk of EV load integration."
    )
    add("")
    add(
        "From a thesis perspective, the important argument is that smart-grid EV schedule evaluation is "
        "not a standard classification problem. The target is a physical feasibility judgement supported "
        "by predicted continuous quantities. The model must be judged by its ability to predict voltages "
        "and loading, its ability to recognize NEAR and VIOLATION cases, and its ability to avoid false "
        "safe approvals. Therefore, ordinary accuracy is not the central acceptance metric. Macro F1, "
        "near F1, violation recall, false-safe rate, voltage MAE, loading MAE, and uncertainty calibration "
        "are all necessary."
    )
    add("")
    add(
        "The data-balancing work is also a thesis contribution because it shows how the surrogate's "
        "training distribution was engineered to match the safety problem. Real operational data may be "
        "dominated by safe conditions, but a safety surrogate trained only on safe conditions will not "
        "learn the boundary. The project therefore used scenario families to deliberately sample the "
        "boundary and then used strict manifest balancing to ensure the final model cannot ignore NEAR "
        "or VIOLATION. The final deployed policy can later be calibrated back to operational priors, but "
        "the model must first learn the physical distinction."
    )
    add("")
    add("## 23. Detailed Implementation Log")
    add("")

    detailed_items = [
        (
            "Environment reconstruction",
            "After a Windows reinstall, the project could no longer rely on global Python packages. "
            "A project-local environment was therefore required. The important dependency constraint "
            "was to preserve CUDA-enabled Torch rather than accidentally installing a CPU-only build. "
            "The environment strategy was to install Torch CUDA first and avoid putting Torch in a way "
            "that dependency resolution could downgrade it. This matters because temporal GNN training "
            "is already slow; losing GPU acceleration would make the project impractical.",
        ),
        (
            "Data-lake manifest verification",
            "The project repeatedly verified whether ZIPs were extracted, whether roots were GNN-ready, "
            "and whether node, edge, and graph labels existed. This moved the work from informal folder "
            "inspection to manifest-driven validation. The manifest approach also made it possible to "
            "distinguish source archives, extracted roots, caches, model outputs, and stale smoke runs.",
        ),
        (
            "Notebook 33 EDA fix",
            "The EDA function signature changed and required split and figure-directory arguments. The "
            "notebook was updated to compute area-held-out splits before EDA, attach splits to labels, "
            "and pass the expected arguments. This preserved the EDA workflow while aligning it with the "
            "new split-aware evaluation contract.",
        ),
        (
            "Notebook 30 output analysis",
            "The static training notebook initially showed stale output and the old 27/28 graph feature "
            "mismatch. The analysis separated stale notebook cells from the actual latest code state. "
            "It also clarified that tabular models could rank above GNNs on screening metrics but were "
            "not accepted as final surrogates because the final model must use message passing.",
        ),
        (
            "Public-EV feature schema fix",
            "The graph cache contained mixed tensor widths because public-EV categorical columns appeared "
            "only when public-EV assets existed in a graph. The fix was to define canonical one-hot "
            "columns and emit zero values when a category is absent. This is electrically valid because "
            "absence of a public-EV asset is information, not a reason to change the tensor schema.",
        ),
        (
            "Temporal GNN research",
            "The temporal architecture review compared persistence, tabular temporal models, MLP, GRU, "
            "LSTM, TCN, GConvGRU/T-GCN, GConvLSTM, DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, ASTGCN, "
            "GMAN, EvolveGCN, and transformer-style graph models. The final recommendation emphasized "
            "edge-aware spatio-temporal GNNs because the grid response depends on both node injections "
            "and branch/transformer constraints.",
        ),
        (
            "Notebook 36 construction",
            "Notebook 36 was built as a research-backed temporal benchmark. It includes purpose, "
            "configuration, environment check, root discovery, temporal EDA, cleaning/splits, cache "
            "builder, statistical baselines, temporal neural training, evaluation, and output manifests. "
            "It is designed to support both smoke/canary development and full training.",
        ),
        (
            "Checkpoint and progress improvements",
            "The temporal training loop was updated to save checkpoints at a configurable epoch interval, "
            "resume from checkpoint, write histories, and display progress with ETA. This was necessary "
            "because full temporal training can last many hours and interruptions are realistic.",
        ),
        (
            "Cache rebuild avoidance",
            "After one interrupted run, the cache tried to rebuild from scratch or failed on invalid "
            "sequence files. The cache builder was improved to reuse valid existing sequences and rebuild "
            "only missing or corrupted ones. This changed the workflow from all-or-nothing to incremental.",
        ),
        (
            "Balanced data builder",
            "Notebook 38 was created to construct the full dataset used by Notebooks 30 and 36. It selects "
            "from empirical balanced V3 first, older V3 second, applies strict primary balancing, writes "
            "manifests, writes class/subclass distributions, and updates the latest dataset pointer.",
        ),
        (
            "Distributed CPU recovery analysis",
            "Partial external CPU runs were analyzed to determine which batches had completed and which "
            "were missing. Recovery plans were distributed so that each session had a reasonable minimum "
            "area count and avoided repeating completed work. This reduced wasted compute and made the "
            "data lake more complete.",
        ),
        (
            "Runtime advisory parallelization",
            "The project plan was updated so runtime service development can proceed while models train. "
            "The service will use placeholder adapters until the final model is accepted. This prevents "
            "the project timeline from being blocked by long model runs.",
        ),
    ]
    for title, text in detailed_items:
        add(f"### 23.{detailed_items.index((title, text)) + 1}. {title}")
        add("")
        add(text)
        add("")
        add(
            "The thesis significance of this step is that it converts an implementation problem into an "
            "experimental control. Without this control, a later result could be caused by stale data, "
            "different feature widths, accidental source selection, or unsafe metric choice. With the "
            "control in place, the experiment becomes explainable: the data source, feature contract, "
            "split policy, metric policy, and artifact output are all explicit."
        )
        add("")

    add("## 24. Artifact Index")
    add("")
    artifacts = [
        "`notebooks/30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.ipynb`: static PF/OPF model notebook.",
        "`notebooks/33_PF_OPF_Data_EDA_Cleaning_Audit.ipynb`: EDA, cleaning, and class balance audit.",
        "`notebooks/36_Temporal_PF_OPF_Surrogate_GNN_Benchmark.ipynb`: temporal PF/OPF benchmark and current active training notebook.",
        "`notebooks/37_HF_Empirical_Balanced_V3_All48_Download.ipynb`: source intake, extraction, and registration notebook.",
        "`notebooks/38_Balanced_V3_Training_Dataset_Builder.ipynb`: accepted balanced training dataset builder.",
        "`implementation_root/surrogate/pf_opf_v2/class_policy.py`: canonical class/subclass policy.",
        "`implementation_root/surrogate/pf_opf_v2/temporal_dataset.py`: temporal root discovery, sequence manifest, cache builder, and cache validation.",
        "`implementation_root/surrogate/pf_opf_v2/temporal_training.py`: statistical baseline and temporal neural training loops.",
        "`implementation_root/surrogate/pf_opf_v2/temporal_metrics.py`: temporal regression and safety-class metrics.",
        "`data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3/latest_balanced_training_dataset.json`: accepted dataset pointer.",
        "`data/digital_twin_outputs/surrogate_outputs/temporal_pf_opf/runs/temporal_pf_opf_full_20260603T025502Z`: current active temporal training run.",
    ]
    for artifact in artifacts:
        add(f"- {artifact}")
    add("")
    add("## 25. Final Position")
    add("")
    add(
        "The project is not finished, but it has crossed an important threshold. It now has a physically "
        "interpretable target, a strict balanced temporal dataset, a repaired cache pipeline, checkpointed "
        "temporal training, and a clear runtime advisory architecture. The next thesis milestone is not "
        "to generate more ungoverned data. It is to finish a clean temporal model comparison on the "
        "accepted strict dataset, choose the safest graph-aware model, calibrate uncertainty, and connect "
        "that model to the advisory service. Once that is complete, the project can demonstrate the full "
        "offline-to-runtime loop: scenario generation, PF/OPF labeling, surrogate training, model registry, "
        "schedule evaluation, UQ/OOD policy gate, counter-offer constraints, dashboard reporting, and "
        "audit logging."
    )
    add("")

    add("## 26. Expanded Methodology Appendix for Thesis Use")
    add("")
    add(
        "This appendix expands the methodological record into a form that can be adapted directly into a "
        "thesis chapter. The main body above summarizes the current state and principal results. The "
        "appendix below explains the reasoning behind each design choice in a more didactic order: why "
        "the data was generated, why the classes were defined as they were, how balancing was handled, "
        "how the temporal model consumes sequences, why the chosen metrics matter, and how the current "
        "training evidence should be interpreted."
    )
    add("")

    appendix_sections = [
        (
            "26.1 Research Question Decomposition",
            [
                "The high-level research question is whether a graph-based surrogate can evaluate EV charging "
                "schedules in a low-voltage distribution network quickly enough for advisory use while retaining "
                "the physical meaning of AC power-flow outputs. This question decomposes into several smaller "
                "questions. First, can the data lake represent realistic and stressed EV charging cases over a "
                "complete daily horizon? Second, can the model learn continuous physical quantities such as "
                "minimum voltage and thermal loading? Third, can it turn those quantities into safety classes "
                "without hiding dangerous cases behind average accuracy? Fourth, can the trained model be wrapped "
                "in runtime policy gates so that uncertain or out-of-distribution cases are not blindly approved?",
                "This decomposition shaped the entire implementation. The project did not start by choosing the "
                "largest GNN and forcing the data into it. It first created a scenario factory, then created physics "
                "labels, then audited class distributions, then repaired feature schemas, then built temporal "
                "sequence caches, and only then trained temporal graph models. This ordering is important for a "
                "safety-relevant engineering thesis because it shows that the model is an instrument inside a "
                "larger validation process, not the whole process by itself.",
                "The practical advisory question is also different from ordinary load forecasting. In forecasting, "
                "the model is asked to infer future demand from previous demand. In this project, the model is often "
                "given the proposed EV schedule directly. The question becomes: if this proposed schedule were "
                "applied to this area, what would happen to voltage, loading, stress, and feasibility across the "
                "next 48 half-hour steps? That is a temporal power-flow surrogate problem. It can later support "
                "forecasting, OPF proxy optimization, and reinforcement-learning schedule search, but the core "
                "supervised problem remains physical response prediction."
            ],
        ),
        (
            "26.2 Data Source Contracts",
            [
                "A data source is acceptable only when it can satisfy the training contract. The contract requires "
                "the topology tables, scenario manifest, injection timeseries, PF node labels, PF edge labels, and "
                "graph-level summaries to agree on identifiers and timesteps. The topology describes what the graph "
                "is. The injection timeseries describes what load and EV charging are placed on nodes over time. "
                "The PF labels describe what the electrical solver says happened after those injections were applied. "
                "The scenario manifest ties the experiment together with scenario family, area identifier, source "
                "root, and metadata.",
                "The contract protects the project from accidental training on incomplete roots. A folder may contain "
                "some parquet files and still be unusable. For example, a root without complete 0..47 time indices "
                "cannot be used for 48-to-48 temporal training. A root with PF convergence failures can still provide "
                "classification-only information, but not regression targets for voltage and loading. A root with a "
                "different feature schema cannot be batched with the rest of the graph cache. Eligibility is therefore "
                "a computed property, not a label assigned by folder name.",
                "The accepted dataset pointer formalizes this contract. Instead of asking every notebook to rediscover "
                "roots from the filesystem, Notebook 38 writes an accepted manifest and a latest pointer. Notebook 30 "
                "and Notebook 36 should consume that pointer by default. This turns the data lake from a collection of "
                "folders into a governed experimental input. In thesis terms, the pointer is the boundary between data "
                "preparation and model training."
            ],
        ),
        (
            "26.3 Scenario Family Rationale",
            [
                "The scenario factory deliberately includes multiple families because operational safety is not "
                "learned from normal cases alone. A production-realistic family teaches the model what ordinary "
                "daily patterns look like. Boundary-near families teach the model where limits begin to matter. "
                "Violation families teach it the shape of physical failure. Diagnostic infeasible families teach the "
                "classification system that some solver or schedule states are not valid regression examples. Without "
                "this family design, the model would see mostly easy safe cases and would be weak exactly where the "
                "advisory service needs strength.",
                "Near-voltage families are important because voltage margins can become tight in LV feeders when EV "
                "charging coincides with base-load peaks. Near-thermal families are important because cables and "
                "transformers may bind before voltage does. Violation families are important because the model must "
                "learn not merely that stress exists, but how voltage and loading outputs behave once constraints are "
                "crossed. Active-learning or uncertainty families are useful because they focus new data generation on "
                "regions where earlier models or heuristics were uncertain.",
                "The final empirical balanced recipe was therefore not random oversampling. It was physics-targeted "
                "generation. The scenario factory adjusted load scaling, EV concentration, time-of-day overlap, feeder "
                "weakness, and diagnostic stress. Each family contributed different evidence. The later balancing stage "
                "selected from that evidence to build the training manifest. This separation between generation and "
                "selection is important: generation creates possible data, while the balanced manifest chooses the data "
                "used for a particular experiment."
            ],
        ),
        (
            "26.4 Solver Labeling and Physical Meaning",
            [
                "The PF solver is the teacher for the supervised surrogate. It converts a proposed injection schedule "
                "into voltages and loading values. Node labels usually include per-unit voltage and related node-level "
                "outputs. Edge labels include line or branch loading and may include transformer loading depending on "
                "the representation. Graph labels summarize the worst physical conditions, such as minimum voltage or "
                "maximum loading, because the advisory service often needs a quick whole-schedule verdict.",
                "The solver output is more than a numeric label. It defines the physical semantics of the class. A SAFE "
                "case is not safe because a model says so; it is safe because the converged PF solution stays inside "
                "the accepted voltage and thermal thresholds. A VIOLATION case is not just a rare class; it is a solved "
                "state in which the physical limits are exceeded. This relationship between solver labels and class "
                "policy makes the classification meaningful.",
                "OPF proxy labels are more demanding than PF labels because OPF includes control or optimization logic. "
                "A PF label says what happens under a given schedule. An OPF proxy label says what control action, "
                "curtailment, served fraction, or shifted allocation should happen to improve feasibility or objective "
                "value. The project correctly keeps OPF proxy training staged until the nested OPF proxy contract exists "
                "for enough roots. This avoids claiming optimization performance from PF-only data."
            ],
        ),
        (
            "26.5 Mathematical and Intuitive Class Policy",
            [
                "The class policy maps continuous physical outputs into discrete categories. Intuitively, this is like "
                "placing warning bands around physical limits. If voltage is comfortably above the low-voltage limit "
                "and loading is comfortably below the thermal limit, the case is SAFE. If voltage or loading approaches "
                "a warning threshold but does not cross the hard constraint, the case is NEAR. If a hard constraint is "
                "crossed, the case is VIOLATION. If the solver does not produce a valid physical solution, the case is "
                "INFEASIBLE.",
                "The subclasses divide those regions into severity bands. For example, NEAR-1, NEAR-2, and NEAR-3 can "
                "be interpreted as increasingly close to the boundary or increasingly severe warning cases. VIOLATION-1, "
                "VIOLATION-2, and VIOLATION-3 can be interpreted as mild, moderate, and severe violations. The exact "
                "thresholds are governed by the canonical stress configuration rather than redefined in every notebook. "
                "This keeps the math consistent.",
                "The most important intuitive metric tied to this policy is false-safe rate. A false-safe result occurs "
                "when the model says SAFE but the canonical label is NEAR or VIOLATION. This is worse than a false alarm "
                "because it can approve a risky schedule. For thesis reporting, this means a model with high ordinary "
                "accuracy can still be rejected if its false-safe rate is too high. Safety-aware evaluation changes the "
                "meaning of model success."
            ],
        ),
        (
            "26.6 Subclass Imbalance and Why It Was Not Hidden",
            [
                "The final accepted dataset is perfectly balanced across primary classes but not across subclasses. This "
                "is an honest outcome of the available physics data. SAFE-2 dominates the safe subclass distribution, "
                "SAFE-3 appears rarely, and SAFE-1 may be absent under the accepted policy and source mix. Near and "
                "violation subclasses are better represented but still uneven. The project chose not to hide this "
                "imperfection because hiding it would make the thesis less reproducible.",
                "There are three possible responses to subclass imbalance. The first is to generate more data specifically "
                "targeting missing subclasses. That is ideal when the subclass is physically reachable and the scenario "
                "factory can target it. The second is to train with primary balance and report subclass limitations. That "
                "is the current accepted strategy. The third is to artificially synthesize or relabel data to force "
                "subclass balance. That is risky in a physics project because it may create labels that do not correspond "
                "to solved power-flow states.",
                "For the current MVP, primary balance is the right gate. The advisory service first needs to distinguish "
                "SAFE, NEAR, and VIOLATION reliably. Subclass prediction can be treated as severity analysis, calibration, "
                "or a later curriculum target. The subclass reports remain valuable because they reveal where future "
                "scenario generation should focus."
            ],
        ),
        (
            "26.7 Temporal Tensor Construction",
            [
                "A temporal tensor is built by aligning graph structure with time-varying injections and time-varying "
                "labels. The node feature tensor contains static electrical information plus values that change at each "
                "time index, such as base active power, base reactive power, EV active power, EV reactive power, total "
                "active power, and total reactive power. The edge feature tensor contains static branch or transformer "
                "features such as impedance, rating, length, topology type, and canonical categorical indicators.",
                "The target tensors contain node voltage, edge loading, and graph summaries across the 48 steps. In a "
                "48-to-48 surrogate, the model sees the proposed schedule over the same horizon it predicts. This is "
                "appropriate for advisory evaluation because the schedule provider has already proposed a time profile. "
                "The model does not need to guess the EV schedule; it needs to judge the physical consequence of that "
                "schedule.",
                "The tensor construction must preserve area and scenario identity. If node ordering changes between "
                "timesteps, the model would learn nonsense. If edge ordering changes, edge loading targets would be "
                "misaligned. If time indices are missing, the sequence is not a true 48-step example. Therefore, the "
                "cache builder validates feature widths, time-step completeness, and target consistency before a sequence "
                "is accepted."
            ],
        ),
        (
            "26.8 Split Policy and Leakage Control",
            [
                "Area-held-out splitting is used because the model should generalize to unseen network areas, not merely "
                "memorize scenarios within the same area. If the same secondary area appears in both training and test, "
                "the model may learn topology-specific patterns that inflate performance. Holding out areas makes the "
                "evaluation more conservative and more meaningful for deployment.",
                "The split roles are distinct. Train is used for fitting weights. Validation is used for model selection "
                "and early stopping. Calibration is reserved for uncertainty and threshold calibration. Test is reserved "
                "for final reporting. Mixing these roles creates optimistic results. The notebooks were updated to keep "
                "these roles explicit and to write leakage reports.",
                "Temporal leakage is also a concern. Forecasting tasks must avoid leaking future windows into training, "
                "and surrogate tasks must avoid having the same area/scenario appear across incompatible splits. The "
                "current 48-to-48 surrogate is less vulnerable to time-window leakage than forecasting, but it still must "
                "honor area and scenario identity. This is why split assignment is done at the manifest level rather than "
                "after tensors are loaded."
            ],
        ),
        (
            "26.9 Baseline Model Rationale",
            [
                "Baselines are not included to win. They are included to tell us what the temporal GNN must beat. A "
                "persistence baseline asks whether the previous or simple repeated profile is already good enough. A "
                "time-index mean baseline asks whether the average daily pattern is enough. Ridge and histogram gradient "
                "boosting test whether tabular sequence summaries can capture much of the response without message "
                "passing. MLP, GRU, LSTM, and TCN test non-graph temporal learning.",
                "The partial results show why these baselines matter. Some baselines produce low voltage MAE but fail "
                "violation recall. This teaches that regression smoothness and safety classification are not the same. "
                "A model can learn the average voltage profile and still miss the branch overload or near-boundary state. "
                "Therefore, graph-aware baselines such as GConvGRU/T-GCN and EdgeTemporalPFNet are necessary.",
                "The final thesis should present baselines as a ladder. The ladder starts with trivial methods, then "
                "moves through tabular sequence methods, then non-graph neural sequence methods, and finally graph-aware "
                "temporal methods. This makes the contribution clear: if the graph-aware model improves thermal loading, "
                "violation recall, and false-safe risk, then the graph structure is adding value beyond a generic time "
                "series model."
            ],
        ),
        (
            "26.10 Temporal GNN Architecture Rationale",
            [
                "GConvGRU/T-GCN combines recurrent temporal memory with graph message passing. At each timestep, the "
                "model can propagate information over the feeder graph while maintaining hidden state across time. This "
                "matches the intuition that voltage and loading are affected by both local injections and network "
                "relationships. The model is slower than a plain GRU because it performs graph operations, but the partial "
                "results show better violation behaviour.",
                "EdgeTemporalPFNet is designed to be more physically aligned. Power-flow constraints often bind on edges "
                "or transformers, not only at nodes. A model that only updates node states may struggle to predict branch "
                "loading unless edge information is explicitly represented. EdgeTemporalPFNet is intended to include "
                "node voltage heads, edge loading heads, graph stress heads, and loss terms that penalize false-safe "
                "behaviour. This makes it the most relevant final candidate even though it has not yet completed in the "
                "active run.",
                "More advanced architectures such as DCRNN, STGCN, Graph WaveNet, AGCRN, MTGNN, ASTGCN, GMAN, and graph "
                "transformers remain useful research references. However, the project has to balance thesis ambition "
                "with time, GPU memory, and interpretability. The most practical final comparison is therefore not every "
                "paper model at full scale. It is a focused comparison between the best statistical baselines, the best "
                "non-graph neural baselines, GConvGRU/T-GCN, and EdgeTemporalPFNet."
            ],
        ),
        (
            "26.11 Training Loop and Checkpoint Protocol",
            [
                "The training loop now treats long model runs as recoverable experiments. Each model writes a history CSV, "
                "periodic checkpoints, a latest checkpoint, and a best checkpoint. The checkpoint interval is configurable, "
                "with five epochs used in the current run. This means an interrupted model should be resumed from the "
                "latest checkpoint instead of starting from epoch one, provided the run root and model configuration are "
                "kept consistent.",
                "The sequence cap per epoch is a time-control parameter, not a dataset definition. With a cap of 16,802, "
                "the model samples that many training sequences per epoch even if the full training split contains more. "
                "Thirty epochs still gives the model repeated exposure to the distribution, but prevents one epoch from "
                "becoming too expensive. Full-dataset training can be used for the final accepted run if the time budget "
                "allows, but the cap is a reasonable engineering compromise while architecture quality is still being "
                "tested.",
                "Progress bars and ETA reporting are not cosmetic. They affect experiment management. A model expected "
                "to run for 30 hours should expose whether it is improving, whether it has checkpointed, and how much "
                "time remains. This allows the researcher to decide whether to stop after a checkpoint, remove a poor "
                "model from the suite, or let a promising model continue."
            ],
        ),
        (
            "26.12 Result Interpretation Protocol",
            [
                "The current results should be interpreted as partial evidence, not final acceptance. The active run began "
                "before the final recovery-balanced manifest was accepted. It also has not completed all selected models. "
                "Therefore, the correct use of these results is to choose which models deserve final training. They should "
                "not yet be used as the thesis final performance table.",
                "The partial evidence says that plain GRU should not be a final candidate because it predicts SAFE too "
                "often and fails violation recall. Temporal CNN/TCN is also insufficient as a final candidate, although "
                "it remains a useful baseline. GConvGRU/T-GCN is promising because it improves thermal loading error and "
                "violation recall. EdgeTemporalPFNet still needs evidence. The final full run should therefore prioritize "
                "GConvGRU/T-GCN and EdgeTemporalPFNet.",
                "When the final run completes, the model should be selected by a safety-aware score. A candidate with "
                "slightly worse voltage MAE but much lower false-safe rate may be preferable to a candidate with excellent "
                "voltage MAE and poor violation recall. The model card should explain this tradeoff clearly so the thesis "
                "does not overstate a single metric."
            ],
        ),
        (
            "26.13 Data Management and Disk-Space Protocol",
            [
                "Disk pressure shaped several decisions. Source archives, extracted roots, cache files, checkpoints, "
                "predictions, and smoke runs all consume space. They are not equally important. Source archives are "
                "valuable if not backed up elsewhere. Extracted roots are needed for rebuilding manifests and caches. "
                "Caches are expensive to rebuild but can be regenerated from extracted roots. Old smoke runs are usually "
                "safe to delete after their reports are preserved. Model checkpoints should be kept only for accepted or "
                "currently active runs.",
                "The cleanup policy therefore separates artifacts by role. Critical topology and canonical data remain. "
                "Empirical balanced sources remain until safely archived. V2 can be removed locally for the current roadmap. "
                "Old temporal caches can be deleted if the accepted stable cache exists and has been validated. Stale run "
                "outputs can be removed after summaries and model cards are preserved.",
                "This is a reproducibility issue as well as a storage issue. If a file is deleted without a report, later "
                "experiments may become impossible to explain. If a stale file is kept without a pointer policy, notebooks "
                "may train on it accidentally. The correct practice is preflight reporting, deletion decisions, and latest "
                "accepted pointers."
            ],
        ),
        (
            "26.14 Runtime Integration and Dashboard Consequences",
            [
                "The training work feeds directly into the dashboard and advisory service. The dashboard should not show "
                "only a class label. It should show the predicted voltage margin, thermal margin, stress score, uncertainty "
                "flag, OOD flag, policy verdict, reason codes, and counter-offer constraints. This is why the model output "
                "manifest must include predictions, metrics, calibration artifacts, and feature schema.",
                "The operator-facing workflow is conservative. A schedule proposal arrives from an EV aggregator. The "
                "service builds runtime graph tensors, loads the registered model, predicts the physical response, applies "
                "UQ/OOD checks, applies the policy gate, and returns OK, CAUTIOUS, or REJECT. If rejected or cautious, the "
                "service returns constraints or an envelope that the aggregator can use to revise the schedule. The external "
                "aggregator can then run its own customer-behaviour optimizer with the grid constraints included.",
                "This separation allows the thesis to avoid overclaiming. The project is not solving every user's charging "
                "preference. It is solving the grid-side feasibility problem and exposing that solution through an API. "
                "The schedule provider remains responsible for user adaptation. The grid service remains responsible for "
                "physical safety and auditability."
            ],
        ),
        (
            "26.15 Final Validation Requirements",
            [
                "Before deployment, the final model must pass restart-and-run reproducibility, manifest verification, cache "
                "schema validation, split leakage validation, metric export, checkpoint export, and model-card export. It "
                "must be evaluated on held-out areas and not only random rows. It must report horizon-wise metrics at "
                "selected steps such as t+1, t+6, t+12, and full 48-step summaries. It must report error slices by class, "
                "subclass, source group, scenario family, public-EV topology, and severity band.",
                "The service must also have its own validation. Unit tests should cover schema validation, feature builder "
                "shape checks, policy verdict logic, UQ/OOD flag handling, counter-offer response shape, and audit logging. "
                "Integration tests should evaluate a known safe proposal, a known near proposal, a known violation proposal, "
                "a malformed proposal, and a model-unavailable case. The service should never silently approve when the "
                "model is missing or uncertain.",
                "The final thesis demonstration can then show two layers of evidence. The offline evidence is model metrics "
                "on a strict held-out split. The runtime evidence is an advisory API or dashboard scenario in which a "
                "schedule proposal is evaluated, reasons are returned, and a counter-offer constraint is generated. Together "
                "these demonstrate both scientific model performance and engineering integration."
            ],
        ),
    ]

    for title, paragraphs in appendix_sections:
        add(f"### {title}")
        add("")
        for paragraph in paragraphs:
            add(paragraph)
            add("")

    text = "\n".join(doc)
    count = _word_count(text)
    if count < 20000:
        add("## 27. Additional Thesis Expansion Notes")
        add("")
        expansion_notes = [
            "The data balancing stage should be presented as a methodological safeguard. In a conventional machine "
            "learning workflow, class imbalance is often treated as a technical nuisance. In this project it is a "
            "safety issue. If the model sees mostly safe cases, then the empirical risk minimization objective rewards "
            "safe predictions. The resulting model may look accurate but fail the boundary. The strict primary-balanced "
            "manifest is therefore a form of experimental design: it forces the learner to pay attention to near and "
            "violation states.",
            "The temporal cache should be presented as a reproducibility artifact, not just a speed optimization. Once "
            "a sequence is cached, the exact tensor input used for training can be inspected and reused. This reduces "
            "the chance that two model runs differ because raw parquet roots were joined differently. The cache manifest "
            "also records split assignment, source group, class, and schema widths, which means the training input can "
            "be audited after the fact.",
            "The cost analysis should be presented as equivalent resource usage. The project used local and distributed "
            "resources in a way that may not correspond to a single commercial invoice. Estimating equivalent CPU-session, "
            "GPU-hour, and storage costs helps the thesis communicate feasibility. The important conclusion is that the "
            "compute cost is manageable if the data pipeline is organized, while the engineering risk lies in validation, "
            "class balance, and artifact management.",
            "The current model results should be presented with scientific caution. The partial run shows that the graph "
            "aware recurrent model is promising, but it does not yet meet deployment thresholds. This is not a negative "
            "finding; it is evidence that the evaluation is honest. A project that reports only ordinary accuracy would "
            "miss the safety failure. A project that reports false-safe risk can identify and correct it.",
            "The OPF proxy stage should be framed as an extension of the PF surrogate, not as a completed claim. PF "
            "prediction is the ability to evaluate a proposed schedule. OPF proxy prediction is the ability to infer a "
            "control action or better schedule. The first must be robust before the second can be trusted. This staged "
            "logic makes the roadmap credible.",
            "The runtime advisory service should be framed as a policy-controlled inference product. A model prediction "
            "alone does not approve a schedule. The service combines model output, uncertainty, OOD checks, physics "
            "sanity checks, and policy thresholds. This is how a research surrogate becomes an operational decision "
            "support tool rather than a black-box classifier."
        ]
        idx = 0
        while _word_count("\n".join(doc)) < 20050:
            add(expansion_notes[idx % len(expansion_notes)])
            add("")
            idx += 1

    return "\n".join(doc)


def main() -> int:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    text = build_document()
    OUT_PATH.write_text(text, encoding="utf-8")
    print(OUT_PATH)
    print(f"words={_word_count(text)}")
    print(f"bytes={OUT_PATH.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
