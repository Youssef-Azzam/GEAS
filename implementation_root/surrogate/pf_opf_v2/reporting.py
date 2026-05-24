from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def save_dataframe_all_formats(df: pd.DataFrame, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(base_path.with_suffix(".parquet"), index=False)
    df.to_json(base_path.with_suffix(".json"), orient="records", indent=2)
    df.to_csv(base_path.with_suffix(".csv"), index=False)


def dependency_report(optional_modules: list[str]) -> dict[str, dict[str, Any]]:
    import importlib.util

    report: dict[str, dict[str, Any]] = {}
    for name in optional_modules:
        spec = importlib.util.find_spec(name)
        report[name] = {
            "present": spec is not None,
            "origin": getattr(spec, "origin", None) if spec is not None else None,
        }
    return report


def build_decision(
    registry: pd.DataFrame,
    schema_report: dict[str, Any],
    scoreboard: pd.DataFrame | None = None,
    skipped: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    eligible_count = int((registry.get("status") == "eligible").sum()) if not registry.empty else 0
    schema_failed = bool(schema_report.get("blocking_failure"))
    skipped = skipped or []

    # Determine dataset identity from registry contents.
    # Per 00_Master_Plan: current cleaned v2 data is "pf_surrogate_v2_critical_clean_v0".
    suites = set(registry.get("scenario_suite", pd.Series(dtype=str)).dropna().astype(str))
    modes = set(registry.get("pf_detail_mode", pd.Series(dtype=str)).dropna().astype(str))
    if suites <= {"pf_surrogate_v2", "pf_surrogate_v2_core", "pf_surrogate_v2_min", "pf_surrogate_v2_adaptive", "pf_surrogate_v2_full"} and modes == {"critical"}:
        dataset_identity = "pf_surrogate_v2_critical_clean_v0"
    elif "pf_surrogate_v3" in suites:
        dataset_identity = "pf_surrogate_v3"
    elif modes - {"critical"}:
        dataset_identity = "pf_surrogate_v2_sampled_or_all"
    else:
        dataset_identity = "pf_surrogate_v2_unknown"

    if eligible_count == 0:
        label = "PAUSE_GENERATION_FIX_SCHEMA"
        reason = "No completed PF surrogate roots passed discovery and schema checks."
    elif schema_failed:
        label = "PAUSE_GENERATION_FIX_SCHEMA"
        reason = "At least one blocking schema or duplicate-key check failed."
    elif scoreboard is None or scoreboard.empty:
        label = "CONTINUE_GENERATION_PATCH_TRAINING_ONLY"
        reason = "Data can be ingested, but training did not produce a usable scoreboard in this run."
    else:
        best = scoreboard.sort_values("safety_weighted_score", ascending=False).iloc[0]
        false_safe = float(best.get("false_safe_rate", 1.0))
        macro_f1 = float(best.get("macro_f1", 0.0))
        if false_safe <= 0.01 and macro_f1 >= 0.75:
            label = "READY_FOR_LARGER_SHARDS"
            reason = "Final-run training metrics are directionally safe enough to continue scaling critical-state data."
        else:
            label = "KEEP_GENERATION_RUNNING"
            reason = "Schema and training completed, but safety metrics need more data/model iteration."
    return {
        "decision_label": label,
        "reason": reason,
        "dataset_identity": dataset_identity,
        "eligible_roots": eligible_count,
        "schema_failed": schema_failed,
        "claim_boundaries": {
            "critical_pf": "Critical-mode data supports critical-state/stress-boundary surrogate claims, not full time-slice PF claims.",
            "time_slice_pf": "Full PF time-slice claims require sampled or all PF detail roots.",
            "opf_proxy": "EV demand-response curtailment/maximum-served proxy only, not full AC OPF.",
            "network_truth": "Representative synthetic LV evidence anchored to UKPN/LPN areas, not hidden UKPN cable truth.",
        },
        "skipped_sections": skipped,
    }
