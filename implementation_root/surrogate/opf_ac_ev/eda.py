from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _value_counts(frame: pd.DataFrame, column: str, normalize: bool = False) -> list[dict[str, Any]]:
    if frame.empty or column not in frame.columns:
        return []
    counts = frame[column].astype("string").fillna("<NA>").value_counts(normalize=normalize, dropna=False)
    return [{column: str(index), "value": float(value) if normalize else int(value)} for index, value in counts.items()]


def _numeric_summary(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in columns:
        if frame.empty or col not in frame.columns:
            continue
        series = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            continue
        q = series.quantile([0.01, 0.05, 0.5, 0.95, 0.99])
        rows.append(
            {
                "column": col,
                "count": int(series.count()),
                "mean": float(series.mean()),
                "std": float(series.std(ddof=0)),
                "min": float(series.min()),
                "p01": float(q.loc[0.01]),
                "p05": float(q.loc[0.05]),
                "p50": float(q.loc[0.5]),
                "p95": float(q.loc[0.95]),
                "p99": float(q.loc[0.99]),
                "max": float(series.max()),
            }
        )
    return rows


def build_eda_report(
    tables: dict[str, pd.DataFrame],
    scenario_table: pd.DataFrame,
    terminal_table: pd.DataFrame,
    output_root: str | Path,
) -> dict[str, Any]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    schedule = tables.get("opf_ac_schedule_labels", pd.DataFrame())
    constraints = tables.get("opf_ac_constraint_labels", pd.DataFrame())
    tables.get("opf_ac_solver_status", pd.DataFrame())
    report: dict[str, Any] = {
        "table_shapes": {name: {"rows": int(len(frame)), "columns": int(len(frame.columns))} for name, frame in tables.items()},
        "scenario_rows": int(len(scenario_table)),
        "terminal_rows": int(len(terminal_table)),
        "solver_status_distribution": _value_counts(schedule, "solver_status_detail"),
        "pre_control_class_distribution": _value_counts(schedule, "pre_control_primary_class_canonical"),
        "post_control_class_distribution": _value_counts(schedule, "post_control_primary_class_canonical"),
        "scenario_family_distribution": _value_counts(schedule, "scenario_family"),
        "availability_model_distribution": _value_counts(schedule, "availability_model"),
        "valid_for_regression_distribution": _value_counts(schedule, "valid_for_regression"),
        "valid_for_policy_distribution": _value_counts(schedule, "valid_for_policy_training"),
        "terminal_time_index_distribution": _value_counts(terminal_table, "time_index"),
        "numeric_summary": _numeric_summary(
            scenario_table,
            [
                "total_original_ev_kwh",
                "total_optimized_ev_kwh",
                "total_served_ev_kwh",
                "total_unserved_ev_kwh",
                "energy_conservation_error_kwh",
                "pre_control_v_min_pu",
                "pre_control_max_line_loading_percent",
                "pre_control_max_trafo_loading_percent",
                "post_control_v_min_pu",
                "post_control_max_line_loading_percent",
                "post_control_max_trafo_loading_percent",
                "socp_max_slack",
                "post_pf_validation_gap",
            ],
        ),
        "terminal_numeric_summary": _numeric_summary(
            terminal_table,
            [
                "original_ev_p_kw",
                "optimized_ev_p_kw",
                "ev_cap_kw",
                "served_energy_kwh",
                "unserved_energy_kwh",
            ],
        ),
    }
    (output_root / "eda_summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _write_csv(output_root / "solver_status_distribution.csv", report["solver_status_distribution"])
    _write_csv(output_root / "post_control_class_distribution.csv", report["post_control_class_distribution"])
    _write_csv(output_root / "numeric_summary.csv", report["numeric_summary"])
    _write_plots(output_root, schedule, terminal_table, constraints)
    return report


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_plots(output_root: Path, schedule: pd.DataFrame, terminal: pd.DataFrame, constraints: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    plot_dir = output_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    if not schedule.empty and "solver_status_detail" in schedule.columns:
        ax = schedule["solver_status_detail"].astype(str).value_counts().plot(kind="bar", title="OPF solver status")
        ax.set_xlabel("status")
        ax.set_ylabel("rows")
        plt.tight_layout()
        plt.savefig(plot_dir / "solver_status_distribution.png", dpi=160)
        plt.close()
    if not schedule.empty and "total_unserved_ev_kwh" in schedule.columns:
        schedule["total_unserved_ev_kwh"].dropna().plot(kind="hist", bins=30, title="Total unserved EV energy")
        plt.xlabel("kWh")
        plt.tight_layout()
        plt.savefig(plot_dir / "unserved_ev_kwh_hist.png", dpi=160)
        plt.close()
    if not terminal.empty and {"time_index", "original_ev_p_kw", "optimized_ev_p_kw"}.issubset(terminal.columns):
        profile = terminal.groupby("time_index")[["original_ev_p_kw", "optimized_ev_p_kw"]].mean()
        profile.plot(title="Mean terminal EV power by timestep")
        plt.ylabel("kW")
        plt.tight_layout()
        plt.savefig(plot_dir / "terminal_original_vs_optimized_profile.png", dpi=160)
        plt.close()
    if not constraints.empty and {"time_index", "post_control_v_min_pu"}.issubset(constraints.columns):
        constraints.groupby("time_index")["post_control_v_min_pu"].mean().plot(title="Mean post-control v_min by timestep")
        plt.ylabel("p.u.")
        plt.tight_layout()
        plt.savefig(plot_dir / "post_control_v_min_profile.png", dpi=160)
        plt.close()
