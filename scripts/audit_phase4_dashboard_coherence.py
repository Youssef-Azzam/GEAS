"""Audit Phase 4 solver labels against final-twin dashboard payloads.

This script is intentionally diagnostic: it does not mutate artefacts.  It
checks whether Phase 4 labels, scenario semantics, topology ratings, and
dashboard lazy chunks are coherent enough to trust for inspection or surrogate
training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root. Defaults to current working directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a text report.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    report = run_audit(root)
    if args.json:
        print(json.dumps(report, indent=2, default=_json_default))
    else:
        print(_format_text_report(report))


def run_audit(root: Path) -> dict[str, Any]:
    phase4_meta = _read_json(root / "implementation_root" / "solver" / "latest_snapshot.json")
    topology_meta = _read_json(root / "implementation_root" / "topology" / "phase3_8" / "latest_snapshot.json")
    scenario_root = Path(phase4_meta["scenario_root"])
    solver_root = Path(phase4_meta["solver_root"])
    topology_root = Path(topology_meta["topology_root"])
    final_root = root / "dashboard" / "public" / "data" / "final-twin"

    scenario = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    time_grid = pd.read_parquet(scenario_root / "time_grid.parquet")
    injections = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
    nodal = pd.read_parquet(
        scenario_root / "nodal_injections.parquet",
        columns=[
            "scenario_id",
            "step",
            "ukpn_region_id",
            "simbench_node_id",
            "asset_id",
            "asset_type",
            "synthetic_bus_id",
            "component",
            "active_power_kw",
            "q_mvar",
            "assigned_kw",
            "confidence",
        ],
    )
    summary = pd.read_parquet(solver_root / "solver_scenario_summary.parquet")
    steps = pd.read_parquet(solver_root / "solver_step_results.parquet")
    public_profile = pd.read_parquet(scenario_root / "public_ev_behaviour_profile.parquet")

    report: dict[str, Any] = {
        "snapshot": {
            "scenario_batch_id": phase4_meta.get("scenario_batch_id"),
            "topology_snapshot_id": phase4_meta.get("topology_snapshot_id"),
            "topology_source": phase4_meta.get("topology_source"),
            "route_truth_status": phase4_meta.get("route_truth_status"),
        },
        "counts": _count_section(scenario, time_grid, injections, nodal, steps, summary, public_profile),
        "solver_summary_coherence": _solver_summary_coherence(summary, steps),
        "scenario_family_semantics": _scenario_family_semantics(scenario, nodal),
        "headroom_formula": _headroom_formula(steps),
        "public_profile_diversity": _public_profile_diversity(scenario, nodal),
    }

    if (solver_root / "solver_line_step_results.parquet").exists() and (topology_root / "electrical_edges.parquet").exists():
        report["worst_elements_and_ratings"] = _worst_elements_and_ratings(solver_root, topology_root)

    if final_root.exists():
        report["dashboard_payload"] = _dashboard_payload_checks(final_root)

    report["readiness_flags"] = _readiness_flags(report)
    return report


def _count_section(
    scenario: pd.DataFrame,
    time_grid: pd.DataFrame,
    injections: pd.DataFrame,
    nodal: pd.DataFrame,
    steps: pd.DataFrame,
    summary: pd.DataFrame,
    public_profile: pd.DataFrame,
) -> dict[str, Any]:
    time_utc = pd.to_datetime(time_grid["time_utc"], errors="coerce", utc=True).sort_values()
    deltas = time_utc.diff().dropna().dt.total_seconds().div(60)
    return {
        "scenario_count": int(len(scenario)),
        "horizon_steps_unique": _int_list(scenario.get("horizon_steps", pd.Series(dtype=float)).dropna().unique()),
        "manifest_time_resolution_minutes_unique": _int_list(
            scenario.get("time_resolution_minutes", pd.Series(dtype=float)).dropna().unique()
        ),
        "actual_time_grid_delta_minutes_unique": sorted({float(value) for value in deltas.dropna().unique()}),
        "time_grid_rows": int(len(time_grid)),
        "injection_timeseries_rows": int(len(injections)),
        "nodal_injection_rows": int(len(nodal)),
        "solver_step_rows": int(len(steps)),
        "solver_summary_rows": int(len(summary)),
        "public_profile_source": str(public_profile.get("profile_source", pd.Series([""])).iloc[0])
        if not public_profile.empty
        else "",
        "dundee_sessions_used": int(public_profile.get("dundee_sessions_used", pd.Series([0])).iloc[0])
        if not public_profile.empty
        else 0,
    }


def _solver_summary_coherence(summary: pd.DataFrame, steps: pd.DataFrame) -> dict[str, Any]:
    agg = (
        steps.groupby("scenario_id", dropna=False)
        .agg(
            step_count=("step", "count"),
            stress_max_from_steps=("stress_score", "max"),
            v_min_from_steps=("v_min_pu", "min"),
            v_max_from_steps=("v_max_pu", "max"),
            line_loading_max_from_steps=("line_loading_max_percent", "max"),
            trafo_loading_max_from_steps=("trafo_loading_max_percent", "max"),
            max_loading_from_steps=("max_loading_percent", "max"),
            convergence_rate_from_steps=("converged", "mean"),
        )
        .reset_index()
    )
    joined = summary.merge(agg, on="scenario_id", how="outer", indicator=True)
    pairs = [
        ("stress_max", "stress_max_from_steps"),
        ("v_min_pu", "v_min_from_steps"),
        ("v_max_pu", "v_max_from_steps"),
        ("line_loading_max_percent", "line_loading_max_from_steps"),
        ("trafo_loading_max_percent", "trafo_loading_max_from_steps"),
        ("max_loading_percent", "max_loading_from_steps"),
        ("convergence_rate", "convergence_rate_from_steps"),
    ]
    diffs = {}
    for left, right in pairs:
        diffs[left] = float(
            (
                pd.to_numeric(joined[left], errors="coerce")
                - pd.to_numeric(joined[right], errors="coerce")
            )
            .abs()
            .max()
        )
    return {
        "join_counts": _value_counts(joined["_merge"]),
        "step_count_min": int(agg["step_count"].min()),
        "step_count_max": int(agg["step_count"].max()),
        "max_abs_diffs": diffs,
        "converged_step_fraction": float(steps["converged"].mean()),
        "missing_injection_nodes_max": int(pd.to_numeric(steps["missing_injection_node_count"], errors="coerce").max()),
        "overall_tier_counts": _value_counts(summary["overall_tier"]),
    }


def _scenario_family_semantics(scenario: pd.DataFrame, nodal: pd.DataFrame) -> dict[str, Any]:
    family_multipliers = (
        scenario.groupby("scenario_family", dropna=False)
        .agg(
            scenario_count=("scenario_id", "size"),
            public_multiplier_min=("public_ev_multiplier", "min"),
            public_multiplier_median=("public_ev_multiplier", "median"),
            public_multiplier_max=("public_ev_multiplier", "max"),
            depot_multiplier_min=("depot_ev_multiplier", "min"),
            depot_multiplier_median=("depot_ev_multiplier", "median"),
            depot_multiplier_max=("depot_ev_multiplier", "max"),
        )
        .reset_index()
    )
    base = scenario[scenario["scenario_family"].astype(str).eq("base_no_ev")]
    base_ids = set(base["scenario_id"].astype(str))
    base_nodal = nodal[nodal["scenario_id"].astype(str).isin(base_ids)].copy()
    if base_nodal.empty:
        base_components: list[dict[str, Any]] = []
    else:
        base_components = (
            base_nodal.groupby(["component", "asset_type"], dropna=False)
            .agg(
                rows=("active_power_kw", "size"),
                total_kw=("active_power_kw", "sum"),
                max_kw=("active_power_kw", "max"),
                asset_count=("asset_id", "nunique"),
            )
            .reset_index()
            .to_dict(orient="records")
        )

    return {
        "family_multiplier_summary": family_multipliers.to_dict(orient="records"),
        "base_no_ev_scenario_count": int(len(base)),
        "base_no_ev_public_multiplier_nonzero": int((pd.to_numeric(base["public_ev_multiplier"], errors="coerce") > 0).sum()),
        "base_no_ev_depot_multiplier_nonzero": int((pd.to_numeric(base["depot_ev_multiplier"], errors="coerce") > 0).sum()),
        "base_no_ev_nodal_components": base_components,
    }


def _headroom_formula(steps: pd.DataFrame) -> dict[str, Any]:
    frame = steps.copy()
    loading = pd.to_numeric(frame["max_loading_percent"], errors="coerce")
    injected = pd.to_numeric(frame["incremental_load_mw"], errors="coerce")
    headroom = pd.Series(np.nan, index=frame.index, dtype=float)
    mask = loading > 0
    headroom.loc[mask] = np.maximum(0, injected.loc[mask] * ((100.0 - loading.loc[mask]) / loading.loc[mask]))
    return {
        "rows": int(len(frame)),
        "headroom_zero_rows": int((headroom == 0).sum()),
        "headroom_positive_rows": int((headroom > 0).sum()),
        "headroom_null_rows": int(headroom.isna().sum()),
        "rows_max_loading_ge_100": int((loading >= 100).sum()),
        "rows_max_loading_lt_100": int((loading < 100).sum()),
        "max_loading_percent_quantiles": {
            str(q): float(loading.quantile(q)) for q in [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
        },
    }


def _public_profile_diversity(scenario: pd.DataFrame, nodal: pd.DataFrame) -> dict[str, Any]:
    public = nodal[nodal["component"].astype(str).eq("public_ev_ambient")].copy()
    if public.empty:
        return {"status": "no_public_ev_ambient_rows"}
    counts = (
        public.groupby("scenario_id", dropna=False)
        .agg(asset_count=("asset_id", "nunique"), total_kw=("active_power_kw", "sum"))
        .reset_index()
        .merge(scenario[["scenario_id", "scenario_family", "ukpn_region_id"]], on="scenario_id", how="left")
    )
    choice = counts.sort_values(["asset_count", "total_kw"], ascending=False).head(1)
    if choice.empty:
        return {"status": "no_public_scenario_choice"}
    scenario_id = str(choice.iloc[0]["scenario_id"])
    chosen = public[public["scenario_id"].astype(str).eq(scenario_id)]
    pivot = (
        chosen.pivot_table(index="step", columns="asset_id", values="active_power_kw", aggfunc="sum")
        .fillna(0.0)
        .sort_index()
    )
    normalized = []
    for column in pivot.columns:
        values = pivot[column].to_numpy(dtype=float)
        peak = values.max()
        if peak > 0:
            normalized.append(tuple(np.round(values / peak, 6)))
    return {
        "scenario_id": scenario_id,
        "scenario_family": str(choice.iloc[0]["scenario_family"]),
        "ukpn_region_id": str(choice.iloc[0]["ukpn_region_id"]),
        "public_asset_count": int(pivot.shape[1]),
        "unique_normalized_profile_count": int(len(set(normalized))),
        "first_two_asset_corr": float(np.corrcoef(pivot.iloc[:, 0], pivot.iloc[:, 1])[0, 1])
        if pivot.shape[1] >= 2
        else None,
        "asset_peak_kw_min": float(pivot.max().min()) if pivot.shape[1] else None,
        "asset_peak_kw_median": float(pivot.max().median()) if pivot.shape[1] else None,
        "asset_peak_kw_max": float(pivot.max().max()) if pivot.shape[1] else None,
    }


def _worst_elements_and_ratings(solver_root: Path, topology_root: Path) -> dict[str, Any]:
    lines = pd.read_parquet(
        solver_root / "solver_line_step_results.parquet",
        columns=[
            "scenario_id",
            "step",
            "ukpn_region_id",
            "synthetic_cable_id",
            "cable_role",
            "route_length_km",
            "loading_percent",
            "p_from_mw",
            "q_from_mvar",
            "i_from_ka",
        ],
    )
    trafos = pd.read_parquet(
        solver_root / "solver_trafo_step_results.parquet",
        columns=[
            "scenario_id",
            "step",
            "ukpn_region_id",
            "synthetic_transformer_link_id",
            "rated_power_mva",
            "loading_percent",
            "p_hv_mw",
            "q_hv_mvar",
        ],
    )
    edges = pd.read_parquet(
        topology_root / "electrical_edges.parquet",
        columns=[
            "synthetic_cable_id",
            "cable_role",
            "edge_class",
            "is_service_connection",
            "route_truth_status",
            "nominal_voltage_kv",
            "route_length_km",
            "ampacity_a",
            "thermal_rating_kva",
            "estimated_downstream_kw",
        ],
    )
    worst_lines = lines.nlargest(10, "loading_percent").merge(
        edges, on="synthetic_cable_id", how="left", suffixes=("_solver", "_topology")
    )
    worst_trafos = trafos.nlargest(10, "loading_percent")
    rating_stats = (
        edges.groupby(["edge_class", "cable_role", "is_service_connection"], dropna=False)
        .agg(
            n=("synthetic_cable_id", "size"),
            ampacity_min=("ampacity_a", "min"),
            ampacity_median=("ampacity_a", "median"),
            ampacity_max=("ampacity_a", "max"),
            length_median_km=("route_length_km", "median"),
            length_p95_km=("route_length_km", lambda values: float(pd.to_numeric(values, errors="coerce").quantile(0.95))),
            rating_median_kva=("thermal_rating_kva", "median"),
            downstream_p95_kw=(
                "estimated_downstream_kw",
                lambda values: float(pd.to_numeric(values, errors="coerce").quantile(0.95)),
            ),
        )
        .reset_index()
        .sort_values("n", ascending=False)
    )
    return {
        "worst_lines": worst_lines.to_dict(orient="records"),
        "worst_trafos": worst_trafos.to_dict(orient="records"),
        "edge_rating_stats": rating_stats.to_dict(orient="records"),
    }


def _dashboard_payload_checks(final_root: Path) -> dict[str, Any]:
    scenario_index = _read_json(final_root / "scenario_index.json")
    missing_chunks: list[dict[str, str]] = []
    for item in scenario_index:
        region_key = str(item.get("region_key", ""))
        scenario_id = str(item.get("scenario_id", ""))
        path = final_root / "regions" / region_key / "scenario-loads" / f"{_safe_chunk_name(scenario_id)}.json"
        if not path.exists():
            missing_chunks.append({"scenario_id": scenario_id, "region_key": region_key})

    high = max(scenario_index, key=lambda item: float(item.get("max_loading_percent") or 0), default=None)
    local_vs_global: dict[str, Any] = {}
    if high:
        region_key = str(high["region_key"])
        scenario_id = str(high["scenario_id"])
        payload = _read_json(final_root / "regions" / region_key / "scenario-loads" / f"{_safe_chunk_name(scenario_id)}.json")
        asset_peaks: dict[str, float] = {}
        for row in payload.get("asset_step_loads", []):
            asset_id = str(row.get("asset_id", ""))
            asset_peaks[asset_id] = max(asset_peaks.get(asset_id, 0.0), float(row.get("active_power_kw") or 0.0))
        low_asset_id = min(asset_peaks, key=asset_peaks.get) if asset_peaks else ""
        worst_line = max(payload.get("line_step_results", []), key=lambda row: float(row.get("loading_percent") or 0), default={})
        worst_trafo = max(payload.get("trafo_step_results", []), key=lambda row: float(row.get("loading_percent") or 0), default={})
        critical_type = (
            "line"
            if float(worst_line.get("loading_percent") or 0) >= float(worst_trafo.get("loading_percent") or 0)
            else "trafo"
        )
        local_vs_global = {
            "scenario_id": scenario_id,
            "scenario_family": high.get("scenario_family"),
            "region_key": region_key,
            "scenario_index_max_loading_percent": high.get("max_loading_percent"),
            "chosen_low_load_asset_id": low_asset_id,
            "chosen_low_load_asset_peak_kw": asset_peaks.get(low_asset_id),
            "active_asset_count_in_chunk": len(asset_peaks),
            "critical_element_type": critical_type,
            "critical_element": worst_line if critical_type == "line" else worst_trafo,
        }

    return {
        "scenario_index_count": len(scenario_index),
        "missing_chunk_count": len(missing_chunks),
        "missing_chunk_examples": missing_chunks[:5],
        "local_asset_vs_global_critical_example": local_vs_global,
    }


def _readiness_flags(report: dict[str, Any]) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    counts = report.get("counts", {})
    flags["time_grid_is_30_minutes"] = counts.get("actual_time_grid_delta_minutes_unique") == [30.0]
    summary = report.get("solver_summary_coherence", {})
    flags["solver_summary_matches_step_results"] = (
        summary.get("join_counts", {}).get("both") == counts.get("scenario_count")
        and all(float(value) <= 1e-9 for value in summary.get("max_abs_diffs", {}).values())
    )
    semantics = report.get("scenario_family_semantics", {})
    flags["base_no_ev_has_no_ev_load"] = (
        semantics.get("base_no_ev_public_multiplier_nonzero") == 0
        and semantics.get("base_no_ev_depot_multiplier_nonzero") == 0
        and all(float(row.get("total_kw", 0.0) or 0.0) == 0.0 for row in semantics.get("base_no_ev_nodal_components", []))
    )
    profile = report.get("public_profile_diversity", {})
    flags["public_station_profiles_have_shape_diversity"] = int(profile.get("unique_normalized_profile_count") or 0) > 1
    dashboard = report.get("dashboard_payload", {})
    flags["all_dashboard_scenario_chunks_exist"] = dashboard.get("missing_chunk_count", 0) == 0
    flags["gnn_training_labels_recommended"] = all(
        flags[key]
        for key in [
            "time_grid_is_30_minutes",
            "solver_summary_matches_step_results",
            "base_no_ev_has_no_ev_load",
            "public_station_profiles_have_shape_diversity",
            "all_dashboard_scenario_chunks_exist",
        ]
    )
    return flags


def _format_text_report(report: dict[str, Any]) -> str:
    lines = [
        "Phase 4 / Dashboard Coherence Audit",
        "=" * 35,
        "",
        f"Scenario batch: {report['snapshot'].get('scenario_batch_id')}",
        f"Topology: {report['snapshot'].get('topology_snapshot_id')} ({report['snapshot'].get('topology_source')})",
        "",
        "Readiness flags:",
    ]
    for key, value in report["readiness_flags"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "Counts:", json.dumps(report["counts"], indent=2, default=_json_default)])
    lines.extend(["", "Solver summary coherence:", json.dumps(report["solver_summary_coherence"], indent=2, default=_json_default)])
    lines.extend(["", "Scenario family semantics:", json.dumps(report["scenario_family_semantics"], indent=2, default=_json_default)])
    lines.extend(["", "Headroom formula:", json.dumps(report["headroom_formula"], indent=2, default=_json_default)])
    lines.extend(["", "Public profile diversity:", json.dumps(report["public_profile_diversity"], indent=2, default=_json_default)])
    if "dashboard_payload" in report:
        lines.extend(["", "Dashboard payload:", json.dumps(report["dashboard_payload"], indent=2, default=_json_default)])
    if "worst_elements_and_ratings" in report:
        worst = report["worst_elements_and_ratings"]
        lines.extend(
            [
                "",
                "Worst elements and ratings:",
                json.dumps(
                    {
                        "worst_lines": worst["worst_lines"][:3],
                        "worst_trafos": worst["worst_trafos"][:3],
                        "edge_rating_stats": worst["edge_rating_stats"],
                    },
                    indent=2,
                    default=_json_default,
                ),
            ]
        )
    return "\n".join(lines)


def _safe_chunk_name(value: Any) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(value or "unknown"))
    return safe.strip("_")[:160] or "unknown"


def _value_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).to_dict().items()}


def _int_list(values: Any) -> list[int]:
    return sorted(int(float(value)) for value in values)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return str(value)


if __name__ == "__main__":
    main()
