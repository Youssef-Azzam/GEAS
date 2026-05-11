from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import DEFAULT_PROJECT_ROOT, ScenarioFactoryV3Config
from .pf_modes import is_sampled_pf_mode, sampled_pf_step_count
from .qa_gates import build_qa_gate_rows
from .reports import markdown_table, write_report
from .scenario_builder import CANARY_FAMILY_SPECS, write_pf_surrogate_v3_canary_scenarios


REQUIRED_TOPOLOGY_FILES = (
    "electrical_nodes.parquet",
    "electrical_edges.parquet",
    "topology_candidates.parquet",
    "topology_qa.parquet",
)

REQUIRED_PHYSICAL_SOLVER_FILES = (
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
    "run_manifest.json",
)

DEFAULT_PROGRESS_INTERVAL = 25

PHYSICAL_SOLVER_OUTPUTS = {
    "labels": "labels.parquet",
    "pf_node_labels": "pf_node_labels.parquet",
    "pf_edge_labels": "pf_edge_labels.parquet",
    "per_step_summary": "per_step_summary.parquet",
    "timeseries_margins": "timeseries_margins.parquet",
    "boundary_ladder_summary": "boundary_ladder_summary.parquet",
    "opf_proxy_labels": "opf_proxy_labels.parquet",
    "run_manifest": "run_manifest.json",
}

INJECTION_TIMESERIES_COLUMNS = [
    "scenario_id",
    "secondary_area_id",
    "electrical_node_id",
    "time_index",
    "injection_type",
    "p_kw",
    "q_kvar",
    "production_proxy",
    "stress_training",
    "synthetic_stress",
    "synthetic_ev_session",
    "controllable",
    "profile_source",
    "base_profile_source",
    "ev_profile_source",
    "source_dataset",
    "session_ids_json",
    "ev_session_source_mix_json",
    "ev_session_use_case_mix_json",
    "ev_charger_current_mix_json",
    "power_factor",
]


@dataclass(frozen=True)
class PhysicalSmokePaths:
    scenario_root: Path
    topology_root: Path
    solver_root: Path
    report_root: Path

    def to_record(self) -> dict[str, str]:
        return {
            "scenario_root": str(self.scenario_root),
            "topology_root": str(self.topology_root),
            "solver_root": str(self.solver_root),
            "report_root": str(self.report_root),
        }


def timestamped_smoke_id(area_count: int, created_at: datetime | None = None) -> str:
    created_at = created_at or datetime.now(timezone.utc)
    stamp = created_at.strftime("%Y%m%dT%H%M%SZ")
    return f"pf_surrogate_v3_physical_smoke{area_count}_{stamp}"


def physical_smoke_paths(
    smoke_id: str,
    project_root: Path | str | None = None,
    report_root: Path | str | None = None,
) -> PhysicalSmokePaths:
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    reports = Path(report_root) if report_root is not None else root / "implementation_root" / "reports" / "scenario_factory_v3"
    return PhysicalSmokePaths(
        scenario_root=root / "implementation_root" / "scenario_factory" / f"snapshot={smoke_id}",
        topology_root=root / "implementation_root" / "topology" / "phase3_9" / f"snapshot={smoke_id}",
        solver_root=root / "implementation_root" / "solver" / f"snapshot={smoke_id}",
        report_root=reports,
    )


def discover_physical_topology_roots(
    topology_search_root: Path | str | None = None,
    name_filters: Iterable[str] = ("pylovo_backbone_uprn_simbench", "full6700_b50", "recovery39"),
) -> list[Path]:
    root = (
        Path(topology_search_root)
        if topology_search_root is not None
        else DEFAULT_PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9"
    )
    if not root.exists():
        return []
    filters = tuple(str(item) for item in name_filters)
    direct_children = list(root.iterdir())
    search_paths = direct_children
    if not any(path.name.startswith("snapshot=") for path in direct_children):
        search_paths = list(root.rglob("snapshot=*"))
    candidates = []
    for path in sorted(search_paths, key=lambda item: item.stat().st_mtime if item.exists() else 0, reverse=True):
        if not path.is_dir():
            continue
        if filters and not any(token in path.name for token in filters):
            continue
        if all((path / name).exists() for name in REQUIRED_TOPOLOGY_FILES):
            candidates.append(path)
    return candidates


def build_topology_area_index(topology_roots: Iterable[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in topology_roots:
        candidates_path = root / "topology_candidates.parquet"
        qa_path = root / "topology_qa.parquet"
        if not candidates_path.exists():
            continue
        try:
            candidates = pd.read_parquet(candidates_path)
        except Exception:
            continue
        qa = _safe_read_parquet(qa_path)
        qa_by_area = qa.set_index("secondary_area_id").to_dict("index") if "secondary_area_id" in qa.columns else {}
        for _, row in candidates.iterrows():
            area_id = str(row.get("secondary_area_id", "")).strip()
            if not area_id or area_id in seen:
                continue
            seen.add(area_id)
            qa_row = qa_by_area.get(area_id, {})
            rows.append(
                {
                    "secondary_area_id": area_id,
                    "topology_root": str(root),
                    "topology_root_name": root.name,
                    "topology_candidate_id": str(row.get("topology_candidate_id", "")),
                    "service_terminal_count": _safe_int(row.get("service_terminal_count")),
                    "load_bus_count": _safe_int(row.get("load_bus_count")),
                    "edge_count": _safe_int(row.get("edge_count")),
                    "customer_count_proxy": _safe_float(row.get("customer_count_proxy")),
                    "onan_kva_total": _safe_float(row.get("onan_kva_total")),
                    "production_base_invalid": _safe_bool(row.get("production_base_invalid")),
                    "visual_hard": _safe_bool(qa_row.get("visual_hard", row.get("qa_visual_hard"))),
                    "density_hard": _safe_bool(qa_row.get("density_hard", row.get("qa_density_hard"))),
                    "topology_hard": _safe_bool(qa_row.get("topology_hard", row.get("qa_topology_hard"))),
                }
            )
    return pd.DataFrame(rows)


def select_physical_smoke_areas(
    report_root: Path | str | None = None,
    topology_search_root: Path | str | None = None,
    area_count: int = 100,
    topology_name_filters: Iterable[str] = ("pylovo_backbone_uprn_simbench", "full6700_b50", "recovery39"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    report_root = Path(report_root) if report_root is not None else DEFAULT_PROJECT_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    base_loads = pd.read_parquet(report_root / "base_load_calibration.parquet")
    pcc = pd.read_parquet(report_root / "pcc_assignment.parquet")
    rollup = pd.read_parquet(report_root / "secondary_primary_rollup_constraints.parquet")
    topology_index = build_topology_area_index(
        discover_physical_topology_roots(topology_search_root, topology_name_filters)
    )

    assigned = pcc[pcc["status"].astype(str).str.lower().eq("assigned")].copy()
    if assigned.empty:
        assigned_pcc = pd.DataFrame(
            columns=[
                "secondary_area_id",
                "assigned_pcc_count",
                "total_pcc_headroom_kw",
                "max_pcc_utilisation_percent",
            ]
        )
    else:
        assigned_pcc = (
            assigned.groupby("secondary_area_id", dropna=True)
            .agg(
                assigned_pcc_count=("asset_id", "count"),
                total_pcc_headroom_kw=("pcc_path_thermal_headroom_kw", _sum_numeric),
                max_pcc_utilisation_percent=("utilisation_percent", _max_numeric),
            )
            .reset_index()
        )
    frame = (
        base_loads.merge(assigned_pcc, on="secondary_area_id", how="outer")
        .merge(
            rollup[
                [
                    "secondary_area_id",
                    "constraint_status",
                    "secondary_transformer_headroom_kw",
                    "base_load_pct_of_transformer_rating",
                    "primary_bridge_evidence_level",
                ]
            ],
            on="secondary_area_id",
            how="outer",
        )
        .merge(topology_index, on="secondary_area_id", how="outer")
    )
    frame["assigned_pcc_count"] = pd.to_numeric(frame["assigned_pcc_count"], errors="coerce").fillna(0).astype(int)
    frame["total_pcc_headroom_kw"] = pd.to_numeric(frame["total_pcc_headroom_kw"], errors="coerce").fillna(0.0)
    frame["base_peak_kw"] = pd.to_numeric(frame.get("base_peak_kw", 0.0), errors="coerce").fillna(0.0)
    frame["transformer_kva"] = pd.to_numeric(frame.get("transformer_kva", 0.0), errors="coerce").fillna(0.0)
    frame["selection_eligible"] = frame.apply(_is_smoke_eligible, axis=1)
    frame["rejection_reasons"] = frame.apply(_smoke_rejection_reasons, axis=1)

    eligible = frame[frame["selection_eligible"]].copy()
    eligible = eligible.sort_values(
        ["assigned_pcc_count", "total_pcc_headroom_kw", "base_peak_kw", "secondary_area_id"],
        ascending=[False, False, False, True],
    ).head(area_count)
    selected_ids = set(eligible["secondary_area_id"].astype(str))
    frame["selected_for_smoke"] = frame["secondary_area_id"].astype(str).isin(selected_ids)
    rejected = frame[~frame["selected_for_smoke"]].copy()
    if len(eligible) < area_count:
        raise ValueError(f"Only {len(eligible)} smoke-eligible areas found; requested {area_count}")
    return eligible.reset_index(drop=True), rejected.reset_index(drop=True)


def write_physical_smoke_area_selection(
    report_root: Path | str | None = None,
    topology_search_root: Path | str | None = None,
    area_count: int = 100,
) -> dict[str, Path]:
    report_root = Path(report_root) if report_root is not None else DEFAULT_PROJECT_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    report_root.mkdir(parents=True, exist_ok=True)
    selected, rejected = select_physical_smoke_areas(
        report_root=report_root,
        topology_search_root=topology_search_root,
        area_count=area_count,
    )
    outputs = {
        "physical_smoke_area_selection": report_root / "physical_smoke_area_selection.parquet",
        "physical_smoke_rejections": report_root / "physical_smoke_rejections.parquet",
        "integration_gap_report": report_root / "integration_gap_report.md",
        "integration_gap_report_json": report_root / "integration_gap_report.json",
    }
    selected.to_parquet(outputs["physical_smoke_area_selection"], index=False)
    rejected.to_parquet(outputs["physical_smoke_rejections"], index=False)
    report = build_integration_gap_report(selected, rejected, report_root=report_root)
    write_report(outputs["integration_gap_report"], render_integration_gap_report(report))
    outputs["integration_gap_report_json"].write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return outputs


def build_pf_guided_evaluator_factory(
    topology_root: Path,
    report_root: Path,
    pf_detail_mode: str = "critical",
):
    from implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels import _run_single_pf
    from implementation_root.solver.stress_score import compute_timestep_stress

    base_loads = pd.read_parquet(report_root / "base_load_calibration.parquet")
    pcc = pd.read_parquet(report_root / "pcc_assignment.parquet")
    ev_sessions = pd.read_parquet(report_root / "ev_session_library.parquet")
    ev_session_lookup = _ev_session_lookup(ev_sessions)

    base_by_area = base_loads.set_index("secondary_area_id").to_dict("index")
    pcc_by_area = {
        str(area): group[group["status"].astype(str).str.lower().eq("assigned")].copy()
        for area, group in pcc.groupby("secondary_area_id", sort=False)
    }

    area_nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    area_edges = pd.read_parquet(topology_root / "electrical_edges.parquet")

    def evaluator_factory(area_id: str, family: str):
        nodes_df = area_nodes[area_nodes["secondary_area_id"].astype(str) == str(area_id)]
        edges_df = area_edges[area_edges["secondary_area_id"].astype(str) == str(area_id)]
        base_peak_kw = _safe_float(base_by_area.get(str(area_id), {}).get("base_peak_kw"), 0.0)
        transformer_kva = _safe_float(base_by_area.get(str(area_id), {}).get("transformer_kva"), 500.0)
        pcc_nodes = pcc_by_area.get(str(area_id), pd.DataFrame())
        pcc_node_ids = pcc_nodes["pcc_node_id"].dropna().tolist() if not pcc_nodes.empty else []

        base_nodes = _base_distribution_nodes(nodes_df)

        def evaluator(count: int) -> float:
            if not pcc_node_ids or nodes_df.empty:
                return 0.0

            # Simplified synthetic scenario for bisection
            scenario = pd.Series({
                "scenario_id": "bisection_eval",
                "secondary_area_id": area_id,
                "scenario_family": family,
                "base_peak_kw": base_peak_kw,
                "total_ev_peak_kw": float(count) * 7.0, # Approximate each EV as 7kW
                "pcc_headroom_kw": 9999.0, # Ignore headroom for boundary search to allow violation
                "scenario_group": "boundary",
            })

            ev_profile, _, _, ev_power_factor = _scenario_ev_replay_profile(
                scenario, ev_session_lookup, 48
            )
            base_profile = _base_profile(48)
            critical_time = _default_critical_step(family)

            base_total = base_peak_kw * float(base_profile[critical_time])
            ev_total = (float(count) * 7.0) * float(ev_profile[critical_time])

            injections = []
            for node_id, share in base_nodes:
                p_kw = base_total * share
                injections.append({
                    "electrical_node_id": node_id,
                    "p_kw": p_kw,
                    "q_kvar": _q_from_p(p_kw, 0.97)
                })

            share = 1.0 / len(pcc_node_ids)
            for node_id in pcc_node_ids:
                p_kw = ev_total * share
                injections.append({
                    "electrical_node_id": node_id,
                    "p_kw": p_kw,
                    "q_kvar": _q_from_p(p_kw, ev_power_factor)
                })

            inj_df = pd.DataFrame(injections)
            if inj_df.empty:
                return 0.0

            result = _run_single_pf(
                area_nodes=nodes_df,
                area_edges=edges_df,
                injections=inj_df,
                transformer_kva=transformer_kva,
                source_vm_pu=1.02, # Default for V3 physical
            )

            stress_result = compute_timestep_stress(
                v_min=result.get("v_min_pu"),
                v_max=result.get("v_max_pu"),
                line_loading_max=result.get("max_line_loading_percent"),
                trafo_loading_max=result.get("max_trafo_loading_percent"),
                converged=result.get("converged", False),
            )

            return float(stress_result.get("stress_score", 0.0))

        return evaluator

    return evaluator_factory


def write_smoke_topology_snapshot(
    selected_areas: pd.DataFrame,
    output_root: Path | str,
) -> dict[str, Path]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    area_ids = set(selected_areas["secondary_area_id"].astype(str))
    grouped = selected_areas.groupby("topology_root", dropna=True)
    outputs = {name: output_root / name for name in REQUIRED_TOPOLOGY_FILES}
    for file_name in REQUIRED_TOPOLOGY_FILES:
        frames = []
        for topology_root, group in grouped:
            path = Path(str(topology_root)) / file_name
            frame = pd.read_parquet(path)
            if "secondary_area_id" not in frame.columns:
                continue
            subset = frame[frame["secondary_area_id"].astype(str).isin(set(group["secondary_area_id"].astype(str)))]
            if not subset.empty:
                frames.append(subset.copy())
        merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        merged.to_parquet(outputs[file_name], index=False)
    manifest = {
        "snapshot": output_root.name.removeprefix("snapshot="),
        "created_at_utc": _now_utc(),
        "status": "complete",
        "area_count": int(len(area_ids)),
        "source_topology_roots": sorted(str(root) for root in grouped.groups),
        "required_files": list(REQUIRED_TOPOLOGY_FILES),
        "caveat": "Merged secondary-area smoke topology; representative LV topology, not hidden UKPN underground cable truth.",
    }
    (output_root / "topology_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    outputs["topology_manifest"] = output_root / "topology_manifest.json"
    return outputs


def write_v3_physical_scenario_snapshot(
    selected_areas: pd.DataFrame,
    scenario_root: Path | str,
    report_root: Path | str | None = None,
    config: ScenarioFactoryV3Config | None = None,
    timesteps: int = 48,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
) -> dict[str, Path]:
    scenario_root = Path(scenario_root)
    report_root = Path(report_root) if report_root is not None else DEFAULT_PROJECT_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    scenario_root.mkdir(parents=True, exist_ok=True)
    area_ids = [str(value) for value in selected_areas["secondary_area_id"].tolist()]
    cfg = config or ScenarioFactoryV3Config(canary_area_min=1, canary_area_max=max(100, len(area_ids)))
    cfg.validate()

    pf_evaluator_factory = None
    if cfg.boundary_search_physical_evaluator_enabled:
        pf_evaluator_factory = build_pf_guided_evaluator_factory(
            topology_root=Path(selected_areas["topology_root"].iloc[0]) if not selected_areas.empty else Path(scenario_root).parent.parent / "topology" / "phase3_9" / f"snapshot={scenario_root.name.removeprefix('snapshot=')}",
            report_root=report_root,
            pf_detail_mode=cfg.pf_detail_mode,
        )

    scenario_outputs = write_pf_surrogate_v3_canary_scenarios(
        report_root=report_root,
        output_root=scenario_root,
        config=cfg,
        area_count=len(area_ids),
        area_ids=area_ids,
        pf_evaluator_factory=pf_evaluator_factory,
    )
    scenarios = pd.read_parquet(scenario_outputs["scenarios"])
    snapshot_id = scenario_root.name.removeprefix("snapshot=")
    if "scenario_id" in scenarios.columns:
        scenarios["scenario_id"] = scenarios["scenario_id"].astype(str).str.replace(
            "pf_surrogate_v3_canary",
            snapshot_id,
            n=1,
            regex=False,
        )
        scenarios["graph_id"] = scenarios["scenario_id"]
        scenarios.to_parquet(scenario_outputs["scenarios"], index=False)
    topology_nodes = _load_smoke_topology_nodes(selected_areas)
    base_loads = pd.read_parquet(report_root / "base_load_calibration.parquet")
    pcc = pd.read_parquet(report_root / "pcc_assignment.parquet")
    ev_sessions = pd.read_parquet(report_root / "ev_session_library.parquet")

    outputs = {
        **scenario_outputs,
        "scenario_manifest_parquet": scenario_root / "scenario_manifest.parquet",
        "injection_timeseries": scenario_root / "injection_timeseries.parquet",
        "source_dataset_manifest": scenario_root / "source_dataset_manifest.json",
    }
    scenario_manifest = _build_pf_worker_manifest(scenarios, timesteps=timesteps)
    injections = _build_injection_timeseries(
        scenarios=scenarios,
        topology_nodes=topology_nodes,
        base_loads=base_loads,
        pcc_assignments=pcc,
        ev_sessions=ev_sessions,
        timesteps=timesteps,
        progress_interval=progress_interval,
        output_path=outputs["injection_timeseries"],
    )
    injection_row_count = int(injections.attrs.get("row_count", len(injections)))
    source_manifest = {
        "created_at_utc": _now_utc(),
        "scenario_root": str(scenario_root),
        "source_frames": {
            "scenario_factory_v3_scenarios": str(scenario_outputs["scenarios"]),
            "base_load_calibration": str(report_root / "base_load_calibration.parquet"),
            "ev_session_library": str(report_root / "ev_session_library.parquet"),
            "pcc_assignment": str(report_root / "pcc_assignment.parquet"),
            "physical_smoke_area_selection": str(report_root / "physical_smoke_area_selection.parquet"),
        },
        "caveat": "Representative UKPN/LPN synthetic LV digital twin; do not claim hidden UKPN LV cable truth.",
    }
    scenario_manifest.to_parquet(outputs["scenario_manifest_parquet"], index=False)
    if not outputs["injection_timeseries"].exists():
        injections.to_parquet(outputs["injection_timeseries"], index=False)
    outputs["source_dataset_manifest"].write_text(json.dumps(source_manifest, indent=2, default=str), encoding="utf-8")
    _update_json(
        scenario_root / "scenario_manifest.json",
        {
            "snapshot": snapshot_id,
            "campaign_role": "distributed_physical_pf_worker",
            "physical_smoke_exported": True,
            "pf_worker_manifest_rows": int(len(scenario_manifest)),
            "injection_timeseries_rows": injection_row_count,
            "timesteps": int(timesteps),
            "expected_pf_label_count": int(len(scenario_manifest)),
            "full_generation_started": True,
            "caveat": "Distributed V3 physical PF worker scenario records; representative UKPN/LPN synthetic LV digital twin, not hidden UKPN LV cable truth.",
        },
    )
    return outputs


def run_v3_physical_pf_smoke(
    topology_root: Path | str,
    scenario_root: Path | str,
    solver_root: Path | str,
    pf_mode: str = "peak",
    pf_detail_mode: str = "critical",
    source_vm_pu: float = 1.02,
    worker_id: str = "local_v3_smoke",
    shard_id: str = "local_v3_smoke",
    reuse_existing: bool = True,
) -> dict[str, Path]:
    topology_root = Path(topology_root)
    scenario_root = Path(scenario_root)
    solver_root = Path(solver_root)
    solver_root.mkdir(parents=True, exist_ok=True)
    from implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels import run_pf_labels

    scenario_manifest = _safe_read_parquet(scenario_root / "scenario_manifest.parquet")
    expected_scenarios = int(len(scenario_manifest))
    expected_pf_runs = _expected_pf_run_count(scenario_manifest, pf_mode=pf_mode)
    outputs = _physical_solver_outputs(solver_root)
    if reuse_existing and _core_solver_outputs_exist(outputs):
        _progress_log(f"found existing physical PF outputs in {solver_root}; finalizing wrapper manifest without rerunning PF")
        results = _load_existing_pf_results(outputs)
        checkpoint = _safe_read_json(solver_root / "pf_progress_checkpoint.json")
        runtime_seconds = _safe_float(checkpoint.get("elapsed_seconds"), 0.0)
        avg_seconds_per_scenario = runtime_seconds / max(expected_scenarios, 1)
        avg_seconds_per_pf_run = runtime_seconds / max(expected_pf_runs, 1)
        return _finalize_physical_pf_smoke_outputs(
            outputs=outputs,
            results=results,
            topology_root=topology_root,
            scenario_root=scenario_root,
            solver_root=solver_root,
            pf_mode=pf_mode,
            pf_detail_mode=pf_detail_mode,
            expected_scenarios=expected_scenarios,
            expected_pf_runs=expected_pf_runs,
            runtime_seconds=runtime_seconds,
            avg_seconds_per_scenario=avg_seconds_per_scenario,
            avg_seconds_per_pf_run=avg_seconds_per_pf_run,
        )
    _progress_log(
        "starting V3 physical PF worker; "
        f"scenarios={expected_scenarios}, expected_pf_runs={expected_pf_runs}, "
        "PF worker will report rolling average and ETA per scenario"
    )
    pf_start = time.perf_counter()
    results = run_pf_labels(
        topology_root=topology_root,
        scenario_root=scenario_root,
        label_root=solver_root,
        pf_mode=pf_mode,
        source_vm_pu=source_vm_pu,
        pf_detail_mode=pf_detail_mode,
        worker_id=worker_id,
        shard_id=shard_id,
        visual_review_status="not_run_v3_physical_worker",
        visual_waiver_applied=False,
    )
    runtime_seconds = time.perf_counter() - pf_start
    avg_seconds_per_scenario = runtime_seconds / max(expected_scenarios, 1)
    avg_seconds_per_pf_run = runtime_seconds / max(expected_pf_runs, 1)
    _progress_log(
        "V3 physical PF worker finished; "
        f"runtime={_format_duration(runtime_seconds)}, "
        f"avg={_format_duration(avg_seconds_per_scenario)}/scenario, "
        f"avg_pf={_format_duration(avg_seconds_per_pf_run)}/PF"
    )
    return _finalize_physical_pf_smoke_outputs(
        outputs=outputs,
        results=results,
        topology_root=topology_root,
        scenario_root=scenario_root,
        solver_root=solver_root,
        pf_mode=pf_mode,
        pf_detail_mode=pf_detail_mode,
        expected_scenarios=expected_scenarios,
        expected_pf_runs=expected_pf_runs,
        runtime_seconds=runtime_seconds,
        avg_seconds_per_scenario=avg_seconds_per_scenario,
        avg_seconds_per_pf_run=avg_seconds_per_pf_run,
    )


def write_physical_smoke_readiness(
    paths: PhysicalSmokePaths,
    area_count: int,
    scenario_count_expected: int | None = None,
    run_real_pf: bool = False,
    qa_root_name_filter: str | None = None,
) -> dict[str, Path]:
    paths.report_root.mkdir(parents=True, exist_ok=True)
    scenario_manifest = _safe_read_parquet(paths.scenario_root / "scenario_manifest.parquet")
    labels = _safe_read_parquet(paths.solver_root / "labels.parquet")
    nodes = _safe_read_parquet(paths.solver_root / "pf_node_labels.parquet")
    edges = _safe_read_parquet(paths.solver_root / "pf_edge_labels.parquet")
    qa_rows = build_qa_gate_rows(
        solver_root=paths.solver_root.parent,
        root_name_filter=qa_root_name_filter or paths.solver_root.name,
    )
    readiness = build_physical_smoke_readiness(
        paths=paths,
        area_count=area_count,
        scenario_manifest=scenario_manifest,
        labels=labels,
        node_labels=nodes,
        edge_labels=edges,
        qa_rows=qa_rows,
        scenario_count_expected=scenario_count_expected,
        run_real_pf=run_real_pf,
    )
    outputs = {
        "physical_smoke_readiness": paths.report_root / "physical_smoke_readiness.md",
        "physical_smoke_readiness_json": paths.report_root / "physical_smoke_readiness.json",
        "physical_smoke_qa_rows": paths.report_root / "physical_smoke_qa_rows.parquet",
    }
    write_report(outputs["physical_smoke_readiness"], render_physical_smoke_readiness(readiness))
    outputs["physical_smoke_readiness_json"].write_text(json.dumps(readiness, indent=2, default=str), encoding="utf-8")
    qa_rows.to_parquet(outputs["physical_smoke_qa_rows"], index=False)
    return outputs


def build_physical_smoke_readiness(
    paths: PhysicalSmokePaths,
    area_count: int,
    scenario_manifest: pd.DataFrame,
    labels: pd.DataFrame,
    node_labels: pd.DataFrame,
    edge_labels: pd.DataFrame,
    qa_rows: pd.DataFrame,
    scenario_count_expected: int | None = None,
    run_real_pf: bool = False,
) -> dict[str, Any]:
    scenario_count_expected = scenario_count_expected or area_count * len(CANARY_FAMILY_SPECS)
    required_files = {
        name: (paths.solver_root / name).exists() and (paths.solver_root / name).stat().st_size > 0
        for name in REQUIRED_PHYSICAL_SOLVER_FILES
    }
    scenario_rows = int(len(scenario_manifest))
    label_rows = int(len(labels))
    pf_converged_rate = _rate(labels.get("pf_converged")) if not labels.empty else 0.0
    valid_rate = _rate(labels.get("label_valid_for_gnn")) if not labels.empty else 0.0
    qa_counts = qa_rows.get("qa_action", pd.Series(dtype=str)).astype(str).value_counts().to_dict() if not qa_rows.empty else {}
    hard_quarantine_rate = float(qa_counts.get("quarantine", 0) / max(len(qa_rows), 1)) if len(qa_rows) else 1.0
    if not qa_rows.empty and "scenario_family" in qa_rows.columns:
        production_mask = qa_rows["scenario_family"].astype(str).str.contains("production", case=False, na=False)
        production_like = qa_rows[production_mask]
    else:
        production_like = pd.DataFrame()
    production_quarantine_rate = (
        float((production_like.get("qa_action", pd.Series(dtype=str)).astype(str) == "quarantine").sum() / max(len(production_like), 1))
        if len(production_like)
        else 0.0
    )
    severity_ok = True
    if not qa_rows.empty and "operator_severity_0_100" in qa_rows.columns:
        severity_ok = bool(pd.to_numeric(qa_rows["operator_severity_0_100"], errors="coerce").between(0, 100).all())
    run_manifest = _safe_read_json(paths.solver_root / "run_manifest.json")
    pf_mode = str(run_manifest.get("pf_mode") or "")
    pf_detail_mode = str(run_manifest.get("pf_detail_mode") or "")
    can_claim_sampled_time_slice = pf_detail_mode == "sampled" and is_sampled_pf_mode(pf_mode)
    can_claim_full_time_slice = pf_detail_mode == "all" and pf_mode in {"full48", "full96"}
    blockers: list[str] = []
    if scenario_rows != scenario_count_expected:
        blockers.append("scenario_count_mismatch")
    if run_real_pf and label_rows != scenario_count_expected:
        blockers.append("label_count_mismatch")
    if run_real_pf and not all(required_files.values()):
        blockers.append("missing_required_pf_files")
    if run_real_pf and len(node_labels) <= 0:
        blockers.append("missing_node_labels")
    if run_real_pf and len(edge_labels) <= 0:
        blockers.append("missing_edge_labels")
    if run_real_pf and pf_converged_rate < 0.95:
        blockers.append("pf_convergence_rate_below_95pct")
    if run_real_pf and valid_rate < 0.90:
        blockers.append("gnn_valid_rate_below_90pct")
    if run_real_pf and production_quarantine_rate > 0.05:
        blockers.append("production_quarantine_rate_above_5pct")
    if run_real_pf and hard_quarantine_rate > 0.15:
        blockers.append("overall_quarantine_rate_above_15pct")
    if not run_real_pf:
        blockers.append("real_pandapower_pf_not_run")
    if not severity_ok:
        blockers.append("operator_severity_out_of_bounds")
    decision = _readiness_decision(blockers, run_real_pf)
    return {
        "created_at_utc": _now_utc(),
        "decision": decision,
        "blockers": blockers,
        "area_count_requested": int(area_count),
        "expected_scenario_count": int(scenario_count_expected),
        "scenario_count": scenario_rows,
        "label_count": label_rows,
        "pf_node_label_rows": int(len(node_labels)),
        "pf_edge_label_rows": int(len(edge_labels)),
        "pf_converged_rate": pf_converged_rate,
        "gnn_valid_rate": valid_rate,
        "qa_action_counts": {str(k): int(v) for k, v in qa_counts.items()},
        "overall_quarantine_rate": hard_quarantine_rate,
        "production_quarantine_rate": production_quarantine_rate,
        "required_file_status": required_files,
        "run_real_pf": bool(run_real_pf),
        "runtime_estimates": _runtime_estimates_from_manifest(paths.solver_root / "run_manifest.json"),
        "pf_mode": pf_mode,
        "pf_detail_mode": pf_detail_mode,
        "can_claim_sampled_time_slice_pf": bool(can_claim_sampled_time_slice),
        "can_claim_full_time_slice_pf": bool(can_claim_full_time_slice),
        "can_claim_full_ac_opf": False,
        "can_claim_full_connected_upstream_grid": False,
        "paths": paths.to_record(),
        "caveat": "Physical smoke is secondary-area LV PF only; overhead data is route evidence, not hidden underground LV truth.",
    }


def build_integration_gap_report(
    selected: pd.DataFrame,
    rejected: pd.DataFrame,
    report_root: Path,
) -> dict[str, Any]:
    source_manifest = _safe_read_json(report_root / "source_dataset_manifest.json")
    return {
        "created_at_utc": _now_utc(),
        "source_count": int(source_manifest.get("source_count", 0)),
        "missing_required_source_count": int(source_manifest.get("missing_required_count", 0)),
        "selected_area_count": int(len(selected)),
        "rejected_area_count": int(len(rejected)),
        "selected_constraint_counts": _counts(selected, "constraint_status"),
        "rejection_reason_counts": _exploded_counts(rejected, "rejection_reasons"),
        "selected_topology_roots": _counts(selected, "topology_root_name"),
        "primary_bridge_evidence_counts": _counts(selected, "primary_bridge_evidence_level"),
        "full_connected_upstream_grid_claim_allowed": False,
        "caveat": "Selected areas are smoke-safe for secondary-area LV PF; primary bridge remains a separate evidence layer.",
    }


def render_integration_gap_report(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Scenario Factory V3 Physical Smoke Integration Gap Report",
            "",
            f"- Created UTC: `{report['created_at_utc']}`",
            f"- Source count: `{report['source_count']}`",
            f"- Missing required sources: `{report['missing_required_source_count']}`",
            f"- Selected smoke areas: `{report['selected_area_count']}`",
            f"- Rejected / not selected areas: `{report['rejected_area_count']}`",
            f"- Full connected upstream grid claim allowed: `{report['full_connected_upstream_grid_claim_allowed']}`",
            "",
            "Do not claim hidden UKPN LV cable truth.",
            "",
            "## Selected Constraint Counts",
            "",
            markdown_table(_dict_counts_frame(report["selected_constraint_counts"], "constraint_status")),
            "",
            "## Rejection Reason Counts",
            "",
            markdown_table(_dict_counts_frame(report["rejection_reason_counts"], "reason"), max_rows=30),
            "",
            "## Selected Topology Roots",
            "",
            markdown_table(_dict_counts_frame(report["selected_topology_roots"], "topology_root_name"), max_rows=30),
            "",
            "## Primary Bridge Evidence Counts",
            "",
            markdown_table(_dict_counts_frame(report["primary_bridge_evidence_counts"], "primary_bridge_evidence_level")),
            "",
            "## Engineering Meaning",
            "",
            "- This selection is designed for a 100-area physical secondary-area LV smoke test.",
            "- Areas without assigned PCCs, transformer ratings, valid topology, or secondary transformer headroom are rejected.",
            "- Primary/grid roll-up remains blocked until a direct or explicitly proxied bridge is implemented.",
        ]
    )


def render_physical_smoke_readiness(readiness: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Scenario Factory V3 Physical Smoke Readiness",
            "",
            f"- Created UTC: `{readiness['created_at_utc']}`",
            f"- Decision: `{readiness['decision']}`",
            f"- Blockers: `{readiness['blockers']}`",
            f"- Expected scenarios: `{readiness['expected_scenario_count']}`",
            f"- Scenario rows: `{readiness['scenario_count']}`",
            f"- Label rows: `{readiness['label_count']}`",
            f"- Node label rows: `{readiness['pf_node_label_rows']}`",
            f"- Edge label rows: `{readiness['pf_edge_label_rows']}`",
            f"- PF convergence rate: `{readiness['pf_converged_rate']:.3f}`",
            f"- GNN valid rate: `{readiness['gnn_valid_rate']:.3f}`",
            f"- Overall quarantine rate: `{readiness['overall_quarantine_rate']:.3f}`",
            f"- Production quarantine rate: `{readiness['production_quarantine_rate']:.3f}`",
            f"- PF mode: `{readiness.get('pf_mode', '')}`",
            f"- PF detail mode: `{readiness.get('pf_detail_mode', '')}`",
            f"- Sampled time-slice PF claim allowed: `{readiness.get('can_claim_sampled_time_slice_pf')}`",
            f"- Full time-slice PF claim allowed: `{readiness['can_claim_full_time_slice_pf']}`",
            f"- Full AC OPF claim allowed: `{readiness['can_claim_full_ac_opf']}`",
            f"- Full connected upstream grid claim allowed: `{readiness['can_claim_full_connected_upstream_grid']}`",
            "",
            "Do not claim hidden UKPN LV cable truth.",
            "",
            "## Runtime Estimates",
            "",
            markdown_table(_runtime_estimate_frame(readiness.get("runtime_estimates", {}))),
            "",
            "## Required File Status",
            "",
            markdown_table(_dict_counts_frame(readiness["required_file_status"], "file", value_name="exists")),
            "",
            "## QA Action Counts",
            "",
            markdown_table(_dict_counts_frame(readiness["qa_action_counts"], "qa_action")),
        ]
    )


def _build_pf_worker_manifest(scenarios: pd.DataFrame, timesteps: int) -> pd.DataFrame:
    frame = scenarios.copy()
    frame["base_multiplier"] = 1.0
    frame["ev_multiplier"] = 1.0
    frame["production_proxy"] = frame["scenario_group"].astype(str).eq("production")
    frame["stress_training"] = ~frame["production_proxy"]
    frame["synthetic_stress"] = frame["scenario_group"].astype(str).isin(["boundary", "diagnostic"])
    frame["synthetic_ev_session"] = True
    frame["scenario_category"] = frame["scenario_group"]
    frame["profile_source"] = "v3_empirical_session_replay_plus_calibrated_base_shape"
    frame["base_profile_source"] = "ukpn_base_load_calibration_v3_smoke_shape"
    frame["ev_profile_source"] = "acn_dundee_optimise_prime_session_replay"
    frame["timesteps"] = int(timesteps)
    frame["critical_time_index"] = frame["scenario_family"].map(_default_critical_step)
    frame["admd_mode"] = "v3_calibrated_base_load"
    frame["admd_kw_per_customer"] = 0.0
    frame["sensitivity_only"] = False
    frame["scenario_generation_suite"] = "pf_surrogate_v3"
    frame["boundary_target"] = frame["scenario_group"].astype(str).isin(["boundary", "diagnostic"])
    frame["target_overall_tier"] = frame["target_tier"]
    frame["target_subtier"] = frame["target_tier"]
    frame["stress_ladder_step"] = frame["boundary_selected_count"].fillna(0).astype(int)
    frame["scenario_seed"] = frame["random_seed"].fillna(0).astype(int)
    frame["synthetic_terminal_fraction"] = 0.0
    frame["max_synthetic_terminals"] = 0
    frame["synthetic_kw_per_terminal"] = 0.0
    frame["synthetic_ev_selection_policy"] = "v3_pcc_session_replay"
    frame["ev_profile_variant"] = frame["scenario_family"]
    frame["stop_if_overall_tier_at_least"] = ""
    frame["class_policy_target_version"] = frame.get("class_policy_target_version", "class_policy_v1_2026_05_28")
    frame["class_target_tier"] = frame.get("class_target_tier", frame["target_tier"])
    frame["class_target_subtier"] = frame.get("class_target_subtier", "")
    frame["scenario_generation_role"] = frame.get("scenario_generation_role", frame["scenario_category"])
    frame["season_profile"] = frame.get("season_profile", "annual_mean")
    frame["evening_peak_overlap"] = frame.get("evening_peak_overlap", "none")
    frame["unbalance_proxy"] = frame.get("unbalance_proxy", False)
    frame["weak_feeder_targeted"] = frame.get("weak_feeder_targeted", False)
    frame["eligible_for_gnn"] = frame.get("eligible_for_gnn", True)
    frame["eligible_for_opf_proxy"] = frame.get("eligible_for_opf_proxy", False)
    frame["eligible_for_dashboard"] = frame.get("eligible_for_dashboard", True)
    frame["diagnostic_only_reason"] = frame.get("diagnostic_only_reason", "")
    frame["do_not_use_for_regression_training"] = frame.get("do_not_use_for_regression_training", False)
    frame["force_classification_infeasible"] = frame.get("force_classification_infeasible", False)
    columns = [
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "base_multiplier",
        "ev_multiplier",
        "production_proxy",
        "stress_training",
        "synthetic_stress",
        "synthetic_ev_session",
        "scenario_category",
        "profile_source",
        "base_profile_source",
        "ev_profile_source",
        "timesteps",
        "critical_time_index",
        "admd_mode",
        "admd_kw_per_customer",
        "sensitivity_only",
        "scenario_generation_suite",
        "boundary_target",
        "target_overall_tier",
        "target_subtier",
        "stress_ladder_step",
        "scenario_seed",
        "synthetic_terminal_fraction",
        "max_synthetic_terminals",
        "synthetic_kw_per_terminal",
        "synthetic_ev_selection_policy",
        "ev_profile_variant",
        "stop_if_overall_tier_at_least",
        "class_policy_target_version",
        "class_target_tier",
        "class_target_subtier",
        "scenario_generation_role",
        "season_profile",
        "evening_peak_overlap",
        "unbalance_proxy",
        "weak_feeder_targeted",
        "eligible_for_gnn",
        "eligible_for_opf_proxy",
        "eligible_for_dashboard",
        "diagnostic_only_reason",
        "do_not_use_for_regression_training",
        "force_classification_infeasible",
    ]
    return frame[columns].reset_index(drop=True)


def _build_injection_timeseries(
    scenarios: pd.DataFrame,
    topology_nodes: pd.DataFrame,
    base_loads: pd.DataFrame,
    pcc_assignments: pd.DataFrame,
    ev_sessions: pd.DataFrame | None,
    timesteps: int,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
    output_path: Path | str | None = None,
    chunk_size: int = 10_000,
) -> pd.DataFrame:
    base_by_area = base_loads.set_index("secondary_area_id").to_dict("index")
    pcc_by_area = {
        str(area): group[group["status"].astype(str).str.lower().eq("assigned")].copy()
        for area, group in pcc_assignments.groupby("secondary_area_id", sort=False)
    }
    ev_session_lookup = _ev_session_lookup(ev_sessions)
    nodes_by_area = {str(area): group.copy() for area, group in topology_nodes.groupby("secondary_area_id", sort=False)}
    output_path = Path(output_path) if output_path is not None else None
    if output_path is not None and output_path.exists():
        output_path.unlink()
    rows: list[dict[str, Any]] = []
    row_count = 0
    parquet_writer = None

    def flush_rows() -> None:
        nonlocal rows, row_count, parquet_writer
        if not rows:
            return
        frame = pd.DataFrame.from_records(rows, columns=INJECTION_TIMESERIES_COLUMNS)
        if output_path is None:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(frame, preserve_index=False)
        if parquet_writer is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            parquet_writer = pq.ParquetWriter(output_path, table.schema)
        parquet_writer.write_table(table)
        row_count += int(len(frame))
        rows = []
        del frame
        del table
        import gc

        gc.collect()
    start = time.perf_counter()
    total = int(len(scenarios))
    _progress_log(f"building physical injection timeseries; scenarios={total}, timesteps={timesteps}")
    for scenario_index, (_, scenario) in enumerate(scenarios.iterrows(), start=1):
        area_id = str(scenario["secondary_area_id"])
        area_nodes = nodes_by_area.get(area_id, pd.DataFrame())
        if area_nodes.empty:
            _maybe_log_progress("injection export", start, scenario_index, total, progress_interval)
            continue
        base_nodes = _base_distribution_nodes(area_nodes)
        base_peak = _safe_float(base_by_area.get(area_id, {}).get("base_peak_kw"), _safe_float(scenario.get("base_peak_kw"), 0.0))
        base_profile = _base_profile(timesteps)
        ev_profile, ev_profile_source, ev_source_mix, ev_power_factor = _scenario_ev_replay_profile(
            scenario,
            ev_session_lookup,
            timesteps,
        )
        pcc_nodes = _scenario_pcc_nodes(scenario, pcc_by_area.get(area_id, pd.DataFrame()))
        scenario_cap_multiplier = max(_safe_float(scenario.get("pcc_cap_multiplier"), 0.95), 0.0)
        ev_peak = min(
            _safe_float(scenario.get("total_ev_peak_kw"), 0.0),
            max(_safe_float(scenario.get("pcc_headroom_kw"), 0.0) * scenario_cap_multiplier, 0.0),
        )
        production_proxy = bool(str(scenario.get("scenario_group")) == "production")
        stress_training = not production_proxy
        synthetic_stress = bool(str(scenario.get("scenario_group")) in {"boundary", "diagnostic"})
        for time_index in range(timesteps):
            base_total = base_peak * float(base_profile[time_index])
            for node_id, share in base_nodes:
                p_kw = base_total * share
                rows.append(
                    _injection_row(
                        scenario,
                        electrical_node_id=node_id,
                        time_index=time_index,
                        injection_type="base_calibrated_load",
                        p_kw=p_kw,
                        q_kvar=_q_from_p(p_kw, 0.97),
                        production_proxy=production_proxy,
                        stress_training=stress_training,
                        synthetic_stress=synthetic_stress,
                        synthetic_ev_session=False,
                        profile_source="ukpn_base_load_calibration_v3_smoke_shape",
                        source_dataset="base_load_calibration",
                    )
                )
                if output_path is not None and len(rows) >= chunk_size:
                    flush_rows()
            ev_total = ev_peak * float(ev_profile[time_index])
            if ev_total <= 0 or not pcc_nodes:
                continue
            for node_id, share in pcc_nodes:
                p_kw = ev_total * share
                rows.append(
                    _injection_row(
                        scenario,
                        electrical_node_id=node_id,
                        time_index=time_index,
                        injection_type="ev_session_replay_load",
                        p_kw=p_kw,
                        q_kvar=_q_from_p(p_kw, ev_power_factor),
                        production_proxy=production_proxy,
                        stress_training=stress_training,
                        synthetic_stress=synthetic_stress,
                        synthetic_ev_session=True,
                        profile_source=ev_profile_source,
                        source_dataset=ev_source_mix,
                        session_ids_json=str(scenario.get("session_ids_json", "[]")),
                        ev_session_source_mix=str(scenario.get("session_source_mix_json", "{}")),
                        ev_session_use_case_mix=str(scenario.get("session_use_case_mix_json", "{}")),
                        ev_charger_current_mix=str(scenario.get("charger_current_mix_json", "{}")),
                        power_factor=ev_power_factor,
                    )
                )
                if output_path is not None and len(rows) >= chunk_size:
                    flush_rows()
        _maybe_log_progress("injection export", start, scenario_index, total, progress_interval)
    if output_path is not None:
        flush_rows()
        if parquet_writer is not None:
            parquet_writer.close()
    _progress_log(
        "physical injection timeseries complete; "
        f"rows={row_count if output_path is not None else len(rows)}, {_eta_text(start, total, total, unit='scenario')}"
    )
    if output_path is not None:
        result = pd.DataFrame(columns=INJECTION_TIMESERIES_COLUMNS)
        result.attrs["row_count"] = row_count
        return result
    return pd.DataFrame.from_records(rows, columns=INJECTION_TIMESERIES_COLUMNS)


def _injection_row(
    scenario: pd.Series,
    electrical_node_id: str,
    time_index: int,
    injection_type: str,
    p_kw: float,
    q_kvar: float,
    production_proxy: bool,
    stress_training: bool,
    synthetic_stress: bool,
    synthetic_ev_session: bool,
    profile_source: str,
    source_dataset: str,
    session_ids_json: str = "",
    ev_session_source_mix: str = "",
    ev_session_use_case_mix: str = "",
    ev_charger_current_mix: str = "",
    power_factor: float | None = None,
) -> dict[str, Any]:
    pf = _safe_float(power_factor, 0.95 if synthetic_ev_session else 0.97)
    return {
        "scenario_id": scenario["scenario_id"],
        "secondary_area_id": scenario["secondary_area_id"],
        "electrical_node_id": electrical_node_id,
        "time_index": int(time_index),
        "injection_type": injection_type,
        "p_kw": float(max(p_kw, 0.0)),
        "q_kvar": float(max(q_kvar, 0.0)),
        "production_proxy": production_proxy,
        "stress_training": stress_training,
        "synthetic_stress": synthetic_stress,
        "synthetic_ev_session": synthetic_ev_session,
        "controllable": bool(synthetic_ev_session or "ev" in str(injection_type).lower()),
        "profile_source": profile_source,
        "base_profile_source": "ukpn_base_load_calibration_v3_smoke_shape",
        "ev_profile_source": profile_source if synthetic_ev_session else "",
        "source_dataset": source_dataset,
        "session_ids_json": session_ids_json,
        "ev_session_source_mix_json": ev_session_source_mix,
        "ev_session_use_case_mix_json": ev_session_use_case_mix,
        "ev_charger_current_mix_json": ev_charger_current_mix,
        "power_factor": float(pf),
    }


def _ev_session_lookup(ev_sessions: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    if ev_sessions is None or ev_sessions.empty or "session_id" not in ev_sessions.columns:
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    for _, row in ev_sessions.drop_duplicates(subset=["session_id"], keep="first").iterrows():
        session_id = str(row.get("session_id", "")).strip()
        if session_id:
            lookup[session_id] = row.to_dict()
    return lookup


def _scenario_ev_replay_profile(
    scenario: pd.Series,
    ev_session_lookup: dict[str, dict[str, Any]],
    timesteps: int,
) -> tuple[np.ndarray, str, str, float]:
    """Build the EV profile from selected empirical sessions.

    The scenario table stores compact `session_ids_json`; Kaggle therefore does
    not need raw ACN/Dundee/Optimise Prime files at worker runtime.  It needs
    only the normalized `ev_session_library.parquet` rows referenced here.
    """

    fallback = _ev_profile(str(scenario["scenario_family"]), timesteps)
    try:
        session_ids = json.loads(str(scenario.get("session_ids_json", "[]")))
    except Exception:
        session_ids = []
    session_ids = [str(value) for value in session_ids if str(value)]
    if not session_ids or not ev_session_lookup:
        return fallback, "v3_family_shape_fallback_no_session_lookup", "missing_session_lookup", 0.95

    step_hours = 24.0 / max(float(timesteps), 1.0)
    curve = np.zeros(timesteps, dtype=float)
    source_counts: dict[str, int] = {}
    pf_weighted_sum = 0.0
    pf_weight = 0.0
    matched_count = 0
    for session_id in session_ids:
        record = ev_session_lookup.get(session_id)
        if not record:
            continue
        arrival = int(_safe_float(record.get("arrival_step"), 0.0)) % max(timesteps, 1)
        duration = max(1, int(_safe_float(record.get("duration_steps"), 1.0)))
        energy_kwh = max(0.0, _safe_float(record.get("energy_kwh"), 0.0))
        peak_kw = max(0.0, _safe_float(record.get("peak_kw"), 0.0))
        rating_kw = max(0.0, _safe_float(record.get("charger_rating_kw"), peak_kw))
        if rating_kw <= 0 and peak_kw <= 0:
            continue
        average_kw = energy_kwh / max(duration * step_hours, 1e-9)
        power_kw = min(value for value in [average_kw, peak_kw or rating_kw, rating_kw or peak_kw] if value > 0)
        if power_kw <= 0:
            continue
        for offset in range(duration):
            curve[(arrival + offset) % timesteps] += power_kw
        source = str(record.get("source_dataset", "unknown_ev_session_source"))
        source_counts[source] = source_counts.get(source, 0) + 1
        pf = min(1.0, max(0.80, _safe_float(record.get("power_factor"), 0.95)))
        pf_weighted_sum += pf * power_kw * duration
        pf_weight += power_kw * duration
        matched_count += 1

    if matched_count <= 0 or float(curve.max()) <= 0.0:
        return fallback, "v3_family_shape_fallback_missing_selected_sessions", "missing_selected_sessions", 0.95

    profile = curve / max(float(curve.max()), 1e-9)
    source_mix = json.dumps(source_counts, sort_keys=True)
    power_factor = pf_weighted_sum / max(pf_weight, 1e-9)
    return profile, "v3_empirical_selected_session_curve_replay", source_mix, float(power_factor)


def _base_distribution_nodes(area_nodes: pd.DataFrame) -> list[tuple[str, float]]:
    frame = area_nodes.copy()
    frame["p_base_kw"] = pd.to_numeric(frame.get("p_base_kw", 0.0), errors="coerce").fillna(0.0)
    load_nodes = frame[frame["p_base_kw"] > 0].copy()
    if load_nodes.empty:
        role = frame.get("bus_role", pd.Series("", index=frame.index)).astype(str)
        load_nodes = frame[role.str.contains("load|service", case=False, na=False)].copy()
    if load_nodes.empty:
        load_nodes = frame[~frame.get("node_type", pd.Series("", index=frame.index)).astype(str).str.contains("transformer", case=False, na=False)].head(1).copy()
    if load_nodes.empty:
        return []
    weights = pd.to_numeric(load_nodes.get("p_base_kw", 1.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    if float(weights.sum()) <= 0:
        weights = pd.Series(1.0, index=load_nodes.index)
    weights = weights / float(weights.sum())
    return [(str(row["electrical_node_id"]), float(weights.loc[idx])) for idx, row in load_nodes.iterrows()]


def _scenario_pcc_nodes(scenario: pd.Series, area_pcc: pd.DataFrame) -> list[tuple[str, float]]:
    try:
        raw_nodes = json.loads(str(scenario.get("active_pcc_node_ids_json", "[]")))
    except Exception:
        raw_nodes = []
    nodes = [str(value) for value in raw_nodes if str(value)]
    if not nodes and not area_pcc.empty:
        nodes = [str(value) for value in area_pcc["pcc_node_id"].dropna().head(3).tolist()]
    nodes = sorted(set(nodes))
    if not nodes:
        return []
    share = 1.0 / len(nodes)
    return [(node, share) for node in nodes]


def _load_smoke_topology_nodes(selected_areas: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for topology_root, group in selected_areas.groupby("topology_root", dropna=True):
        areas = set(group["secondary_area_id"].astype(str))
        nodes = pd.read_parquet(Path(str(topology_root)) / "electrical_nodes.parquet")
        frames.append(nodes[nodes["secondary_area_id"].astype(str).isin(areas)].copy())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _base_profile(timesteps: int) -> np.ndarray:
    x = np.arange(timesteps, dtype=float)
    morning = np.exp(-0.5 * ((x - 16.0) / 5.5) ** 2)
    evening = np.exp(-0.5 * ((x - 36.0) / 6.0) ** 2)
    profile = 0.35 + 0.20 * morning + 0.65 * evening
    return profile / max(float(profile.max()), 1e-9)


def _ev_profile(family: str, timesteps: int) -> np.ndarray:
    family_lower = family.lower()
    x = np.arange(timesteps, dtype=float)
    if "overnight" in family_lower:
        profile = np.exp(-0.5 * ((x - 4.0) / 5.0) ** 2) + 0.7 * np.exp(-0.5 * ((x - 44.0) / 5.0) ** 2)
    elif "daytime" in family_lower or "destination" in family_lower:
        profile = np.exp(-0.5 * ((x - 25.0) / 6.0) ** 2)
    elif "fleet" in family_lower or "depot" in family_lower:
        profile = np.exp(-0.5 * ((x - 10.0) / 4.5) ** 2) + 0.8 * np.exp(-0.5 * ((x - 38.0) / 4.5) ** 2)
    else:
        profile = np.exp(-0.5 * ((x - 36.0) / 5.0) ** 2)
    profile = np.maximum(profile, 0.0)
    return profile / max(float(profile.max()), 1e-9)


def _default_critical_step(family: str) -> int:
    family_lower = str(family).lower()
    if "overnight" in family_lower:
        return 4
    if "daytime" in family_lower or "destination" in family_lower:
        return 25
    if "fleet" in family_lower or "depot" in family_lower:
        return 38
    return 36


def _is_smoke_eligible(row: pd.Series) -> bool:
    return not _smoke_rejection_reasons(row)


def _smoke_rejection_reasons(row: pd.Series) -> str:
    reasons = []
    if not str(row.get("secondary_area_id", "")).strip():
        reasons.append("missing_secondary_area_id")
    if _safe_float(row.get("base_peak_kw")) <= 0:
        reasons.append("missing_base_load")
    if _safe_float(row.get("transformer_kva")) <= 0:
        reasons.append("missing_transformer_rating")
    if str(row.get("constraint_status", "")) != "secondary_constraint_available":
        reasons.append(f"constraint_{row.get('constraint_status', 'missing')}")
    if _safe_int(row.get("assigned_pcc_count")) <= 0:
        reasons.append("no_assigned_pcc")
    if not str(row.get("topology_root", "")).strip() or str(row.get("topology_root", "nan")) == "nan":
        reasons.append("missing_topology_root")
    for flag in ("visual_hard", "density_hard", "topology_hard", "production_base_invalid"):
        if _safe_bool(row.get(flag)):
            reasons.append(flag)
    return ";".join(reasons)


def _q_from_p(p_kw: float, power_factor: float) -> float:
    pf = min(max(float(power_factor), 0.1), 1.0)
    return abs(float(p_kw)) * math.tan(math.acos(pf))


def _readiness_decision(blockers: list[str], run_real_pf: bool) -> str:
    if not run_real_pf:
        return "PAUSE_FIX_PANDAPOWER_BUILD"
    if not blockers:
        return "READY_FOR_500_AREA_V3_SMOKE"
    if any("scenario" in blocker for blocker in blockers):
        return "PAUSE_FIX_SCENARIO_EXPORT"
    if any("missing_required_pf_files" in blocker or "label" in blocker for blocker in blockers):
        return "PAUSE_FIX_PANDAPOWER_BUILD"
    if any("quarantine" in blocker or "severity" in blocker for blocker in blockers):
        return "PAUSE_FIX_LABEL_QA"
    return "PAUSE_FIX_PCC_OR_BASE_LOAD"


def _safe_read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _update_json(path: Path, updates: dict[str, Any]) -> None:
    payload = _safe_read_json(path)
    payload.update(updates)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _sum_numeric(values: pd.Series) -> float:
    return float(pd.to_numeric(values, errors="coerce").fillna(0.0).sum())


def _max_numeric(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return float(numeric.max()) if len(numeric) else 0.0


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_bool(value: object) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _rate(series: pd.Series | None) -> float:
    if series is None or len(series) == 0:
        return 0.0
    return float(series.fillna(False).astype(bool).sum() / len(series))


def _counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame.columns:
        return {}
    return {str(k): int(v) for k, v in frame[column].astype(str).value_counts(dropna=False).to_dict().items()}


def _exploded_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    if frame.empty or column not in frame.columns:
        return counts
    for value in frame[column].dropna().astype(str):
        for part in value.split(";"):
            reason = part.strip()
            if not reason:
                continue
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _dict_counts_frame(counts: dict[str, Any], key_name: str, value_name: str = "count") -> pd.DataFrame:
    return pd.DataFrame([{key_name: key, value_name: value} for key, value in counts.items()])


def _runtime_estimate_frame(estimates: dict[str, Any]) -> pd.DataFrame:
    if not estimates:
        return pd.DataFrame([{"metric": "runtime_estimate_status", "value": "unavailable_until_real_pf_run"}])
    return pd.DataFrame(
        [
            {"metric": str(key), "value": value}
            for key, value in estimates.items()
        ]
    )


def _physical_solver_outputs(solver_root: Path) -> dict[str, Path]:
    return {key: solver_root / filename for key, filename in PHYSICAL_SOLVER_OUTPUTS.items()}


def _core_solver_outputs_exist(outputs: dict[str, Path]) -> bool:
    core_keys = ["labels", "pf_node_labels", "pf_edge_labels", "per_step_summary", "timeseries_margins"]
    return all(outputs[key].exists() and outputs[key].stat().st_size > 0 for key in core_keys)


def _load_existing_pf_results(outputs: dict[str, Path]) -> dict[str, pd.DataFrame]:
    return {
        "labels": _safe_read_parquet(outputs["labels"]),
        "pf_node_labels": _safe_read_parquet(outputs["pf_node_labels"]),
        "pf_edge_labels": _safe_read_parquet(outputs["pf_edge_labels"]),
        "per_step_summary": _safe_read_parquet(outputs["per_step_summary"]),
        "timeseries_margins": _safe_read_parquet(outputs["timeseries_margins"]),
        "boundary_ladder_summary": _safe_read_parquet(outputs["boundary_ladder_summary"]),
    }


def _finalize_physical_pf_smoke_outputs(
    outputs: dict[str, Path],
    results: dict[str, pd.DataFrame],
    topology_root: Path,
    scenario_root: Path,
    solver_root: Path,
    pf_mode: str,
    pf_detail_mode: str,
    expected_scenarios: int,
    expected_pf_runs: int,
    runtime_seconds: float,
    avg_seconds_per_scenario: float,
    avg_seconds_per_pf_run: float,
) -> dict[str, Path]:
    if not outputs["boundary_ladder_summary"].exists():
        pd.DataFrame(columns=["scenario_id", "secondary_area_id", "scenario_family"]).to_parquet(
            outputs["boundary_ladder_summary"],
            index=False,
        )
    labels = results.get("labels", pd.DataFrame())
    node_labels = results.get("pf_node_labels", pd.DataFrame())
    edge_labels = results.get("pf_edge_labels", pd.DataFrame())
    can_claim_full_time_slice = pf_detail_mode == "all" and pf_mode in {"full48", "full96"}
    can_claim_sampled_time_slice = pf_detail_mode == "sampled" and is_sampled_pf_mode(pf_mode)
    manifest = {
        "snapshot": solver_root.name.removeprefix("snapshot="),
        "status": "complete",
        "created_at_utc": _now_utc(),
        "scenario_suite": "pf_surrogate_v3",
        "pf_detail_mode": pf_detail_mode,
        "pf_mode": pf_mode,
        "topology_root": str(topology_root),
        "scenario_root": str(scenario_root),
        "solver_root": str(solver_root),
        "label_count": int(len(labels)),
        "pf_node_label_rows": int(len(node_labels)),
        "pf_edge_label_rows": int(len(edge_labels)),
        "pf_converged_count": int(labels["pf_converged"].sum()) if len(labels) and "pf_converged" in labels else 0,
        "gnn_valid_label_count": int(labels["label_valid_for_gnn"].sum()) if len(labels) and "label_valid_for_gnn" in labels else 0,
        "runtime_seconds": float(runtime_seconds),
        "expected_scenario_count": int(expected_scenarios),
        "expected_pf_run_count": int(expected_pf_runs),
        "avg_seconds_per_scenario": float(avg_seconds_per_scenario),
        "avg_seconds_per_pf_run": float(avg_seconds_per_pf_run),
        "estimated_500_area_runtime_seconds": float(_scaled_runtime_seconds(avg_seconds_per_scenario, 500)),
        "estimated_6700_area_runtime_seconds": float(_scaled_runtime_seconds(avg_seconds_per_scenario, 6700)),
        "critical_pf_not_full_timeslice": not can_claim_full_time_slice,
        "can_claim_sampled_time_slice_pf": bool(can_claim_sampled_time_slice),
        "can_claim_full_time_slice_pf": bool(can_claim_full_time_slice),
        "opf_proxy_is_not_full_ac_opf": True,
        "full_connected_upstream_grid_claim_allowed": False,
        "caveat": "Physical secondary-area LV PF worker output; primary bridge unmapped, not hidden UKPN LV cable truth.",
    }
    outputs["run_manifest"].write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return outputs


def _progress_log(message: str) -> None:
    try:
        print(f"[v3_physical_pf][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)
    except OSError:
        pass


def _maybe_log_progress(
    label: str,
    start: float,
    completed: int,
    total: int,
    progress_interval: int,
) -> None:
    interval = max(int(progress_interval or DEFAULT_PROGRESS_INTERVAL), 1)
    if completed == total or completed == 1 or completed % interval == 0:
        _progress_log(f"{label} {completed}/{total}; {_eta_text(start, completed, total, unit='scenario')}")


def _eta_text(start: float, completed: int, total: int, unit: str = "item") -> str:
    if completed <= 0 or total <= 0:
        return "elapsed 0s, avg n/a, eta unknown"
    elapsed = time.perf_counter() - start
    average = elapsed / completed
    remaining = average * max(total - completed, 0)
    return f"elapsed {_format_duration(elapsed)}, avg {_format_duration(average)}/{unit}, eta {_format_duration(remaining)}"


def _format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 1:
        return f"{seconds:.2f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minute = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minute:02d}m {sec:02d}s"
    if minute:
        return f"{minute}m {sec:02d}s"
    return f"{sec}s"


def _expected_pf_run_count(scenario_manifest: pd.DataFrame, pf_mode: str = "peak") -> int:
    if scenario_manifest.empty:
        return 0
    normalized = str(pf_mode).lower()
    if normalized in {"peak", "critical", "auto"}:
        return int(len(scenario_manifest))
    if is_sampled_pf_mode(normalized):
        return int(len(scenario_manifest) * sampled_pf_step_count(normalized))
    if "timesteps" in scenario_manifest.columns:
        return int(pd.to_numeric(scenario_manifest["timesteps"], errors="coerce").fillna(0).sum())
    return int(len(scenario_manifest))


def _scaled_runtime_seconds(avg_seconds_per_scenario: float, area_count: int) -> float:
    return float(max(avg_seconds_per_scenario, 0.0) * area_count * len(CANARY_FAMILY_SPECS))


def _runtime_estimates_from_manifest(path: Path) -> dict[str, Any]:
    manifest = _safe_read_json(path)
    keys = [
        "runtime_seconds",
        "avg_seconds_per_scenario",
        "avg_seconds_per_pf_run",
        "estimated_500_area_runtime_seconds",
        "estimated_6700_area_runtime_seconds",
    ]
    estimates = {key: manifest.get(key) for key in keys if key in manifest}
    if "estimated_500_area_runtime_seconds" in estimates:
        estimates["estimated_500_area_runtime"] = _format_duration(float(estimates["estimated_500_area_runtime_seconds"]))
    if "estimated_6700_area_runtime_seconds" in estimates:
        estimates["estimated_6700_area_runtime"] = _format_duration(float(estimates["estimated_6700_area_runtime_seconds"]))
    return estimates


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
