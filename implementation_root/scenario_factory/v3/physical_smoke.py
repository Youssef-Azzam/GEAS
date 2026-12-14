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
