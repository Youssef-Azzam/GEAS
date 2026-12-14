from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import DEFAULT_PROJECT_ROOT
from .reports import markdown_table, write_report


@dataclass(frozen=True)
class PCCCandidate:
    node_id: str
    connection_role: str
    max_connection_kw: float
    path_thermal_headroom_kw: float
    voltage_headroom_pu: float
    distance_m: float = 0.0
    is_service_lateral: bool = False
    evidence_quality: str = "synthetic"
    secondary_area_id: str = ""
    transformer_kva: float | None = None

    def to_record(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EVConnectionRequest:
    asset_id: str
    station_type: str
    requested_peak_kw: float
    requested_energy_kwh: float = 0.0
    allow_depot_connection: bool = False
    secondary_area_id: str = ""
    source_node_id: str = ""
    source_dataset: str = "ukpn_public_ev_station_inventory"
    synthetic_candidate: bool = False
    site_use_case: str = "public_charging"
    charger_current_type: str = "unknown"
    candidate_station_status: str = "observed_existing_station"
    placement_policy: str = "observed_station_to_plausible_pcc"


@dataclass(frozen=True)
class PCCAssignment:
    request: EVConnectionRequest
    candidate: PCCCandidate | None
    status: str
    reasons: tuple[str, ...]
    utilisation_percent: float | None

    def to_record(self) -> dict[str, object]:
        return {
            "asset_id": self.request.asset_id,
            "station_type": self.request.station_type,
            "requested_peak_kw": self.request.requested_peak_kw,
            "requested_energy_kwh": self.request.requested_energy_kwh,
            "secondary_area_id": self.request.secondary_area_id,
            "source_node_id": self.request.source_node_id,
            "source_dataset": self.request.source_dataset,
            "synthetic_candidate": self.request.synthetic_candidate,
            "site_use_case": self.request.site_use_case,
            "charger_current_type": self.request.charger_current_type,
            "candidate_station_status": self.request.candidate_station_status,
            "placement_policy": self.request.placement_policy,
            "pcc_node_id": None if self.candidate is None else self.candidate.node_id,
            "connection_role": None if self.candidate is None else self.candidate.connection_role,
            "pcc_max_connection_kw": None if self.candidate is None else self.candidate.max_connection_kw,
            "pcc_path_thermal_headroom_kw": None if self.candidate is None else self.candidate.path_thermal_headroom_kw,
            "pcc_voltage_headroom_pu": None if self.candidate is None else self.candidate.voltage_headroom_pu,
            "pcc_evidence_quality": None if self.candidate is None else self.candidate.evidence_quality,
            "status": self.status,
            "reasons": ";".join(self.reasons),
            "utilisation_percent": self.utilisation_percent,
        }


def _candidate_score(candidate: PCCCandidate, request: EVConnectionRequest) -> float:
    capacity_margin = candidate.max_connection_kw - request.requested_peak_kw
    path_margin = candidate.path_thermal_headroom_kw - request.requested_peak_kw
    voltage = candidate.voltage_headroom_pu * 1000.0
    distance_penalty = candidate.distance_m / 1000.0
    service_penalty = 1000.0 if candidate.is_service_lateral and request.requested_peak_kw > 22.0 else 0.0
    return capacity_margin + 0.5 * path_margin + voltage - distance_penalty - service_penalty


def rank_pcc_candidates(
    request: EVConnectionRequest,
    candidates: list[PCCCandidate],
) -> list[PCCCandidate]:
    return sorted(candidates, key=lambda candidate: _candidate_score(candidate, request), reverse=True)


def assign_station_to_pcc(
    request: EVConnectionRequest,
    candidates: list[PCCCandidate],
    service_lateral_max_kw: float = 22.0,
    production_like_max_single_station_kw: float = 350.0,
    depot_like_max_single_station_kw: float = 3000.0,
) -> PCCAssignment:
    if request.requested_peak_kw <= 0:
        return PCCAssignment(request, None, "rejected", ("requested_peak_kw_non_positive",), None)
    if request.requested_peak_kw > depot_like_max_single_station_kw:
        return PCCAssignment(request, None, "rejected", ("requested_peak_kw_above_depot_cap",), None)
    if request.requested_peak_kw > production_like_max_single_station_kw and not request.allow_depot_connection:
        return PCCAssignment(request, None, "rejected", ("mw_scale_station_requires_depot_or_hub_classification",), None)

    ranked = rank_pcc_candidates(request, candidates)
    rejection_reasons: list[str] = []
    for candidate in ranked:
        if candidate.is_service_lateral and request.requested_peak_kw > service_lateral_max_kw:
            rejection_reasons.append(f"{candidate.node_id}:service_lateral_over_cap")
            continue
        if request.requested_peak_kw > candidate.max_connection_kw:
            rejection_reasons.append(f"{candidate.node_id}:connection_capacity_exceeded")
            continue
        if request.requested_peak_kw > candidate.path_thermal_headroom_kw:
            rejection_reasons.append(f"{candidate.node_id}:path_headroom_exceeded")
            continue
        utilisation = 100.0 * request.requested_peak_kw / max(candidate.max_connection_kw, 1e-9)
        return PCCAssignment(request, candidate, "assigned", tuple(), utilisation)
    return PCCAssignment(request, None, "rejected", tuple(rejection_reasons or ["no_candidate"]), None)


def infer_station_type(
    requested_peak_kw: float,
    raw_station_type: object = None,
) -> str:
    text = "" if raw_station_type is None or pd.isna(raw_station_type) else str(raw_station_type).lower()
    if "depot" in text:
        return "depot"
    if requested_peak_kw >= 1000.0:
        return "rapid_hub"
    if requested_peak_kw > 350.0:
        return "rapid_hub"
    if requested_peak_kw > 50.0:
        return "rapid"
    if requested_peak_kw > 22.0:
        return "fast_public"
    return "public"


def connector_peak_kw(connectors_json: object, fallback_kw: float = 7.4) -> float:
    """Return total station peak kW from connector JSON when available."""

    if connectors_json is None or pd.isna(connectors_json):
        return fallback_kw
    try:
        connectors = json.loads(connectors_json) if isinstance(connectors_json, str) else connectors_json
    except Exception:
        return fallback_kw
    if not isinstance(connectors, list):
        return fallback_kw
    total = 0.0
    for connector in connectors:
        if not isinstance(connector, Mapping):
            continue
        power_kw = _coerce_float(connector.get("power_kw"))
        count = _coerce_float(connector.get("count")) or 1.0
        if power_kw <= 0:
            raw = connector.get("raw")
            if isinstance(raw, Mapping):
                power_kw = _coerce_float(raw.get("max_electric_power")) / 1000.0
        total += max(0.0, power_kw) * max(1.0, count)
    return total if total > 0 else fallback_kw


def build_ev_connection_requests(
    station_inventory: pd.DataFrame | None,
    station_nodes: pd.DataFrame,
) -> list[EVConnectionRequest]:
    """Build EV connection requests from topology station nodes plus optional station metadata."""

    station_lookup = _station_inventory_lookup(station_inventory)
    requests: list[EVConnectionRequest] = []
    if station_nodes.empty:
        return requests
    for idx, row in station_nodes.reset_index(drop=True).iterrows():
        station_id = str(_first_present(row, ["station_id"], f"station_node_{idx}"))
        metadata = station_lookup.get(station_id, {})
        topology_peak = _coerce_float(_first_present(row, ["p_ev_capacity_kw"], 0.0))
        connector_peak = _coerce_float(metadata.get("connector_peak_kw"))
        requested_peak = max(topology_peak, connector_peak, 0.0)
        station_type = infer_station_type(requested_peak, metadata.get("station_type"))
        requests.append(
            EVConnectionRequest(
                asset_id=station_id,
                station_type=station_type,
                requested_peak_kw=requested_peak,
                allow_depot_connection=station_type in {"depot", "rapid_hub"},
                secondary_area_id=str(_first_present(row, ["secondary_area_id"], "")),
                source_node_id=str(_first_present(row, ["electrical_node_id"], "")),
                site_use_case=_site_use_case_for_station_type(station_type),
                charger_current_type=_charger_current_type_for_station_type(station_type),
            )
        )
    return requests


def build_pcc_candidates_for_request(
    request: EVConnectionRequest,
    station_nodes: pd.DataFrame,
    transformer_nodes: pd.DataFrame,
    calibration_lookup: Mapping[str, Mapping[str, object]] | None = None,
) -> list[PCCCandidate]:
    """Return station-terminal and area transformer/secondary PCC candidates."""

    calibration_lookup = calibration_lookup or {}
    candidates: list[PCCCandidate] = []
    station_match = station_nodes[
        (station_nodes["station_id"].astype(str) == str(request.asset_id))
        & (station_nodes["secondary_area_id"].astype(str) == str(request.secondary_area_id))
    ]
    for _, row in station_match.head(2).iterrows():
        peak = _coerce_float(_first_present(row, ["p_ev_capacity_kw"], request.requested_peak_kw))
        is_service_lateral = peak <= 22.0 and request.requested_peak_kw <= 22.0
        role = "service_lateral" if is_service_lateral else "public_ev_terminal"
        max_connection = max(22.0 if is_service_lateral else request.requested_peak_kw, peak, request.requested_peak_kw)
        candidates.append(
            PCCCandidate(
                node_id=str(_first_present(row, ["electrical_node_id"], request.source_node_id)),
                connection_role=role,
                max_connection_kw=max_connection,
                path_thermal_headroom_kw=max_connection,
                voltage_headroom_pu=0.04,
                distance_m=0.0,
                is_service_lateral=is_service_lateral,
                evidence_quality="topology_public_ev_terminal",
                secondary_area_id=request.secondary_area_id,
            )
        )

    area_calibration = calibration_lookup.get(request.secondary_area_id, {})
    transformer_peak = _coerce_float(area_calibration.get("transformer_kva"))
    base_peak = _coerce_float(area_calibration.get("base_peak_kw"))
    transformer_headroom = max(0.0, transformer_peak * 0.90 - base_peak) if transformer_peak > 0 else 0.0
    transformer_match = transformer_nodes[transformer_nodes["secondary_area_id"].astype(str) == str(request.secondary_area_id)]
    for _, row in transformer_match.head(1).iterrows():
        max_connection = transformer_headroom if transformer_headroom > 0 else max(request.requested_peak_kw, 350.0)
        candidates.append(
            PCCCandidate(
                node_id=str(_first_present(row, ["electrical_node_id"], f"{request.secondary_area_id}:secondary_pcc")),
                connection_role="secondary_pcc",
                max_connection_kw=max_connection,
                path_thermal_headroom_kw=max_connection,
                voltage_headroom_pu=0.05,
                distance_m=_distance_between_rows(station_match.iloc[0] if not station_match.empty else row, row),
                is_service_lateral=False,
                evidence_quality=str(area_calibration.get("evidence_quality", "topology_transformer_proxy")),
                secondary_area_id=request.secondary_area_id,
                transformer_kva=transformer_peak if transformer_peak > 0 else None,
            )
        )
    return candidates


def build_pcc_assignments(
    station_inventory: pd.DataFrame | None,
    station_nodes: pd.DataFrame,
    transformer_nodes: pd.DataFrame,
    base_load_calibration: pd.DataFrame | None = None,
) -> pd.DataFrame:
    calibration_lookup = _calibration_lookup(base_load_calibration)
    requests = build_ev_connection_requests(station_inventory, station_nodes)
    assignments: list[PCCAssignment] = []
    for request in requests:
        candidates = build_pcc_candidates_for_request(
            request,
            station_nodes=station_nodes,
            transformer_nodes=transformer_nodes,
            calibration_lookup=calibration_lookup,
        )
        assignments.append(assign_station_to_pcc(request, candidates))
    frame = pd.DataFrame([assignment.to_record() for assignment in assignments])
    if frame.empty:
        return _empty_assignment_frame()
    return _ensure_assignment_contract_columns(frame)


def expand_pcc_assignments_with_synthetic_candidates(
    assignments: pd.DataFrame,
    transformer_nodes: pd.DataFrame,
    base_load_calibration: pd.DataFrame,
    only_areas_without_assigned: bool = True,
    min_transformer_headroom_kw: float = 30.0,
) -> pd.DataFrame:
    """Add clearly flagged synthetic EV candidate PCCs for areas lacking stations.

    These rows are planning candidates, not observed UKPN EV stations. They
    allow the V3 scenario factory to test plausible residential/workplace/public
    charging growth in areas where current station inventory has no asset.
    """

    base = base_load_calibration.copy()
    if base.empty or transformer_nodes.empty:
        return _ensure_assignment_contract_columns(assignments)
    assignments = _ensure_assignment_contract_columns(assignments)
    existing_assigned_areas = set(
        assignments[assignments["status"].astype(str).str.lower().eq("assigned")]["secondary_area_id"].astype(str)
    )
    tx_by_area = {
        str(row["secondary_area_id"]): row
        for _, row in transformer_nodes.drop_duplicates(subset=["secondary_area_id"], keep="first").iterrows()
        if str(row.get("secondary_area_id", "")).strip()
    }
    synthetic_rows: list[dict[str, object]] = []
    for _, base_row in base.iterrows():
        area_id = str(base_row.get("secondary_area_id", "")).strip()
        if not area_id or area_id not in tx_by_area:
            continue
        if only_areas_without_assigned and area_id in existing_assigned_areas:
            continue
        transformer_kva = _coerce_float(base_row.get("transformer_kva"))
        base_peak_kw = _coerce_float(base_row.get("base_peak_kw"))
        headroom_kw = max(0.0, transformer_kva * 0.90 - base_peak_kw) if transformer_kva > 0 else 0.0
        if headroom_kw < min_transformer_headroom_kw:
            continue
        tx_row = tx_by_area[area_id]
        candidate = PCCCandidate(
            node_id=str(_first_present(tx_row, ["electrical_node_id"], f"{area_id}:secondary_pcc")),
            connection_role="secondary_pcc",
            max_connection_kw=headroom_kw,
            path_thermal_headroom_kw=headroom_kw,
            voltage_headroom_pu=0.05,
            distance_m=0.0,
            is_service_lateral=False,
            evidence_quality="synthetic_candidate_secondary_transformer_headroom",
            secondary_area_id=area_id,
            transformer_kva=transformer_kva,
        )
        for mode in _synthetic_candidate_modes(headroom_kw):
            request = EVConnectionRequest(
                asset_id=f"synthetic::{area_id}::{mode['station_type']}",
                station_type=str(mode["station_type"]),
                requested_peak_kw=float(mode["requested_peak_kw"]),
                requested_energy_kwh=float(mode["requested_energy_kwh"]),
                allow_depot_connection=False,
                secondary_area_id=area_id,
                source_node_id=str(candidate.node_id),
                source_dataset="scenario_factory_v3_synthetic_candidate_station",
                synthetic_candidate=True,
                site_use_case=str(mode["site_use_case"]),
                charger_current_type=str(mode["charger_current_type"]),
                candidate_station_status="synthetic_planning_candidate",
                placement_policy="secondary_transformer_headroom_candidate",
            )
            assignment = assign_station_to_pcc(request, [candidate])
            row = assignment.to_record()
            row["synthetic_candidate_headroom_kw"] = headroom_kw
            synthetic_rows.append(row)
    if not synthetic_rows:
        return assignments
    combined = pd.concat([assignments, pd.DataFrame(synthetic_rows)], ignore_index=True)
    return _ensure_assignment_contract_columns(combined)


def write_pcc_assignment_outputs(
    station_root: Path | str | None = None,
    topology_root: Path | str | None = None,
    report_dir: Path | str | None = None,
    base_load_calibration_path: Path | str | None = None,
    include_synthetic_candidates: bool = True,
) -> pd.DataFrame:
    """Build and write V3 PCC assignment artifacts."""

    project_root = DEFAULT_PROJECT_ROOT
    station_root = (
        Path(station_root)
        if station_root is not None
        else project_root
        / "implementation_root"
        / "canonical"
        / "ukpn"
        / "ukpn.network_infrastructure.uk_ev_charging_stations"
        / "snapshot=20260423T082255Z"
    )
    topology_root = (
        Path(topology_root)
        if topology_root is not None
        else project_root / "data" / "digital_twin_outputs" / "v3" / "topology" / "phase3_9"
    )
    report_dir = (
        Path(report_dir)
        if report_dir is not None
        else project_root / "implementation_root" / "reports" / "scenario_factory_v3"
    )
    base_load_calibration_path = (
        Path(base_load_calibration_path)
        if base_load_calibration_path is not None
        else report_dir / "base_load_calibration.parquet"
    )

    station_inventory = _read_parquet_optional(station_root)
    station_nodes, transformer_nodes = load_topology_pcc_frames(topology_root)
    base_load = pd.read_parquet(base_load_calibration_path) if base_load_calibration_path.exists() else pd.DataFrame()
    assignments = build_pcc_assignments(
        station_inventory=station_inventory,
        station_nodes=station_nodes,
        transformer_nodes=transformer_nodes,
        base_load_calibration=base_load,
    )
    if include_synthetic_candidates:
        assignments = expand_pcc_assignments_with_synthetic_candidates(
            assignments,
            transformer_nodes=transformer_nodes,
            base_load_calibration=base_load,
            only_areas_without_assigned=True,
        )
    report_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_parquet(report_dir / "pcc_assignment.parquet", index=False)
    write_report(
        report_dir / "pcc_assignment_report.md",
        render_pcc_assignment_report(assignments, station_nodes, station_root, topology_root),
    )
    return assignments


def load_topology_pcc_frames(topology_root: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    topology_root = Path(topology_root)
    direct_nodes = topology_root / "electrical_nodes.parquet"
    if direct_nodes.exists():
        node_paths = [direct_nodes]
    else:
        node_paths = sorted(topology_root.glob("snapshot=*full6700_b50*/electrical_nodes.parquet"))
    if not node_paths:
        node_paths = sorted(topology_root.glob("snapshot=*/electrical_nodes.parquet"))
    frames: list[pd.DataFrame] = []
    columns = [
        "electrical_node_id",
        "secondary_area_id",
        "bus_role",
        "node_type",
        "station_id",
        "p_ev_capacity_kw",
        "x",
        "y",
        "source_class",
        "truth_status",
    ]
    for path in node_paths:
        try:
            available = _parquet_columns(path)
            selected = [column for column in columns if column in available]
            frame = pd.read_parquet(path, columns=selected)
        except Exception:
            continue
        if frame.empty:
            continue
        frame["source_path"] = str(path)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    nodes = pd.concat(frames, ignore_index=True)
    station_nodes = nodes[nodes.get("station_id").notna()].copy()
    station_nodes = station_nodes.drop_duplicates(subset=["station_id"], keep="first")
    transformer_nodes = nodes[
        nodes.get("bus_role", pd.Series(dtype=object)).astype(str).str.contains("transformer", case=False, na=False)
        | nodes.get("node_type", pd.Series(dtype=object)).astype(str).str.contains("transformer", case=False, na=False)
    ].copy()
    transformer_nodes = transformer_nodes.drop_duplicates(subset=["secondary_area_id"], keep="first")
    return station_nodes.reset_index(drop=True), transformer_nodes.reset_index(drop=True)


def render_pcc_assignment_report(
    assignments: pd.DataFrame,
    station_nodes: pd.DataFrame,
    station_root: Path | str,
    topology_root: Path | str,
) -> str:
    status_counts = (
        assignments["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="assignments")
        if not assignments.empty
        else pd.DataFrame(columns=["status", "assignments"])
    )
    type_counts = (
        assignments["station_type"].value_counts(dropna=False).rename_axis("station_type").reset_index(name="assignments")
        if not assignments.empty
        else pd.DataFrame(columns=["station_type", "assignments"])
    )
    rejection_sample = (
        assignments[assignments["status"] != "assigned"][
            ["asset_id", "station_type", "requested_peak_kw", "secondary_area_id", "reasons"]
        ].head(30)
        if not assignments.empty
        else pd.DataFrame()
    )
    assigned = assignments[assignments["status"] == "assigned"] if not assignments.empty else assignments
    synthetic = (
        assignments[assignments.get("synthetic_candidate", pd.Series(False, index=assignments.index)).astype(bool)]
        if not assignments.empty
        else pd.DataFrame()
    )
    lines = [
        "# Scenario Factory V3 PCC Assignment",
        "",
        "This report assigns public EV station requests to plausible point-of-common-coupling candidates using topology evidence, station capacity, and base-load/transformer headroom where available.",
        "The LV topology remains representative; do not claim hidden UKPN LV cable truth.",
        "",
        "## Summary",
        "",
        f"- Topology station nodes considered: {len(station_nodes)}",
        f"- Assignment rows: {len(assignments)}",
        f"- Assigned rows: {len(assigned)}",
        f"- Rejected rows: {len(assignments) - len(assigned)}",
        f"- Synthetic candidate rows: {len(synthetic)}",
        f"- Median assigned utilisation percent: {float(assigned['utilisation_percent'].median(skipna=True)):.3f}"
        if not assigned.empty
        else "- Median assigned utilisation percent: unavailable",
        "",
        "## Status Counts",
        "",
        markdown_table(status_counts, max_rows=20),
        "",
        "## Station Type Counts",
        "",
        markdown_table(type_counts, max_rows=20),
        "",
        "## Rejection Sample",
        "",
        markdown_table(rejection_sample, max_rows=30),
        "",
        "## Source Paths",
        "",
        f"- Station inventory: `{station_root}`",
        f"- Topology root: `{topology_root}`",
        "",
        "## Caveats",
        "",
        "- MW-scale stations require `depot` or `rapid_hub` classification before assignment.",
        "- Service laterals reject loads above the service-lateral cap.",
        "- PCC assignment checks local connection plausibility; detailed PF feasibility is still validated later by AC PF.",
        "- Transformer headroom uses calibrated base-load evidence where available and remains a planning proxy.",
        "- Synthetic candidate rows are planning candidates for coverage expansion, not observed EV stations.",
    ]
    return "\n".join(lines)


def _station_inventory_lookup(station_inventory: pd.DataFrame | None) -> dict[str, dict[str, object]]:
    if station_inventory is None or station_inventory.empty or "station_id" not in station_inventory.columns:
        return {}
    lookup: dict[str, dict[str, object]] = {}
    for _, row in station_inventory.iterrows():
        station_id = str(row["station_id"])
        peak = connector_peak_kw(row.get("connectors_json"), fallback_kw=_coerce_float(row.get("rating_value")) or 7.4)
        lookup[station_id] = {
            "connector_peak_kw": peak,
            "station_type": infer_station_type(peak),
            "name": row.get("name"),
        }
    return lookup


def _calibration_lookup(base_load_calibration: pd.DataFrame | None) -> dict[str, dict[str, object]]:
    if base_load_calibration is None or base_load_calibration.empty or "secondary_area_id" not in base_load_calibration.columns:
        return {}
    return {
        str(row["secondary_area_id"]): row.to_dict()
        for _, row in base_load_calibration.iterrows()
    }


def _read_parquet_optional(path: Path) -> pd.DataFrame:
    try:
        if path.exists():
            return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame()


def _parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    return list(pq.ParquetDataset(path).schema.names)


def _empty_assignment_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=_assignment_columns())


def _assignment_columns() -> list[str]:
    return [
            "asset_id",
            "station_type",
            "requested_peak_kw",
            "requested_energy_kwh",
            "secondary_area_id",
            "source_node_id",
            "source_dataset",
            "synthetic_candidate",
            "site_use_case",
            "charger_current_type",
            "candidate_station_status",
            "placement_policy",
            "pcc_node_id",
            "connection_role",
            "pcc_max_connection_kw",
            "pcc_path_thermal_headroom_kw",
            "pcc_voltage_headroom_pu",
            "pcc_evidence_quality",
            "status",
            "reasons",
            "utilisation_percent",
            "synthetic_candidate_headroom_kw",
    ]


def _ensure_assignment_contract_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    defaults = {
        "synthetic_candidate": False,
        "site_use_case": "public_charging",
        "charger_current_type": "unknown",
        "candidate_station_status": "observed_existing_station",
        "placement_policy": "observed_station_to_plausible_pcc",
        "synthetic_candidate_headroom_kw": 0.0,
    }
    for column, default in defaults.items():
        if column not in frame.columns:
            frame[column] = default
    for column in _assignment_columns():
        if column not in frame.columns:
            frame[column] = None
    return frame[_assignment_columns()]


def _synthetic_candidate_modes(headroom_kw: float) -> list[dict[str, object]]:
    modes = [
        {
            "station_type": "synthetic_residential_home_ac",
            "site_use_case": "home_residential_ac",
            "charger_current_type": "ac",
            "nominal_peak_kw": 7.4,
            "requested_energy_kwh": 12.0,
            "headroom_fraction": 0.10,
            "minimum_peak_kw": 3.7,
        },
        {
            "station_type": "synthetic_workplace_ac",
            "site_use_case": "workplace_ac",
            "charger_current_type": "ac",
            "nominal_peak_kw": 22.0,
            "requested_energy_kwh": 40.0,
            "headroom_fraction": 0.20,
            "minimum_peak_kw": 7.4,
        },
        {
            "station_type": "synthetic_public_dc",
            "site_use_case": "public_dc",
            "charger_current_type": "dc",
            "nominal_peak_kw": 50.0,
            "requested_energy_kwh": 80.0,
            "headroom_fraction": 0.30,
            "minimum_peak_kw": 25.0,
        },
    ]
    selected = []
    for mode in modes:
        requested_peak = min(float(mode["nominal_peak_kw"]), headroom_kw * float(mode["headroom_fraction"]))
        if requested_peak >= float(mode["minimum_peak_kw"]):
            selected.append({**mode, "requested_peak_kw": requested_peak})
    return selected


def _site_use_case_for_station_type(station_type: str) -> str:
    text = str(station_type).lower()
    if "depot" in text or "fleet" in text:
        return "depot_fleet_ac"
    if "rapid" in text:
        return "public_dc"
    if "work" in text:
        return "workplace_ac"
    if "home" in text or "residential" in text:
        return "home_residential_ac"
    return "public_ac"


def _charger_current_type_for_station_type(station_type: str) -> str:
    text = str(station_type).lower()
    if "rapid" in text or "dc" in text:
        return "dc"
    return "ac"


def _distance_between_rows(left: pd.Series, right: pd.Series) -> float:
    lx = _coerce_float(_first_present(left, ["x"], 0.0))
    ly = _coerce_float(_first_present(left, ["y"], 0.0))
    rx = _coerce_float(_first_present(right, ["x"], 0.0))
    ry = _coerce_float(_first_present(right, ["y"], 0.0))
    return float(np.hypot(lx - rx, ly - ry))


def _first_present(row: pd.Series, candidates: Sequence[str], default: object = None) -> object:
    for column in candidates:
        if column in row.index and pd.notna(row[column]) and str(row[column]).strip():
            return row[column]
    return default


def _coerce_float(value: object) -> float:
    if value is None or pd.isna(value):
        return 0.0
    if isinstance(value, (int, float, np.number)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else 0.0
    try:
        numeric = float(str(value).strip().replace(",", ""))
    except ValueError:
        return 0.0
    return numeric if np.isfinite(numeric) else 0.0
