from __future__ import annotations

import json
import math
import base64
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pyproj import Transformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "pf_surrogate_v3_physical_smoke100_20260517T041459Z"
SCENARIO_ROOT = PROJECT_ROOT / "implementation_root" / "scenario_factory" / f"snapshot={RUN_ID}"
TOPOLOGY_ROOT = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9" / f"snapshot={RUN_ID}"
SOLVER_ROOT = PROJECT_ROOT / "implementation_root" / "solver" / f"snapshot={RUN_ID}"
OUTPUT_ROOT = PROJECT_ROOT / "dashboard" / "public" / "data" / "phase1" / "dashboard_bundle_v3_smoke100"
PAYLOAD_ROOT = OUTPUT_ROOT / "scenario_payloads"


def clean_value(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, "item"):
        return clean_value(value.item())
    return value


def clean_record(record: dict) -> dict:
    return {str(key): clean_value(value) for key, value in record.items()}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def scenario_payload_filename(scenario_id: str) -> str:
    encoded = base64.urlsafe_b64encode(str(scenario_id).encode("utf-8")).decode("ascii")
    return encoded.rstrip("=") + ".json"


def tier_label(primary_class: str) -> str:
    text = str(primary_class or "SAFE").lower()
    if text == "violation":
        return "violation"
    if text == "near":
        return "near"
    if text == "infeasible":
        return "infeasible"
    return "safe"


def tier_int(tier: str) -> int:
    return {"safe": 0, "near": 1, "violation": 2, "infeasible": 3}.get(str(tier).lower(), 0)


def safe_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def transform_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
    transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(
        pd.to_numeric(nodes["x"], errors="coerce").fillna(0.0).to_numpy(),
        pd.to_numeric(nodes["y"], errors="coerce").fillna(0.0).to_numpy(),
    )
    out = nodes.copy()
    out["lon"] = lon
    out["lat"] = lat
    return out


def build_nodes(nodes: pd.DataFrame, scenarios: pd.DataFrame) -> list[dict]:
    node_rows: list[dict] = []
    area_class = (
        scenarios.assign(_tier=scenarios["primary_class"].map(tier_label))
        .groupby("secondary_area_id")["_tier"]
        .agg(lambda values: max(values, key=tier_int))
        .to_dict()
    )
    for _, row in nodes.iterrows():
        area_id = str(row["secondary_area_id"])
        node_id = str(row["electrical_node_id"])
        node_rows.append(
            clean_record(
                {
                    "bus": node_id,
                    "node_id": node_id,
                    "name": node_id,
                    "label": node_id,
                    "depot_name": area_id,
                    "secondary_area_id": area_id,
                    "node_type": str(row.get("node_type") or "lv_node"),
                    "vn_kv": safe_float(row.get("vn_kv"), 0.4),
                    "lat": safe_float(row.get("lat")),
                    "lon": safe_float(row.get("lon")),
                    "source_class": row.get("source_class"),
                    "truth_status": row.get("truth_status"),
                }
            )
        )
    transformer_nodes = nodes[nodes["node_type"].astype(str).eq("transformer")].copy()
    for _, row in transformer_nodes.iterrows():
        area_id = str(row["secondary_area_id"])
        anchor_id = f"area_anchor::{area_id}"
        node_rows.append(
            clean_record(
                {
                    "bus": anchor_id,
                    "node_id": anchor_id,
                    "name": anchor_id,
                    "label": f"Area anchor {area_id}",
                    "depot_name": area_id,
                    "secondary_area_id": area_id,
                    "node_type": "depot",
                    "vn_kv": 0.4,
                    "lat": safe_float(row.get("lat")),
                    "lon": safe_float(row.get("lon")),
                    "overall_tier": area_class.get(area_id, "safe"),
                }
            )
        )
    return node_rows


def build_edges(edges: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for _, row in edges.iterrows():
        edge_type = str(row.get("edge_type") or "")
        kind = "trafo" if "transformer" in edge_type else "line"
        rows.append(
            clean_record(
                {
                    "edge_id": str(row["electrical_edge_id"]),
                    "from_bus": str(row["from_node_id"]),
                    "to_bus": str(row["to_node_id"]),
                    "kind": kind,
                    "depot_name": str(row["secondary_area_id"]),
                    "secondary_area_id": str(row["secondary_area_id"]),
                    "edge_type": edge_type,
                    "length_km": safe_float(row.get("length_km")),
                    "max_i_ka": safe_float(row.get("max_i_ka")),
                    "truth_status": row.get("route_truth_status"),
                }
            )
        )
    return rows


def build_timeseries(injections: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    grouped = (
        injections.groupby(["scenario_id", "time_index", "injection_type"], dropna=False)["p_kw"]
        .sum()
        .unstack(fill_value=0.0)
        .reset_index()
    )
    for column in ["base_calibrated_load", "ev_session_replay_load"]:
        if column not in grouped.columns:
            grouped[column] = 0.0
    output: dict[str, dict[str, list[float]]] = {}
    for scenario_id, frame in grouped.groupby("scenario_id", sort=False):
        frame = frame.sort_values("time_index")
        output[str(scenario_id)] = {
            "background_kw": [safe_float(value) for value in frame["base_calibrated_load"].tolist()],
            "ev_kw": [safe_float(value) for value in frame["ev_session_replay_load"].tolist()],
            "total_kw": [safe_float(a + b) for a, b in zip(frame["base_calibrated_load"], frame["ev_session_replay_load"])],
        }
    return output


def scenario_payload(
    row: pd.Series,
    node_labels: pd.DataFrame,
    edge_labels: pd.DataFrame,
    timeseries: dict[str, dict[str, list[float]]],
) -> dict:
    scenario_id = str(row["scenario_id"])
    area_id = str(row["secondary_area_id"])
    tier = tier_label(row.get("primary_class"))
    scenario_nodes = node_labels[node_labels["scenario_id"].astype(str).eq(scenario_id)].copy()
    scenario_edges = edge_labels[edge_labels["scenario_id"].astype(str).eq(scenario_id)].copy()
    bus_order = scenario_nodes["node_id"].astype(str).tolist()
    bus_voltage = [safe_float(value, None) for value in scenario_nodes["vm_pu"].tolist()]
    line_frame = scenario_edges[~scenario_edges["edge_type"].astype(str).str.contains("transformer", case=False, na=False)]
    trafo_frame = scenario_edges[scenario_edges["edge_type"].astype(str).str.contains("transformer", case=False, na=False)]
    line_order = line_frame["edge_id"].astype(str).tolist()
    trafo_order = trafo_frame["edge_id"].astype(str).tolist()
    line_loading = [safe_float(value, None) for value in line_frame["loading_percent"].tolist()]
    trafo_loading = [safe_float(value, None) for value in trafo_frame["loading_percent"].tolist()]
    ts = timeseries.get(scenario_id, {"background_kw": [0.0] * 48, "ev_kw": [0.0] * 48, "total_kw": [0.0] * 48})
    return clean_record(
        {
            "scenario_id": scenario_id,
            "scenario_name": f"{row.get('scenario_family')}::{area_id}",
            "scenario_family": row.get("scenario_family"),
            "depot_name": area_id,
            "depot_id": area_id,
            "simbench_network_id": "pf_surrogate_v3_physical_smoke100",
            "primary_injection_node": row.get("critical_node_id") or row.get("v_min_bus_id"),
            "secondary_injection_node": row.get("critical_node_id"),
            "chosen_ukpn_candidate": area_id,
            "candidate_id": area_id,
            "overall_tier": tier,
            "overall_label": tier_int(tier),
            "voltage_tier": str(row.get("voltage_tier") or "").split("-")[0],
            "thermal_tier": str(row.get("line_tier") or "").split("-")[0],
            "stress_max": safe_float(row.get("stress_score")),
            "stress_mean": safe_float(row.get("stress_score")),
            "v_min": safe_float(row.get("v_min_pu")),
            "v_max": safe_float(row.get("v_max_pu")),
            "max_line_loading": safe_float(row.get("max_line_loading_percent")),
            "max_trafo_loading": safe_float(row.get("max_trafo_loading_percent")),
            "ev_energy_mwh": safe_float(row.get("total_ev_energy_kwh")) / 1000.0,
            "peak_ev_mw": max(ts["ev_kw"]) / 1000.0 if ts["ev_kw"] else 0.0,
            "worst_bus_id": row.get("v_min_bus_id"),
            "worst_line_id": row.get("critical_edge_id"),
            "worst_trafo_id": row.get("critical_element_id") if str(row.get("critical_element_type")) == "trafo" else None,
            "worst_timestep": int(safe_float(row.get("critical_time_index"))),
            "buses_safe_pct": 100.0 * (sum(v >= 0.97 for v in bus_voltage if v is not None) / max(len(bus_voltage), 1)),
            "buses_near_pct": 100.0 * (sum(0.95 <= v < 0.97 for v in bus_voltage if v is not None) / max(len(bus_voltage), 1)),
            "buses_violation_pct": 100.0 * (sum(v < 0.95 for v in bus_voltage if v is not None) / max(len(bus_voltage), 1)),
            "lines_safe_pct": 100.0 * (sum(v < 90 for v in line_loading if v is not None) / max(len(line_loading), 1)),
            "lines_violation_pct": 100.0 * (sum(v >= 100 for v in line_loading if v is not None) / max(len(line_loading), 1)),
            "trafos_safe_pct": 100.0 * (sum(v < 90 for v in trafo_loading if v is not None) / max(len(trafo_loading), 1)),
            "trafos_violation_pct": 100.0 * (sum(v >= 100 for v in trafo_loading if v is not None) / max(len(trafo_loading), 1)),
            "n_buses_violation": int(sum(v < 0.95 for v in bus_voltage if v is not None)),
            "n_lines_violation": int(sum(v >= 100 for v in line_loading if v is not None)),
            "n_trafos_violation": int(sum(v >= 100 for v in trafo_loading if v is not None)),
            "confidence_score": 0.95,
            "review_status": "physical_smoke_review",
            "bridge_variant": "v3_physical_smoke",
            "capacity_headroom_percent": max(0.0, 100.0 - safe_float(row.get("max_trafo_loading_percent"))),
            "capacity_plausibility_status": "ok" if tier != "violation" else "warning",
            "bus_order": bus_order,
            "line_order": line_order,
            "trafo_order": trafo_order,
            "bus_vmin_over_horizon": bus_voltage,
            "line_loading_max_over_horizon": line_loading,
            "trafo_loading_max_over_horizon": trafo_loading,
            "timeseries": ts,
            "vehicle_presence": {
                "timeline": [
                    {
                        "step": i,
                        "charging_count": int(max(0, round(ev_kw / 22.0))),
                    }
                    for i, ev_kw in enumerate(ts["ev_kw"])
                ]
            },
            "recent_events": [
                {"type": "solver", "icon": "bolt", "color": "secondary", "asset_id": row.get("critical_element_id"), "timestamp": "V3 physical smoke", "description": f"PF solved as {tier}"},
                {"type": "qa", "icon": "fact_check", "color": "secondary", "asset_id": scenario_id, "timestamp": "V3 physical smoke", "description": "Critical-state PF only; not full time-slice PF."},
            ],
            "representative_disclaimer": "V3 physical smoke dashboard: representative secondary-area LV PF, not hidden UKPN underground LV cable truth.",
        }
    )


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PAYLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    labels = pd.read_parquet(SOLVER_ROOT / "labels.parquet")
    scenarios = pd.read_parquet(SCENARIO_ROOT / "scenarios.parquet")
    labels = labels.merge(
        scenarios[["scenario_id", "total_ev_energy_kwh"]],
        on="scenario_id",
        how="left",
    )
    nodes = transform_nodes(pd.read_parquet(TOPOLOGY_ROOT / "electrical_nodes.parquet"))
    edges = pd.read_parquet(TOPOLOGY_ROOT / "electrical_edges.parquet")
    node_labels = pd.read_parquet(
        SOLVER_ROOT / "pf_node_labels.parquet",
        columns=["scenario_id", "node_id", "vm_pu"],
    )
    edge_labels = pd.read_parquet(
        SOLVER_ROOT / "pf_edge_labels.parquet",
        columns=["scenario_id", "edge_id", "edge_type", "loading_percent"],
    )
    injections = pd.read_parquet(
        SCENARIO_ROOT / "injection_timeseries.parquet",
        columns=["scenario_id", "time_index", "injection_type", "p_kw"],
    )
    timeseries = build_timeseries(injections)

    nodes_payload = build_nodes(nodes, labels)
    edges_payload = build_edges(edges)
    scenario_summaries: list[dict] = []
    for _, row in labels.iterrows():
        tier = tier_label(row.get("primary_class"))
        scenario_id = str(row["scenario_id"])
        scenario_summaries.append(
            clean_record(
                {
                    "scenario_id": scenario_id,
                    "scenario_name": f"{row.get('scenario_family')}::{row.get('secondary_area_id')}",
                    "scenario_family": row.get("scenario_family"),
                    "depot_name": row.get("secondary_area_id"),
                    "overall_tier": tier,
                    "overall_label": tier_int(tier),
                    "v_min": safe_float(row.get("v_min_pu")),
                    "stress_max": safe_float(row.get("stress_score")),
                    "max_line_loading": safe_float(row.get("max_line_loading_percent")),
                    "max_trafo_loading": safe_float(row.get("max_trafo_loading_percent")),
                    "vehicle_count_assigned": int(max(timeseries.get(scenario_id, {}).get("ev_kw", [0.0])) / 22.0),
                    "chargepoint_count": int(max(1, max(timeseries.get(scenario_id, {}).get("ev_kw", [0.0])) / 50.0)),
                    "simbench_network_id": "pf_surrogate_v3_physical_smoke100",
                }
            )
        )
        payload = scenario_payload(row, node_labels, edge_labels, timeseries)
        write_json(PAYLOAD_ROOT / scenario_payload_filename(scenario_id), payload)

    demo = {
        tier: next((item["scenario_id"] for item in scenario_summaries if item["overall_tier"] == tier), None)
        for tier in ["safe", "near", "violation"]
    }
    class_counts = pd.Series([item["overall_tier"] for item in scenario_summaries]).value_counts().to_dict()
    manifest = {
        "version": "v3_physical_smoke100",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": RUN_ID,
        "time_resolution_minutes": 30,
        "horizon_steps": 48,
        "n_scenarios": len(scenario_summaries),
        "thresholds": {
            "v_min_limit": 0.95,
            "v_max_limit": 1.05,
            "v_near_low": 0.97,
            "v_near_high": 1.03,
            "line_loading_limit": 100.0,
            "thermal_near_limit": 90.0,
        },
        "representative_disclaimer": "V3 physical smoke: representative secondary-area LV PF only; not hidden UKPN underground LV cable truth; critical PF is not full time-slice PF.",
    }
    kpis = {
        "scenario_count": len(scenario_summaries),
        "area_count": int(labels["secondary_area_id"].nunique()),
        "node_count": len(nodes_payload),
        "edge_count": len(edges_payload),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "representative_disclaimer": manifest["representative_disclaimer"],
    }
    write_json(OUTPUT_ROOT / "manifest.json", manifest)
    write_json(OUTPUT_ROOT / "nodes.json", nodes_payload)
    write_json(OUTPUT_ROOT / "edges.json", edges_payload)
    write_json(OUTPUT_ROOT / "scenarios.json", scenario_summaries)
    write_json(OUTPUT_ROOT / "demo_scenarios.json", demo)
    write_json(OUTPUT_ROOT / "kpis_dataset.json", kpis)
    print(json.dumps({"bundle": str(OUTPUT_ROOT), "scenarios": len(scenario_summaries), "nodes": len(nodes_payload), "edges": len(edges_payload)}, indent=2))


if __name__ == "__main__":
    main()
