from __future__ import annotations

from typing import Literal

from .schemas import ProposalRequest, ScheduleStep


DEMO_AREA_ID = "demo-area-001"
DEMO_SNAPSHOT_ID = "demo-snapshot-48"
DEMO_DATA_MANIFEST_ID = "demo_fixture_snapshot_v1"


def demo_schedule(kind: Literal["safe", "cautious", "reject", "ood"] = "safe") -> list[ScheduleStep]:
    values: list[float] = []
    for step in range(48):
        if kind == "safe":
            value = 6.0 if step in range(4, 18) else 2.0
        elif kind == "cautious":
            value = 28.0 if step in range(16, 24) else 5.0
        elif kind == "ood":
            value = 130.0 if step in range(12, 30) else 30.0
        else:
            value = 72.0 if step in range(15, 27) else 8.0
        values.append(value)
    return [ScheduleStep(step=i, ev_kw=kw, station_id="station-demo", node_id="node-ev-1") for i, kw in enumerate(values)]


def demo_proposal(kind: Literal["safe", "cautious", "reject", "ood"] = "safe") -> ProposalRequest:
    schedule = demo_schedule(kind)
    return ProposalRequest(
        proposal_id=f"proposal-demo-{kind}",
        client_id="ev-side-demo",
        area_id=DEMO_AREA_ID,
        snapshot_id=DEMO_SNAPSHOT_ID,
        timebase_minutes=30,
        horizon_steps=48,
        submitted_schedule=schedule,
        requested_energy_kwh=sum(step.ev_kw for step in schedule) * 0.5,
        metadata={"fixture_kind": kind},
    )


def demo_snapshot_payload() -> dict:
    base_profile = [38.0 + (18.0 if 15 <= step <= 26 else 0.0) + (step % 6) for step in range(48)]
    existing_ev = [4.0 if 12 <= step <= 22 else 1.0 for step in range(48)]
    return {
        "snapshot_id": DEMO_SNAPSHOT_ID,
        "area_id": DEMO_AREA_ID,
        "data_manifest_id": DEMO_DATA_MANIFEST_ID,
        "training_support": {
            "area_ids": [DEMO_AREA_ID],
            "max_ev_kw": 95.0,
            "min_ev_kw": 0.0,
            "scenario_families": ["demo_fixture"],
        },
        "nodes": [
            {
                "node_id": "source",
                "node_type": "transformer",
                "base_p_kw": 0.0,
                "base_q_kvar": 0.0,
                "depth_to_root": 0.0,
                "path_r_ohm_to_root": 0.0,
                "path_x_ohm_to_root": 0.0,
                "is_source": 1.0,
            },
            {
                "node_id": "node-load-1",
                "node_type": "service_terminal",
                "base_p_kw": 32.0,
                "base_q_kvar": 6.0,
                "depth_to_root": 1.0,
                "path_r_ohm_to_root": 0.04,
                "path_x_ohm_to_root": 0.018,
                "is_service_terminal": 1.0,
            },
            {
                "node_id": "node-ev-1",
                "node_type": "public_ev",
                "base_p_kw": 18.0,
                "base_q_kvar": 3.0,
                "depth_to_root": 2.0,
                "path_r_ohm_to_root": 0.085,
                "path_x_ohm_to_root": 0.035,
                "is_public_ev_terminal": 1.0,
            },
        ],
        "edges": [
            {
                "edge_id": "edge-source-load",
                "from_node_id": "source",
                "to_node_id": "node-load-1",
                "edge_type": "lv_backbone_road_segment",
                "length_km": 0.09,
                "r_ohm_per_km": 0.642,
                "x_ohm_per_km": 0.083,
                "max_i_ka": 0.19,
            },
            {
                "edge_id": "edge-load-ev",
                "from_node_id": "node-load-1",
                "to_node_id": "node-ev-1",
                "edge_type": "public_ev_lateral",
                "length_km": 0.06,
                "r_ohm_per_km": 0.642,
                "x_ohm_per_km": 0.083,
                "max_i_ka": 0.14,
            },
        ],
        "base_load_kw_by_step": base_profile,
        "existing_ev_kw_by_step": existing_ev,
        "thermal_capacity_kw": 140.0,
    }
