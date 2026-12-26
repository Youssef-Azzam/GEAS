import argparse
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser(
    description="Run GEAS scientific smoke checks on the restored batch-0 dataset."
)
parser.add_argument("mode", choices=["advisory", "solver"])
parser.add_argument("--project-root", type=Path, default=Path.cwd())
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--reports", type=Path, required=True)
parser.add_argument(
    "--case", choices=["lowest-stress", "held-out"], default="lowest-stress"
)
args = parser.parse_args()
work = args.inputs.resolve(strict=True)
reports = args.reports.resolve()
mode = args.mode
code = args.project_root.resolve(strict=True)
os.chdir(code)
sys.path.insert(0, str(code))
snapshot = (
    "snapshot=pf_surrogate_v3_physical_balanced_all48_full4395_bal48on001_batch_0"
)
scenario_root = code / "implementation_root/scenario_factory" / snapshot
topology_root = work / "topology"
inputs = pd.read_parquet(scenario_root / "injection_timeseries.parquet")
scenarios = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
sequences = pd.read_parquet(
    work / "sequence/balanced_temporal_sequence_manifest.parquet"
)
linked = sequences[
    sequences.scenario_root_path.str.endswith(scenario_root.name)
    & sequences.sequence_valid_for_training
    & sequences.step_count.eq(48)
    & sequences.expected_steps.eq(48)
].copy()
linked_ids = set(zip(linked.secondary_area_id, linked.scenario_id, strict=True))
assert len(linked_ids) == len(linked) == len(scenarios) == 140
assert linked_ids == set(
    zip(scenarios.secondary_area_id, scenarios.scenario_id, strict=True)
)
nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
candidates = pd.read_parquet(topology_root / "topology_candidates.parquet").set_index(
    "secondary_area_id"
)
selection = linked[
    linked.pf_converged_all
    & linked.worst_primary_class.eq("SAFE")
    & linked.production_proxy
]
if args.case == "held-out":
    selection = linked[
        linked.pf_converged_all & linked.split.eq("test") & linked.production_proxy
    ]
elif selection.empty:
    selection = linked[linked.pf_converged_all & linked.production_proxy]
controllable = inputs[
    inputs.controllable.fillna(False)
    & inputs.injection_type.str.contains("ev", case=False)
]
selection = selection[selection.scenario_id.isin(controllable.scenario_id)].sort_values(
    ["max_stress_score", "sequence_id"]
)
assert not selection.empty
row = selection.iloc[0]
area, sid = row.secondary_area_id, row.scenario_id
scenario = scenarios[
    (scenarios.secondary_area_id == area) & (scenarios.scenario_id == sid)
].iloc[0]
injection = inputs[
    (inputs.secondary_area_id == area) & (inputs.scenario_id == sid)
].copy()
n = nodes[nodes.secondary_area_id == area]
e = edges[edges.secondary_area_id == area]
assert len(n) and len(e) and set(injection.time_index) == set(range(48))
assert set(injection.electrical_node_id) <= set(n.electrical_node_id)
print(
    "Matched real 48-step scenario",
    sid,
    "with nodes",
    len(n),
    "edges",
    len(e),
    flush=True,
)

if mode == "advisory":
    # Keep archived bytes intact. Build a bounded derivative for this clean-room dataset.
    from fastapi.testclient import TestClient
    from implementation_root.advisory_service.app import create_app
    from implementation_root.advisory_service.config import AdvisorySettings

    target = reports / "advisory"
    target.mkdir(parents=True, exist_ok=True)
    frame = linked.loc[[row.name]].copy()
    # The scenario checkout can sit on a different Windows volume than the validation output.
    frame.loc[:, "scenario_root_path"] = scenario_root.as_posix()
    frame.loc[:, "topology_root_path"] = Path(
        os.path.relpath(topology_root, target)
    ).as_posix()
    frame.to_parquet(target / "sequences.parquet", index=False)
    manifest = target / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_name": "geas_archive4_batch0_validation",
                "accepted_for_notebook30": True,
                "accepted_for_notebook36": True,
                "balanced_temporal_sequence_manifest": "sequences.parquet",
            }
        ),
        encoding="utf8",
    )
    settings = AdvisorySettings(
        snapshot_manifest_path=manifest,
        model_registry_dir=code / "outputs/advisory/model_registry",
        audit_log_path=target / "audit.jsonl",
    )
    with TestClient(create_app(settings=settings)) as client:
        status = client.get("/v1/snapshots")
        status.raise_for_status()
        matching = [
            x for x in status.json()["snapshots"] if x["snapshot_id"] == row.sequence_id
        ]
        assert len(matching) == 1
        response = client.post(
            "/v1/proposals/evaluate",
            json={
                "proposal_id": "phase2-real-batch0-smoke",
                "snapshot_id": row.sequence_id,
                "area_id": area,
                "metadata": {"scenario_id": sid},
                "submitted_schedule": [{"step": i, "ev_kw": 0.0} for i in range(48)],
            },
        )
        response.raise_for_status()
        verdict = response.json()
        predictions = verdict["predictions"]["v_min_pu"]
        assert len(predictions) == 48 and all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in predictions
        ), (verdict["model_status"], verdict["reason_codes"])
        (target / "advisory-result.json").write_text(
            json.dumps(verdict, indent=2), encoding="utf8"
        )
        print(
            "Model-backed advisory returned 48 finite minimum-voltage predictions",
            verdict["model_status"],
            verdict["verdict"],
            "split",
            row.split,
            flush=True,
        )
elif mode == "solver":
    from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels import (
        OpfConstraintPolicy,
        solve_single_step_ac_opf,
        solve_all48_radial_branch_flow_socp,
    )

    kwargs = dict(
        scenario=scenario,
        area_nodes=n,
        area_edges=e,
        scenario_injections=injection,
        transformer_kva=float(candidates.loc[area, "onan_kva_total"]),
        source_vm_pu=1.02,
        expected_steps=48,
        time_step_hours=0.5,
        policy=OpfConstraintPolicy(),
        availability_mode="session_aware_then_terminal_aggregate",
        write_post_pf_details=False,
    )
    target = reports / "solver"
    target.mkdir(parents=True, exist_ok=True)
    engines = {
        "single_step_ac_opf": solve_single_step_ac_opf,
        "all48_radial_branch_flow_socp": lambda **options: (
            solve_all48_radial_branch_flow_socp(
                **options,
                solver_timeout_seconds=120,
                radialization_mode="auto_spanning_tree",
            )
        ),
    }
    for name, engine in engines.items():
        result = engine(**kwargs)
        status = result["opf_ac_solver_status.parquet"].iloc[0]
        print(
            name,
            status["solver_status_detail"],
            status["solver_termination_status"],
            "post-PF converged",
            int(status["timesteps_post_pf_converged"]),
            flush=True,
        )
        for key, table in result.items():
            if isinstance(table, pd.DataFrame):
                table.to_parquet(target / f"{name}-{key}", index=False)
        assert status["solver_status_detail"] == "solved", status["invalid_reason"]
        assert int(status["timesteps_post_pf_converged"]) == 48
else:
    raise ValueError(mode)
