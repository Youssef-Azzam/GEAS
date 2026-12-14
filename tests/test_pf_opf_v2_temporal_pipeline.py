from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from implementation_root.surrogate.pf_opf_v2.temporal_dataset import (
    assign_area_splits,
    build_temporal_cache,
    build_temporal_sequence_manifest,
    leakage_report,
    validate_cache_manifest,
    validate_temporal_roots,
)
from implementation_root.surrogate.pf_opf_v2.temporal_metrics import horizon_metrics, temporal_graph_metrics
from implementation_root.surrogate.pf_opf_v2.temporal_models import (
    registered_temporal_model_names,
    temporal_research_table,
    torch_model_factory,
)
from implementation_root.surrogate.pf_opf_v2.temporal_training import train_torch_temporal_models


def _write_synthetic_temporal_root(tmp_path: Path, steps: int = 3) -> pd.DataFrame:
    root = tmp_path / "solver" / "snapshot=pf_surrogate_v3_synthetic_v3b_all48"
    scenario_root = tmp_path / "scenario_factory" / "snapshot=pf_surrogate_v3_synthetic_v3b_all48"
    topology_root = tmp_path / "topology" / "snapshot=pf_surrogate_v3_synthetic_v3b_all48"
    for path in (root, scenario_root, topology_root):
        path.mkdir(parents=True, exist_ok=True)
    scenario_id = "scenario_a"
    area_id = "area_a"
    labels = pd.DataFrame(
        {
            "scenario_id": [scenario_id],
            "secondary_area_id": [area_id],
            "label_valid_for_gnn": [True],
            "pf_converged": [True],
        }
    )
    labels.to_parquet(root / "labels.parquet")
    summary = pd.DataFrame(
        {
            "scenario_id": [scenario_id] * steps,
            "secondary_area_id": [area_id] * steps,
            "time_index": list(range(steps)),
            "pf_converged": [True] * steps,
            "primary_class": ["SAFE"] * steps,
            "v_min_pu": [0.99, 0.985, 0.98][:steps],
            "max_line_loading_percent": [30.0, 35.0, 40.0][:steps],
            "max_trafo_loading_percent": [20.0, 21.0, 22.0][:steps],
            "stress_score": [0.0] * steps,
        }
    )
    summary.to_parquet(root / "per_step_summary.parquet")
    summary.to_parquet(root / "timeseries_margins.parquet")
    summary[["scenario_id", "secondary_area_id", "time_index"]].to_parquet(root / "boundary_ladder_summary.parquet")
    node_rows = []
    edge_rows = []
    for time_idx in range(steps):
        for node_id, node_type in [("n0", "transformer"), ("n1", "service_terminal")]:
            node_rows.append(
                {
                    "scenario_id": scenario_id,
                    "secondary_area_id": area_id,
                    "time_index": time_idx,
                    "node_id": node_id,
                    "node_type": node_type,
                    "feeder_id": "source" if node_id == "n0" else "feeder_01",
                    "base_p_kw": 1.0 + time_idx,
                    "base_q_kvar": 0.1,
                    "ev_p_kw": 0.2,
                    "ev_q_kvar": 0.02,
                    "total_p_kw": 1.2 + time_idx,
                    "total_q_kvar": 0.12,
                    "depth_to_root": 0.0 if node_id == "n0" else 1.0,
                    "path_r_ohm_to_root": 0.0 if node_id == "n0" else 0.01,
                    "path_x_ohm_to_root": 0.0 if node_id == "n0" else 0.02,
                    "vm_pu": 1.0 - 0.01 * time_idx,
                    "pf_converged": True,
                }
            )
        edge_rows.append(
            {
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "time_index": time_idx,
                "edge_id": "e0",
                "from_node_id": "n0",
                "to_node_id": "n1",
                "edge_type": "service_lateral",
                "feeder_id": "feeder_01",
                "length_km": 0.1,
                "r_ohm_per_km": 0.2,
                "x_ohm_per_km": 0.05,
                "max_i_ka": 0.3,
                "loading_percent": 10.0 + time_idx,
                "pf_converged": True,
            }
        )
    pd.DataFrame(node_rows).to_parquet(root / "pf_node_labels.parquet")
    pd.DataFrame(edge_rows).to_parquet(root / "pf_edge_labels.parquet")
    pd.DataFrame(
        {
            "scenario_id": [scenario_id],
            "secondary_area_id": [area_id],
            "scenario_family": ["synthetic"],
            "production_proxy": [False],
            "stress_training": [True],
            "synthetic_stress": [False],
            "synthetic_ev_session": [False],
            "timesteps": [steps],
        }
    ).to_parquet(scenario_root / "scenario_manifest.parquet")
    pd.DataFrame(
        {
            "scenario_id": [scenario_id] * steps,
            "secondary_area_id": [area_id] * steps,
            "electrical_node_id": ["n1"] * steps,
            "time_index": list(range(steps)),
            "injection_type": ["base_calibrated_load"] * steps,
            "p_kw": [1.0, 2.0, 3.0][:steps],
            "q_kvar": [0.1, 0.2, 0.3][:steps],
        }
    ).to_parquet(scenario_root / "injection_timeseries.parquet")
    pd.DataFrame(
        {
            "electrical_node_id": ["n0", "n1"],
            "secondary_area_id": [area_id, area_id],
            "node_type": ["transformer", "service_terminal"],
            "feeder_id": ["source", "feeder_01"],
        }
    ).to_parquet(topology_root / "electrical_nodes.parquet")
    pd.DataFrame(
        {
            "electrical_edge_id": ["e0"],
            "secondary_area_id": [area_id],
            "from_node_id": ["n0"],
            "to_node_id": ["n1"],
            "edge_type": ["service_lateral"],
            "feeder_id": ["feeder_01"],
            "length_km": [0.1],
            "r_ohm_per_km": [0.2],
            "x_ohm_per_km": [0.05],
            "max_i_ka": [0.3],
        }
    ).to_parquet(topology_root / "electrical_edges.parquet")
    return pd.DataFrame(
        [
            {
                "root_id": "root_00000",
                "root_path": str(root),
                "scenario_root_path": str(scenario_root),
                "topology_root_path": str(topology_root),
            }
        ]
    )


def test_temporal_manifest_and_cache_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    root_index = _write_synthetic_temporal_root(tmp_path)
    validated, root_report = validate_temporal_roots(root_index)
    manifest, sequence_report = build_temporal_sequence_manifest(validated, expected_steps=3)
    manifest = assign_area_splits(manifest)
    cache_manifest, cache_report = build_temporal_cache(manifest, tmp_path / "cache", expected_steps=3)

    assert root_report["temporal_ready_root_count"] == 1
    assert sequence_report["valid_sequence_count"] == 1
    assert leakage_report(manifest)["passed"] is True
    assert cache_report["cached_sequence_count"] == 1
    assert validate_cache_manifest(cache_manifest)["schema_consistent"] is True


def test_temporal_cache_reuse_uses_current_split_metadata(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    root_index = _write_synthetic_temporal_root(tmp_path)
    validated, _root_report = validate_temporal_roots(root_index)
    manifest, _sequence_report = build_temporal_sequence_manifest(validated, expected_steps=3)
    manifest["split"] = "train"
    _cache_manifest, _cache_report = build_temporal_cache(manifest, tmp_path / "runs" / "run_a" / "cache", expected_steps=3)

    current_manifest = manifest.copy()
    current_manifest["split"] = "test"
    reused_manifest, reuse_report = build_temporal_cache(
        current_manifest,
        tmp_path / "runs" / "run_b" / "cache",
        expected_steps=3,
    )

    assert reuse_report["reused_existing_cache"] is True
    assert reused_manifest["split"].tolist() == ["test"]


def test_temporal_horizon_metrics_do_not_overwrite_full_sequence_classification() -> None:
    y_true = np.array(
        [
            [[1.00, 20.0, 20.0, 0.0], [0.94, 20.0, 20.0, 1.0]],
            [[1.00, 20.0, 20.0, 0.0], [1.00, 20.0, 20.0, 0.0]],
        ],
        dtype=float,
    )
    y_pred = np.array(
        [
            [[1.00, 20.0, 20.0, 0.0], [1.00, 20.0, 20.0, 0.0]],
            [[1.00, 20.0, 20.0, 0.0], [1.00, 20.0, 20.0, 0.0]],
        ],
        dtype=float,
    )

    full_metrics = temporal_graph_metrics(y_true, y_pred)
    combined = {**full_metrics, **horizon_metrics(y_true, y_pred, horizons=(1, 2))}

    assert combined["safe_support"] == 3
    assert combined["violation_support"] == 1
    assert "h1_safe_support" in combined
    assert "h2_violation_support" in combined


def test_temporal_model_registry_and_forward(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    root_index = _write_synthetic_temporal_root(tmp_path)
    validated, _root_report = validate_temporal_roots(root_index)
    manifest, _sequence_report = build_temporal_sequence_manifest(validated, expected_steps=3)
    manifest["split"] = "train"
    cache_manifest, _cache_report = build_temporal_cache(manifest, tmp_path / "cache", expected_steps=3)
    sample = torch.load(cache_manifest.iloc[0]["cache_path"], map_location="cpu", weights_only=False)
    batch = {
        "x": sample["x"].unsqueeze(0),
        "edge_index": sample["edge_index"],
        "edge_attr": sample["edge_attr"],
        "injection_summary": sample["injection_summary"].unsqueeze(0),
    }
    assert "dcrnn" in registered_temporal_model_names()
    assert "edge_temporal_pfnet" in registered_temporal_model_names()
    assert "circuit_resistance_pfnet" in registered_temporal_model_names()
    assert "resistance_attention_pfnet" in registered_temporal_model_names()
    assert len(temporal_research_table()) >= 10
    for model_name in ["edge_temporal_pfnet", "circuit_resistance_pfnet", "resistance_attention_pfnet"]:
        model = torch_model_factory(
            model_name,
            input_dim=sample["injection_summary"].shape[-1],
            node_dim=sample["x"].shape[-1],
            edge_dim=sample["edge_attr"].shape[-1],
            hidden_dim=8,
        )
        out = model(batch)

        assert out["graph"].shape == (1, 3, 4)
        assert out["node"].shape[:3] == (1, 3, 2)
        assert out["edge"].shape[:3] == (1, 3, 2)


def test_temporal_training_checkpoint_resume(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    root_index = _write_synthetic_temporal_root(tmp_path)
    validated, _root_report = validate_temporal_roots(root_index)
    manifest, _sequence_report = build_temporal_sequence_manifest(validated, expected_steps=3)
    manifest["split"] = "train"
    cache_manifest, _cache_report = build_temporal_cache(manifest, tmp_path / "cache", expected_steps=3)
    cache_manifest = pd.concat(
        [
            cache_manifest.assign(split="train"),
            cache_manifest.assign(split="validation"),
            cache_manifest.assign(split="test"),
        ],
        ignore_index=True,
    )
    run_root = tmp_path / "run"

    metrics_1, _pred_1, skipped_1 = train_torch_temporal_models(
        cache_manifest,
        run_root,
        model_names=["mlp_flattened_sequence"],
        epochs=1,
        hidden_dim=4,
        device="cpu",
        max_train_sequences_per_epoch=1,
        max_eval_sequences=1,
        progress_every=0,
        checkpoint_every_epochs=1,
        resume_from_checkpoint=False,
        use_progress_bar=False,
    )
    metrics_2, _pred_2, skipped_2 = train_torch_temporal_models(
        cache_manifest,
        run_root,
        model_names=["mlp_flattened_sequence"],
        epochs=2,
        hidden_dim=4,
        device="cpu",
        max_train_sequences_per_epoch=1,
        max_eval_sequences=1,
        progress_every=0,
        checkpoint_every_epochs=1,
        resume_from_checkpoint=True,
        use_progress_bar=False,
    )

    assert skipped_1 == []
    assert skipped_2 == []
    assert len(metrics_1) == 1
    assert len(metrics_2) == 1
    assert (run_root / "checkpoints" / "mlp_flattened_sequence_best.pt").exists()
    assert (run_root / "checkpoints" / "mlp_flattened_sequence_latest.pt").exists()
    assert (run_root / "checkpoints" / "mlp_flattened_sequence_epoch_0001.pt").exists()
    assert (run_root / "checkpoints" / "mlp_flattened_sequence_epoch_0002.pt").exists()
    history = pd.read_csv(run_root / "mlp_flattened_sequence_history.csv")
    assert int(history["epoch"].max()) == 2
