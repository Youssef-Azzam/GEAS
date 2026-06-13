from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from implementation_root.solver.opf_ac_ev_contract import empty_frame
from implementation_root.surrogate.opf_ac_ev.data import (
    aggregate_opf_ac_ev_labels,
    build_terminal_learning_sample_from_aggregated_root,
    build_scenario_learning_table,
    build_terminal_learning_table,
    clean_learning_tables,
    deduplicate_hf_opf_ac_ev_inventory,
    discover_opf_ac_ev_dirs,
    read_parquet_dataset_sample,
    safe_feature_columns,
    terminal_learning_table_has_required_columns,
    worker_id_from_hf_path,
)
from implementation_root.surrogate.opf_ac_ev.training import (
    _changed_positive_weight,
    _select_change_probability_threshold,
    split_area_held_out,
    train_opf_ac_ev_surrogate_models,
)


def _write_contract_dir(root: Path, scenario_id: str = "s1", area: str = "area_1") -> Path:
    opf = root / "opf_ac_ev"
    opf.mkdir(parents=True)

    schedule = empty_frame("opf_ac_schedule_labels.parquet")
    schedule.loc[0, "scenario_id"] = scenario_id
    schedule.loc[0, "secondary_area_id"] = area
    schedule.loc[0, "scenario_family"] = "boundary_near"
    schedule.loc[0, "solver_status_detail"] = "solved"
    schedule.loc[0, "availability_model"] = "session_aware"
    schedule.loc[0, "valid_for_regression"] = True
    schedule.loc[0, "valid_for_status_classification"] = True
    schedule.loc[0, "valid_for_policy_training"] = True
    schedule.loc[0, "expected_steps"] = 48
    schedule.loc[0, "time_step_hours"] = 0.5
    schedule.loc[0, "total_original_ev_kwh"] = 10.0
    schedule.loc[0, "total_optimized_ev_kwh"] = 9.0
    schedule.loc[0, "total_served_ev_kwh"] = 9.0
    schedule.loc[0, "total_unserved_ev_kwh"] = 1.0
    schedule.loc[0, "energy_conservation_error_kwh"] = 0.0
    schedule.loc[0, "pre_control_primary_class_canonical"] = "NEAR"
    schedule.loc[0, "post_control_primary_class_canonical"] = "SAFE"
    schedule.loc[0, "pre_control_v_min_pu"] = 0.955
    schedule.loc[0, "pre_control_max_line_loading_percent"] = 95.0
    schedule.loc[0, "pre_control_max_trafo_loading_percent"] = 80.0
    schedule.loc[0, "post_control_v_min_pu"] = 0.971
    schedule.loc[0, "post_control_max_line_loading_percent"] = 85.0
    schedule.loc[0, "post_control_max_trafo_loading_percent"] = 76.0
    schedule.to_parquet(opf / "opf_ac_schedule_labels.parquet", index=False)

    terminal = empty_frame("opf_ac_terminal_labels.parquet")
    for idx in range(4):
        terminal.loc[idx, "scenario_id"] = scenario_id
        terminal.loc[idx, "secondary_area_id"] = area
        terminal.loc[idx, "scenario_family"] = "boundary_near"
        terminal.loc[idx, "solver_status_detail"] = "solved"
        terminal.loc[idx, "availability_model"] = "session_aware"
        terminal.loc[idx, "valid_for_regression"] = True
        terminal.loc[idx, "valid_for_policy_training"] = True
        terminal.loc[idx, "controllable_terminal_id"] = f"t{idx % 2}"
        terminal.loc[idx, "time_index"] = idx
        terminal.loc[idx, "original_ev_p_kw"] = 7.0
        terminal.loc[idx, "optimized_ev_p_kw"] = 5.0
        terminal.loc[idx, "ev_cap_kw"] = 7.0
        terminal.loc[idx, "served_energy_kwh"] = 2.5
        terminal.loc[idx, "unserved_energy_kwh"] = 0.5
        terminal.loc[idx, "availability_window_active"] = True
        terminal.loc[idx, "session_window_enforced"] = True
        terminal.loc[idx, "energy_conservation_satisfied"] = True
    terminal.to_parquet(opf / "opf_ac_terminal_labels.parquet", index=False)

    for name in [
        "opf_ac_constraint_labels.parquet",
        "opf_ac_objective_labels.parquet",
        "opf_ac_solver_status.parquet",
        "opf_ac_post_pf_node_labels.parquet",
        "opf_ac_post_pf_edge_labels.parquet",
    ]:
        frame = empty_frame(name)
        if "scenario_id" in frame.columns:
            frame.loc[0, "scenario_id"] = scenario_id
        if "secondary_area_id" in frame.columns:
            frame.loc[0, "secondary_area_id"] = area
        frame.to_parquet(opf / name, index=False)
    return opf


def test_worker_id_from_hf_path_handles_nested_worker_zip():
    path = "prefix/opf_ac_ev_0007/opf_ac_ev_output_opf_ac_ev_0007_001_root.zip"

    assert worker_id_from_hf_path(path) == "opf_ac_ev_0007"


def test_hf_inventory_dedupe_prefers_worker_combined_when_available():
    inventory = pd.DataFrame(
        [
            {
                "hf_path": "prefix/opf_ac_ev_0001/opf_ac_ev_output_opf_ac_ev_0001.zip",
                "zip_name": "opf_ac_ev_output_opf_ac_ev_0001.zip",
                "worker_id": "opf_ac_ev_0001",
            },
            {
                "hf_path": "prefix/opf_ac_ev_0001/opf_ac_ev_output_opf_ac_ev_0001_001_root.zip",
                "zip_name": "opf_ac_ev_output_opf_ac_ev_0001_001_root.zip",
                "worker_id": "opf_ac_ev_0001",
            },
            {
                "hf_path": "prefix/opf_ac_ev_0002/opf_ac_ev_output_opf_ac_ev_0002_001_root.zip",
                "zip_name": "opf_ac_ev_output_opf_ac_ev_0002_001_root.zip",
                "worker_id": "opf_ac_ev_0002",
            },
            {
                "hf_path": "prefix/opf_ac_ev_0002/opf_ac_ev_output_opf_ac_ev_0002_002_root.zip",
                "zip_name": "opf_ac_ev_output_opf_ac_ev_0002_002_root.zip",
                "worker_id": "opf_ac_ev_0002",
            },
        ]
    )

    selected = deduplicate_hf_opf_ac_ev_inventory(inventory, policy="prefer_worker_combined")

    assert selected["hf_path"].tolist() == [
        "prefix/opf_ac_ev_0001/opf_ac_ev_output_opf_ac_ev_0001.zip",
        "prefix/opf_ac_ev_0002/opf_ac_ev_output_opf_ac_ev_0002_001_root.zip",
        "prefix/opf_ac_ev_0002/opf_ac_ev_output_opf_ac_ev_0002_002_root.zip",
    ]
    assert set(selected["zip_role"]) == {"worker_combined", "worker_split"}


def test_discover_and_aggregate_contract_dirs(tmp_path):
    opf_dir = _write_contract_dir(tmp_path / "root")

    dirs = discover_opf_ac_ev_dirs([tmp_path])
    tables, manifest, report = aggregate_opf_ac_ev_labels(dirs, tmp_path / "aggregate")

    assert str(opf_dir) in set(dirs["opf_dir"])
    assert report["tables"]["opf_ac_schedule_labels"]["rows"] == 1
    assert len(tables["opf_ac_terminal_labels"]) == 4
    assert not manifest.empty


def test_learning_tables_cleaning_and_leakage_guard(tmp_path):
    dirs = discover_opf_ac_ev_dirs([_write_contract_dir(tmp_path / "root").parent])
    tables, _manifest, _report = aggregate_opf_ac_ev_labels(dirs, tmp_path / "aggregate")

    scenario = build_scenario_learning_table(tables)
    terminal = build_terminal_learning_table(tables)
    scenario, terminal, report = clean_learning_tables(scenario, terminal)
    features = safe_feature_columns(
        scenario,
        [
            "scenario_family",
            "pre_control_v_min_pu",
            "post_control_v_min_pu",
            "total_unserved_ev_kwh",
            "timesteps_solved",
            "timesteps_post_pf_converged",
            "socp_max_slack",
            "socp_mean_slack",
        ],
    )

    assert report["scenario_regression_rows"] == 1
    assert report["terminal_regression_rows"] == 4
    assert "post_control_v_min_pu" not in features
    assert "total_unserved_ev_kwh" not in features
    assert "timesteps_solved" not in features
    assert "timesteps_post_pf_converged" not in features
    assert "socp_max_slack" not in features
    assert "socp_mean_slack" not in features
    assert "pre_control_v_min_pu" in features


def test_terminal_learning_recovery_from_aggregated_root(tmp_path):
    dirs = discover_opf_ac_ev_dirs([_write_contract_dir(tmp_path / "root").parent])
    tables, _manifest, _report = aggregate_opf_ac_ev_labels(
        dirs,
        tmp_path / "aggregate",
        return_tables=False,
        batch_size_dirs=1,
    )
    scenario = build_scenario_learning_table(
        {
            "opf_ac_schedule_labels": pd.read_parquet(tmp_path / "aggregate" / "opf_ac_schedule_labels.parquet"),
            "opf_ac_terminal_labels": pd.DataFrame(),
        }
    )
    stale_terminal = tmp_path / "terminal_learning_table.parquet"
    pd.DataFrame().to_parquet(stale_terminal, index=False)

    recovered = build_terminal_learning_sample_from_aggregated_root(
        tmp_path / "aggregate",
        scenario,
        max_rows=10,
    )

    assert terminal_learning_table_has_required_columns(stale_terminal) is False
    assert {"optimized_ev_p_kw", "original_ev_p_kw", "regression_eligible", "terminal_numeric_ok"}.issubset(recovered.columns)
    assert len(recovered) == 4


def test_part_stratified_sample_reads_across_parquet_parts(tmp_path):
    dataset = tmp_path / "terminal_parts.parquet"
    dataset.mkdir()
    left = pd.DataFrame(
        {
            "scenario_id": [f"left_{idx}" for idx in range(10)],
            "valid_for_regression": [True] * 10,
            "original_ev_p_kw": [7.0] * 10,
            "optimized_ev_p_kw": [5.0] * 10,
            "ev_cap_kw": [7.0] * 10,
        }
    )
    right = pd.DataFrame(
        {
            "scenario_id": [f"right_{idx}" for idx in range(10)],
            "valid_for_regression": [idx % 2 == 0 for idx in range(10)],
            "original_ev_p_kw": [0.0] * 10,
            "optimized_ev_p_kw": [0.0] * 10,
            "ev_cap_kw": [0.0] * 10,
        }
    )
    left.to_parquet(dataset / "part_00000.parquet", index=False)
    right.to_parquet(dataset / "part_00001.parquet", index=False)

    sample = read_parquet_dataset_sample(
        dataset,
        max_rows=4,
        sample_strategy="part_stratified",
        filter_regression_eligible=True,
        prefer_informative=True,
    )

    assert len(sample) == 4
    assert sample["valid_for_regression"].all()
    assert sample["scenario_id"].str.startswith("left_").any()
    assert sample["scenario_id"].str.startswith("right_").any()


def test_area_split_is_disjoint(tmp_path):
    scenario_rows = []
    terminal_rows = []
    for idx in range(8):
        area = f"area_{idx}"
        scenario_rows.append({"scenario_id": f"s{idx}", "secondary_area_id": area})
        terminal_rows.append({"scenario_id": f"s{idx}", "secondary_area_id": area})
    scenario = pd.DataFrame(scenario_rows)
    terminal = pd.DataFrame(terminal_rows)

    scenario, terminal, report = split_area_held_out(scenario, terminal)

    assert report["leakage_free"] is True
    assert set(terminal["split"]).issubset(set(scenario["split"]))


def test_training_uses_terminal_hash_bucket_instead_of_raw_terminal_id(tmp_path):
    dirs = discover_opf_ac_ev_dirs([_write_contract_dir(tmp_path / "root").parent])
    tables, _manifest, _report = aggregate_opf_ac_ev_labels(dirs, tmp_path / "aggregate")
    scenario = build_scenario_learning_table(tables)
    terminal = build_terminal_learning_table(tables)
    scenario, terminal, _clean = clean_learning_tables(scenario, terminal)

    metrics, predictions, skipped = train_opf_ac_ev_surrogate_models(
        scenario,
        terminal,
        tmp_path / "run",
        model_names=["ridge_multioutput"],
        max_terminal_rows=4,
        neural_epochs=1,
        terminal_target_mode="delta_from_original",
    )
    manifest = json.loads((tmp_path / "run" / "model_output_manifest.json").read_text(encoding="utf-8"))
    feature_values = manifest["terminal_features"]

    assert not metrics.empty
    assert {"delta_kw_true", "delta_kw_pred", "changed_flag_1kw_true"}.issubset(predictions.columns)
    assert manifest["terminal_target_mode"] == "delta_from_original"
    assert skipped == []
    assert "terminal_id_hash_bucket" in feature_values
    assert "controllable_terminal_id" not in feature_values


def test_changed_positive_weight_uses_prevalence_and_respects_cap():
    labels = pd.Series([True, False, False, False, False])

    assert _changed_positive_weight(labels, max_weight=100.0) == 4.0
    assert _changed_positive_weight(pd.Series([True, False]), max_weight=0.5) == 1.0
    assert _changed_positive_weight(pd.Series([False, False]), max_weight=100.0) == 1.0


def test_change_probability_threshold_is_tuned_on_validation_repair_behavior():
    validation = pd.DataFrame(
        {
            "original_ev_p_kw": [10.0, 10.0, 10.0, 10.0],
            "optimized_ev_p_kw": [5.0, 10.0, 5.0, 10.0],
            "ev_cap_kw": [10.0, 10.0, 10.0, 10.0],
        }
    )
    raw_delta = pd.Series([-5.0, -5.0, -5.0, -5.0]).to_numpy()
    changed_probability = pd.Series([0.90, 0.10, 0.80, 0.20]).to_numpy()

    selected, report = _select_change_probability_threshold(
        validation,
        raw_delta,
        changed_probability,
        terminal_target_mode="delta_from_original",
        changed_threshold_kw=0.01,
        threshold_candidates=[0.05, 0.20, 0.50],
    )

    assert selected == 0.50
    assert report["selected_threshold"] == 0.50
    assert report["selected_changed_recall"] == 1.0
    assert report["selected_changed_precision"] == 1.0
