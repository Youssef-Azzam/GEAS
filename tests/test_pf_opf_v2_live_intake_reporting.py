from __future__ import annotations

import json

from pathlib import Path

import pandas as pd

from implementation_root.surrogate.pf_opf_v2.live_intake import (
    allowed_areas_for_root,
    filter_labels_to_area_source_policy,
    write_cleaning_report,
)


def test_write_cleaning_report_skips_empty_class_plot(tmp_path) -> None:
    labels = pd.DataFrame(columns=["primary_class", "secondary_area_id", "graph_id"])
    nodes = pd.DataFrame()
    edges = pd.DataFrame()
    report = write_cleaning_report(
        labels,
        labels.copy(),
        nodes,
        edges,
        {
            "raw_label_rows": 0,
            "clean_label_rows": 0,
            "dropped_label_rows": 0,
            "clean_area_count": 0,
            "raw_class_distribution": {},
            "clean_class_distribution": {},
            "invalid_reason_counts": {},
        },
        tmp_path,
    )

    assert "class_distribution_plot_skipped_empty_primary_class_counts" in report["warnings"]
    assert (tmp_path / "clean_training_dataset_report.json").exists()
    payload = json.loads((tmp_path / "clean_training_dataset_report.json").read_text(encoding="utf-8"))
    assert payload["figures"] == []


def test_area_source_policy_matches_moved_data_lake_root_by_snapshot_name() -> None:
    policy = pd.DataFrame(
        [
            {
                "secondary_area_id": "area-a",
                "keep_root": r"A:\old\implementation_root\solver\snapshot=my_solver_root",
                "keep_root_name": "snapshot=my_solver_root",
            }
        ]
    )
    moved_root = Path(r"A:\new\data\digital_twin_outputs\v3\solver\snapshot=my_solver_root")

    assert allowed_areas_for_root(policy, moved_root) == {"area-a"}


def test_area_source_policy_returns_none_when_root_is_not_controlled_by_policy() -> None:
    policy = pd.DataFrame(
        [
            {
                "secondary_area_id": "area-a",
                "keep_root": r"A:\old\implementation_root\solver\snapshot=old_v2_root",
                "keep_root_name": "snapshot=old_v2_root",
            }
        ]
    )

    assert allowed_areas_for_root(policy, Path(r"A:\new\data\v3\solver\snapshot=new_v3_root")) is None


def test_area_source_filter_matches_source_root_by_snapshot_name() -> None:
    labels = pd.DataFrame(
        [
            {
                "secondary_area_id": "area-a",
                "source_root": r"A:\new\data\digital_twin_outputs\v3\solver\snapshot=my_solver_root",
                "graph_id": "g1",
            },
            {
                "secondary_area_id": "area-b",
                "source_root": r"A:\new\data\digital_twin_outputs\v3\solver\snapshot=other_root",
                "graph_id": "g2",
            },
        ]
    )
    policy = pd.DataFrame(
        [
            {
                "secondary_area_id": "area-a",
                "keep_root": r"A:\old\implementation_root\solver\snapshot=my_solver_root",
                "keep_root_name": "snapshot=my_solver_root",
            },
            {
                "secondary_area_id": "area-b",
                "keep_root": r"A:\old\implementation_root\solver\snapshot=different_root",
                "keep_root_name": "snapshot=different_root",
            },
        ]
    )

    filtered, report = filter_labels_to_area_source_policy(labels, policy)
    assert report["area_source_policy_applied"] is True
    assert filtered["graph_id"].tolist() == ["g1"]
