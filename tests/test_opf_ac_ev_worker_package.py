from __future__ import annotations

import pandas as pd

from scripts.build_kaggle_opf_ac_ev_label_package import build_worker_units
from scripts.run_opf_ac_ev_kaggle_worker import split_pipe_list


def test_worker_units_assign_each_source_zip_once_and_balance_paths():
    inventory = pd.DataFrame(
        {
            "worker_id": ["eb48on001", "eb48on002", "eb48on003"],
            "source_zip_hf_path": [
                "prefix/eb48on001/a.zip",
                "prefix/eb48on002/b.zip",
                "prefix/eb48on003/c.zip",
            ],
            "source_zip_name": ["a.zip", "b.zip", "c.zip"],
            "hf_size_mb": [300.0, 200.0, 100.0],
        }
    )

    units = build_worker_units(inventory, worker_count=2)
    assigned = []
    for unit in units:
        assigned.extend(split_pipe_list(unit["source_zip_paths"]))

    assert sorted(assigned) == sorted(inventory["source_zip_hf_path"].tolist())
    assert len(assigned) == len(set(assigned))


def test_split_pipe_list_ignores_empty_segments_and_preserves_hf_paths():
    value = "a/b.zip||c/d.zip| "

    assert split_pipe_list(value) == ["a/b.zip", "c/d.zip"]
