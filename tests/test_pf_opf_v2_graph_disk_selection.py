from __future__ import annotations

import pandas as pd

from implementation_root.surrogate.pf_opf_v2.graph_disk import _class_balanced_graph_selection


def test_class_balanced_graph_selection_does_not_take_first_safe_heavy_slice(tmp_path) -> None:
    root = tmp_path / "snapshot=test"
    root.mkdir()
    labels = pd.DataFrame(
        [{"graph_id": f"safe-{idx}", "primary_class": "SAFE", "secondary_area_id": f"a{idx}", "label_valid_for_gnn": True} for idx in range(100)]
        + [{"graph_id": f"near-{idx}", "primary_class": "NEAR", "secondary_area_id": f"n{idx}", "label_valid_for_gnn": True} for idx in range(10)]
        + [{"graph_id": f"viol-{idx}", "primary_class": "VIOLATION", "secondary_area_id": f"v{idx}", "label_valid_for_gnn": True} for idx in range(10)]
    )
    labels.to_parquet(root / "labels.parquet", index=False)

    selected_by_root, report = _class_balanced_graph_selection([str(root)], max_graphs=30)

    assert str(root) in selected_by_root
    assert report["selected_class_counts"]["SAFE"] == 10
    assert report["selected_class_counts"]["NEAR"] == 10
    assert report["selected_class_counts"]["VIOLATION"] == 10
