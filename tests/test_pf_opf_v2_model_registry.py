from __future__ import annotations

import inspect

from implementation_root.surrogate.pf_opf_v2 import training
from implementation_root.surrogate.pf_opf_v2.models import architecture_names, architecture_registry


def test_architecture_registry_contains_expected_models() -> None:
    names = set(architecture_names())
    assert "GraphMLPBaseline" in names
    assert "EdgeMPNN_MultiTask" in names
    assert "GINE_MultiTask" in names
    assert "GraphSAGE_MultiTask" in names
    assert "PNA_MultiTask_PFNet" in names
    assert "GraphGPS_PFNet_Fallback" in names


def test_8gb_registry_excludes_heavy_models() -> None:
    safe = set(architecture_names(recommended_8gb_only=True))
    assert {"GraphMLPBaseline", "EdgeMPNN_MultiTask", "GINE_MultiTask", "GraphSAGE_MultiTask"}.issubset(safe)
    assert "PNA_MultiTask_PFNet" not in safe
    assert "GraphGPS_PFNet_Fallback" not in safe
    for row in architecture_registry():
        assert row["memory_tier"] in {"low", "medium", "high", "very_high"}


def test_training_functions_accept_explicit_architecture_list_and_eval_batch_size() -> None:
    in_memory_sig = inspect.signature(training.train_pyg_architectures)
    disk_sig = inspect.signature(training.train_pyg_architectures_from_disk)
    for sig in (in_memory_sig, disk_sig):
        assert "architecture_names" in sig.parameters
        assert "eval_batch_size" in sig.parameters
        assert "num_workers" in sig.parameters
        assert "pin_memory" in sig.parameters


def test_unknown_architecture_is_reported_as_skip() -> None:
    skipped: list[dict[str, str]] = []
    selected = training._filtered_factories(
        {"GraphMLPBaseline": lambda: object()},
        ["GraphMLPBaseline", "DefinitelyMissingModel"],
        skipped,
    )
    assert list(selected) == ["GraphMLPBaseline"]
    assert any(item["section"] == "pyg_DefinitelyMissingModel" for item in skipped)
