from __future__ import annotations

from src.phase3_9.schemas import (
    REQUIRED_EDGE_PROVENANCE_FIELDS,
    SCHEMA_FIELD_SETS,
    SCHEMA_CLASSES,
    SNAPSHOT_OUTPUT_CONTRACT,
)


def test_phase3_9_schema_constants_exist() -> None:
    expected = {
        "SecondaryAreaContainer",
        "LVDemandPoint",
        "RoadGraphNode",
        "RoadGraphEdge",
        "FeederCluster",
        "ElectricalNode",
        "ElectricalEdge",
        "TopologyCandidate",
        "TopologyQAResult",
    }

    assert expected.issubset(SCHEMA_CLASSES)
    assert "source_class" in SCHEMA_FIELD_SETS["ElectricalEdge"]
    assert "route_truth_status" in SCHEMA_FIELD_SETS["ElectricalEdge"]
    assert REQUIRED_EDGE_PROVENANCE_FIELDS == ("source_class", "route_truth_status")
    assert "metadata.json" in SNAPSHOT_OUTPUT_CONTRACT
