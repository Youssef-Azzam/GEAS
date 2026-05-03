from __future__ import annotations

import pytest

from src.phase3_9.schemas import ElectricalEdge
from src.phase3_9.topology_qa import (
    assert_voltage_rule_for_edge,
    validate_voltage_rule_for_edge,
)
from src.phase3_9.voltage_taxonomy import (
    classify_voltage,
    validate_line_voltage,
    validate_transformer_voltage_transition,
)


def test_voltage_rule_rejects_mv_lv_line_connections() -> None:
    edge = ElectricalEdge(
        electrical_edge_id="bad-mv-lv-line",
        from_electrical_node_id="mv-bus",
        to_electrical_node_id="lv-bus",
        edge_kind="line",
        from_nominal_voltage_kv=11.0,
        to_nominal_voltage_kv=0.4,
        length_m=50.0,
        source_class="phase3_9_generated",
        route_truth_status="synthetic_not_observed_ukpn_cable",
    )

    result = validate_voltage_rule_for_edge(edge)
    assert result.status == "fail"
    with pytest.raises(ValueError):
        assert_voltage_rule_for_edge(edge)
    assert not validate_line_voltage(11.0, 0.4)


def test_voltage_rule_allows_lv_lv_line_connections() -> None:
    edge = ElectricalEdge(
        electrical_edge_id="good-lv-lv-line",
        from_electrical_node_id="lv-bus-a",
        to_electrical_node_id="lv-bus-b",
        edge_kind="line",
        from_nominal_voltage_kv=0.4,
        to_nominal_voltage_kv=0.4,
        length_m=50.0,
        source_class="phase3_9_generated",
        route_truth_status="synthetic_not_observed_ukpn_cable",
    )

    assert validate_voltage_rule_for_edge(edge).status == "pass"
    assert validate_line_voltage(0.4, 0.4)
    assert_voltage_rule_for_edge(edge)


def test_voltage_rule_allows_transformer_voltage_transition() -> None:
    edge = ElectricalEdge(
        electrical_edge_id="good-mv-lv-transformer",
        from_electrical_node_id="mv-bus",
        to_electrical_node_id="lv-bus",
        edge_kind="transformer",
        from_nominal_voltage_kv=11.0,
        to_nominal_voltage_kv=0.4,
        length_m=None,
        source_class="ukpn_observed_transformer_or_catalogue_candidate",
        route_truth_status="transformer_transition",
    )

    assert validate_voltage_rule_for_edge(edge).status == "pass"
    assert validate_transformer_voltage_transition(11.0, 0.4)
    assert_voltage_rule_for_edge(edge)


def test_voltage_taxonomy_classifies_phase3_9_nominal_levels() -> None:
    assert classify_voltage(0.4) == "LV"
    assert classify_voltage(6.6) == "MV"
    assert classify_voltage(11.0) == "MV"
    assert classify_voltage(33.0) == "HV"
    assert classify_voltage(132.0) == "EHV"
