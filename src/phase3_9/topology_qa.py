"""Topology QA helpers and hard voltage-rule enforcement for Phase 3.9.

Extended QA fields added in Phase 3.9 repair (defect D11):
- admd_model_pass: True if demands use ADMD diversification (load_model_version present)
- residual_load_distributed_pass: True if no demand points at exact secondary_site xy
- cable_derating_pass: True if edges carry derated max_i_ka (derating_applied flag)
- voltage_drop_prescreen_pass: True if no lv_cable review reason contains 'voltage_drop'
- transformer_upsized_count: count of transformers selected with upsized=True
- phase_imbalance_caveat: always True (flag only, 3ph symmetric model used)
"""

from __future__ import annotations



from src.phase3_9.schemas import ElectricalEdge, TopologyQAResult
from src.phase3_9.voltage_taxonomy import (
    LINE_EDGE_KINDS,
    SWITCH_EDGE_KINDS,
    TRANSFORMER_EDGE_KINDS,
    validate_line_voltage,
    validate_switch_voltage,
    validate_transformer_voltage_transition,
)


ADMD_MODEL_VERSION_PREFIX = "phase3_9_1_admd"
V_MIN_DESIGN_PU = 0.95       # design intent, not hard gate
V_MIN_HARD_PU = 0.94         # hard engineering rule
V_MAX_HARD_PU = 1.10
V_DROP_DESIGN_LIMIT_PU = 0.08


def is_line_voltage_compatible(
    from_nominal_voltage_kv: float,
    to_nominal_voltage_kv: float,
    *,
    tolerance_kv: float = 1e-6,
) -> bool:
    """Return true when a line connects buses with the same nominal voltage."""

    return validate_line_voltage(
        from_nominal_voltage_kv,
        to_nominal_voltage_kv,
        tolerance_kv=tolerance_kv,
    )


def validate_voltage_rule_for_edge(edge: ElectricalEdge) -> TopologyQAResult:
    """Validate that an electrical edge obeys Phase 3.9 voltage rules."""

    edge_kind = edge.edge_kind.lower()
    if edge_kind in TRANSFORMER_EDGE_KINDS:
        if not validate_transformer_voltage_transition(
            edge.from_nominal_voltage_kv,
            edge.to_nominal_voltage_kv,
        ):
            return TopologyQAResult(
                check_id="voltage_rule_invalid_transformer_transition",
                check_name="Transformer voltage transition",
                status="fail",
                severity="error",
                message="Transformer edges must represent a voltage transition from higher to lower nominal voltage.",
                affected_count=1,
            )
        return TopologyQAResult(
            check_id="voltage_rule_transformer_transition",
            check_name="Transformer voltage transition",
            status="pass",
            severity="info",
            message="Voltage transition is represented by a transformer edge.",
        )

    if edge_kind in LINE_EDGE_KINDS and not is_line_voltage_compatible(
        edge.from_nominal_voltage_kv,
        edge.to_nominal_voltage_kv,
    ):
        return TopologyQAResult(
            check_id="voltage_rule_no_mixed_voltage_lines",
            check_name="No mixed-voltage pandapower lines",
            status="fail",
            severity="error",
            message=(
                "Line-like electrical edges must connect buses at the same nominal "
                "voltage. Use a transformer for MV/LV transitions."
            ),
            affected_count=1,
        )

    if edge_kind in SWITCH_EDGE_KINDS and not validate_switch_voltage(
        edge.from_nominal_voltage_kv,
        edge.to_nominal_voltage_kv,
    ):
        return TopologyQAResult(
            check_id="voltage_rule_switch_same_voltage",
            check_name="Switch same-voltage rule",
            status="fail",
            severity="warning",
            message="Switch-like electrical edges should normally connect buses at the same nominal voltage.",
            affected_count=1,
        )

    return TopologyQAResult(
        check_id="voltage_rule_same_voltage_line",
        check_name="Same-voltage line",
        status="pass",
        severity="info",
        message="Line-like electrical edge connects buses at the same nominal voltage.",
    )


def assert_voltage_rule_for_edge(edge: ElectricalEdge) -> None:
    """Raise ValueError if an electrical edge violates Phase 3.9 voltage rules."""

    result = validate_voltage_rule_for_edge(edge)
    if result.status != "pass":
        raise ValueError(result.message)


def validate_pandapower_net_voltage_rules(net: object) -> list[dict[str, object]]:
    """Return hard-rule issues found in a pandapower network."""

    issues: list[dict[str, object]] = []
    if hasattr(net, "line"):
        for idx, line in net.line.iterrows():
            from_vn = float(net.bus.loc[line.from_bus, "vn_kv"])
            to_vn = float(net.bus.loc[line.to_bus, "vn_kv"])
            if not validate_line_voltage(from_vn, to_vn):
                issues.append(
                    _net_issue(
                        "pandapower_line_mixed_voltage",
                        "line",
                        line.get("electrical_edge_id", line.get("name", idx)),
                        line.get("source_class", ""),
                        _voltage_layer(from_vn, to_vn),
                    )
                )
            if float(line.length_km) <= 0:
                issues.append(
                    _net_issue(
                        "pandapower_line_nonpositive_length",
                        "line",
                        line.get("electrical_edge_id", line.get("name", idx)),
                        line.get("source_class", ""),
                        _voltage_layer(from_vn, to_vn),
                    )
                )
            if float(line.max_i_ka) <= 0:
                issues.append(
                    _net_issue(
                        "pandapower_line_nonpositive_max_i_ka",
                        "line",
                        line.get("electrical_edge_id", line.get("name", idx)),
                        line.get("source_class", ""),
                        _voltage_layer(from_vn, to_vn),
                    )
                )

    if hasattr(net, "trafo"):
        for idx, trafo in net.trafo.iterrows():
            hv_vn = float(net.bus.loc[trafo.hv_bus, "vn_kv"])
            lv_vn = float(net.bus.loc[trafo.lv_bus, "vn_kv"])
            if not validate_transformer_voltage_transition(hv_vn, lv_vn):
                issues.append(
                    _net_issue(
                        "pandapower_trafo_invalid_voltage_transition",
                        "transformer",
                        trafo.get("electrical_edge_id", trafo.get("name", idx)),
                        trafo.get("source_class", ""),
                        _voltage_layer(hv_vn, lv_vn),
                    )
                )
            if float(trafo.sn_mva) <= 0:
                issues.append(
                    _net_issue(
                        "pandapower_trafo_nonpositive_sn_mva",
                        "transformer",
                        trafo.get("electrical_edge_id", trafo.get("name", idx)),
                        trafo.get("source_class", ""),
                        _voltage_layer(hv_vn, lv_vn),
                    )
                )
    return issues


def candidate_is_phase4_consumable(qa_pass: bool) -> bool:
    """Return whether Phase 4 is allowed to consume a topology candidate."""

    return bool(qa_pass)


def _net_issue(
    reason: str,
    element_type: str,
    element_id: object,
    source_class: object,
    voltage_layer: str,
) -> dict[str, object]:
    return {
        "reason": reason,
        "element_type": element_type,
        "element_id": str(element_id),
        "source_class": str(source_class),
        "voltage_layer": voltage_layer,
    }


def _voltage_layer(from_vn_kv: float, to_vn_kv: float) -> str:
    if from_vn_kv < 1.0 and to_vn_kv < 1.0:
        return "LV"
    if from_vn_kv >= 1.0 and to_vn_kv >= 1.0:
        return "MV_or_above"
    return "MV/LV"
