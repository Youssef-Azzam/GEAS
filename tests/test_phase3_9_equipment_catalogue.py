from __future__ import annotations

import math

import pytest

from src.phase3_9.config import load_phase39_config
from src.phase3_9.equipment_catalogue import (
    choose_lv_cable,
    choose_transformer,
    compute_three_phase_current_ka,
    estimate_voltage_drop_pu,
    load_cable_catalogue,
    load_transformer_catalogue,
)


def test_default_cable_catalogues_are_positive_and_caveated() -> None:
    config = load_phase39_config()
    lv_cables = load_cable_catalogue(config.equipment_catalogues["uk_lv_cable_catalogue"].path)
    mv_cables = load_cable_catalogue(config.equipment_catalogues["uk_mv_cable_catalogue"].path)

    for cable in lv_cables + mv_cables:
        assert cable["cable_type_id"]
        assert cable["voltage_class"] in {"LV", "MV"}
        assert cable["max_i_ka"] > 0
        assert cable["allowed_loading_fraction"] > 0
        assert cable["source"]
        assert "assumption" in cable["source"]
        assert cable["caveat"]


def test_choose_lv_cable_respects_loading_margin_and_voltage_drop() -> None:
    config = load_phase39_config()
    required_current_ka = 0.18
    cable = choose_lv_cable(
        required_current_ka=required_current_ka,
        length_km=0.05,
        voltage_drop_limit=0.08,
        config=config,
    )

    assert cable["voltage_class"] == "LV"
    assert cable["max_i_ka"] >= required_current_ka / cable["allowed_loading_fraction"]
    assert cable["estimated_voltage_drop_pu"] <= 0.08


def test_choose_transformer_returns_voltage_transition_candidate() -> None:
    config = load_phase39_config()
    transformer = choose_transformer(required_kva=750.0, available_onan_kva=None, config=config)

    assert transformer["transformer_type_id"]
    assert transformer["sn_mva"] >= 0.75
    assert transformer["vn_hv_kv"] > transformer["vn_lv_kv"]
    assert transformer["source"]
    assert transformer["caveat"]


def test_transformer_catalogue_loads_required_fields() -> None:
    config = load_phase39_config()
    transformers = load_transformer_catalogue(config.equipment_catalogues["transformer_catalogue"].path)

    assert transformers
    for transformer in transformers:
        assert transformer["transformer_type_id"]
        assert transformer["sn_mva"] > 0
        assert transformer["vk_percent"] > 0
        assert transformer["vkr_percent"] >= 0
        assert transformer["pfe_kw"] >= 0
        assert transformer["i0_percent"] >= 0


def test_three_phase_current_and_voltage_drop_are_calculated() -> None:
    current = compute_three_phase_current_ka(p_kw=100.0, q_kvar=0.0, vn_kv=0.4)
    assert current == pytest.approx(0.144337, rel=1e-4)

    drop = estimate_voltage_drop_pu(
        p_kw=100.0,
        q_kvar=50.0,
        r_ohm=0.05,
        x_ohm=0.02,
        vn_kv=0.4,
    )
    assert drop > 0
    assert math.isfinite(drop)
