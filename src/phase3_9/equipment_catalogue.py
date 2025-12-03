"""Load and select Phase 3.9 equipment catalogue assumptions.

The default catalogues are conservative engineering assumptions for RNM-lite
candidate generation. They are not a claim about exact UKPN installed cable or
transformer assets unless a later source explicitly replaces them.

Derating factors applied to cable ampacity:
  max_i_ka_derated = max_i_ka * derating_soil * derating_depth * derating_grouping * derating_ambient

Voltage-drop pre-screen:
  dV_pu = (R*P + X*Q) / (V^2 * 1000)  must be <= voltage_drop_limit_pu
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any

import yaml

from src.phase3_9.config import Phase39Config
from src.phase3_9.voltage_taxonomy import (
    VOLTAGE_CLASS_LV,
    classify_voltage,
    validate_transformer_voltage_transition,
)


DEFAULT_SELECTION_POWER_FACTOR = 0.95

# Default derating factors (conservative UK buried cable assumptions)
# soil: standard British Standard 6346 grouping derating
# depth: 0.8m burial depth factor vs reference 0.5m
# grouping: single cable in duct
# ambient: 25°C ambient soil temperature
DEFAULT_DERATING_SOIL = 0.90
DEFAULT_DERATING_DEPTH = 0.94
DEFAULT_DERATING_GROUPING = 1.00
DEFAULT_DERATING_AMBIENT = 1.00


@dataclass(frozen=True)
class CableType:
    """Normalised cable catalogue row."""

    cable_type_id: str
    voltage_class: str
    vn_kv: float
    installation_type: str
    conductor_material: str
    cross_section_mm2: float
    r_ohm_per_km: float
    x_ohm_per_km: float
    c_nf_per_km: float | None
    max_i_ka: float
    allowed_loading_fraction: float
    derating_soil: float
    derating_depth: float
    derating_grouping: float
    derating_ambient: float
    source: str
    caveat: str

    @property
    def max_i_ka_derated(self) -> float:
        """Derated ampacity after applying all derating factors."""
        return (
            self.max_i_ka
            * self.derating_soil
            * self.derating_depth
            * self.derating_grouping
            * self.derating_ambient
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for YAML/parquet metadata."""
        d = self.__dict__.copy()
        d["max_i_ka_derated"] = self.max_i_ka_derated
        return d


@dataclass(frozen=True)
class TransformerType:
    """Normalised transformer catalogue row."""

    transformer_type_id: str
    sn_mva: float
    vn_hv_kv: float
    vn_lv_kv: float
    vk_percent: float
    vkr_percent: float
    pfe_kw: float
    i0_percent: float
    vector_group: str
    shift_degree: int
    tap_neutral: int
    tap_min: int
    tap_max: int
    tap_step_percent: float
    tap_pos: int
    rating_source: str
    notes: str
    source: str
    caveat: str

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for YAML/parquet metadata."""
        return self.__dict__.copy()


def load_cable_catalogue(path: str | Path, *, voltage_class: str | None = None) -> list[dict[str, Any]]:
    """Load and validate a cable catalogue YAML file."""

    raw = _read_yaml(path)
    records = raw.get("cables", []) or []
    cables = [_normalise_cable(record).as_dict() for record in records]
    if voltage_class:
        cables = [record for record in cables if record["voltage_class"].upper() == voltage_class.upper()]
    if not cables:
        raise ValueError(f"No cable catalogue entries found in {path}")
    return sorted(cables, key=lambda item: (item["vn_kv"], item["max_i_ka"], item["cross_section_mm2"]))


def load_transformer_catalogue(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a transformer catalogue YAML file."""

    raw = _read_yaml(path)
    records = raw.get("transformers", []) or []
    transformers = [_normalise_transformer(record).as_dict() for record in records]
    if not transformers:
        raise ValueError(f"No transformer catalogue entries found in {path}")
    return sorted(transformers, key=lambda item: (item["vn_hv_kv"], item["vn_lv_kv"], item["sn_mva"]))


def choose_lv_cable(
    required_current_ka: float,
    length_km: float,
    voltage_drop_limit: float,
    config: Phase39Config,
    *,
    p_kw: float | None = None,
    q_kvar: float | None = None,
    use_derated: bool = True,
) -> dict[str, Any]:
    """Choose the smallest LV cable satisfying derated thermal and voltage-drop constraints.

    Thermal sizing uses derated ampacity (derating_soil * derating_depth * ...).
    The P/Q voltage-drop check is used to flag cables where the segment drop
    exceeds the budget, but is NOT used to reject cables (feeder splitting
    is the correct fix, not refusing a cable). This prevents over-rejection of
    valid main feeder segments that carry high downstream load.

    Parameters
    ----------
    required_current_ka:
        Minimum required current in kA (at the sending end).
    length_km:
        Feeder section length in km.
    voltage_drop_limit:
        Design voltage drop limit in per unit (whole-feeder budget reference).
    p_kw, q_kvar:
        If supplied, used for voltage-drop flag annotation (not rejection).
    use_derated:
        If True (default), apply all cable derating factors to max_i_ka.
    """

    required_current = _non_negative(required_current_ka, "required_current_ka")
    length = _non_negative(length_km, "length_km")
    drop_limit = _positive(voltage_drop_limit, "voltage_drop_limit")
    cables = load_cable_catalogue(_catalogue_path(config, "uk_lv_cable_catalogue"), voltage_class=VOLTAGE_CLASS_LV)

    candidates = []
    for cable in cables:
        if classify_voltage(cable["vn_kv"]) != VOLTAGE_CLASS_LV:
            continue
        # Thermal check against derated ampacity (strict)
        effective_max_i = cable.get("max_i_ka_derated", cable["max_i_ka"]) if use_derated else cable["max_i_ka"]
        allowed_current = effective_max_i * cable["allowed_loading_fraction"]
        if allowed_current < required_current:
            continue
        # Compute voltage drop (informational, not rejection)
        if p_kw is not None and q_kvar is not None:
            drop_pu = estimate_voltage_drop_pu(
                float(p_kw),
                float(q_kvar),
                float(cable["r_ohm_per_km"]) * length,
                float(cable["x_ohm_per_km"]) * length,
                float(cable["vn_kv"]),
            )
        else:
            drop_pu = _estimate_drop_for_current(cable, required_current, length)
        drop_flag = drop_pu > drop_limit
        selected = cable.copy()
        selected["allowed_current_ka"] = allowed_current
        selected["estimated_voltage_drop_pu"] = drop_pu
        selected["voltage_drop_flag"] = drop_flag
        selected["selection_method"] = (
            "smallest_lv_cable_derated_thermal_flag_voltage_drop"
            if use_derated
            else "smallest_lv_cable_thermal_flag_voltage_drop"
        )
        selected["derating_applied"] = use_derated
        candidates.append(selected)

    if not candidates:
        raise ValueError(
            "No LV cable satisfies the derated thermal requirement. "
            "Feeder loading too high for catalogue. "
            "Increase catalogue coverage or split the feeder."
        )
    # Prefer cables with drop <= limit; if all exceed, use the best (lowest drop)
    below_limit = [c for c in candidates if not c["voltage_drop_flag"]]
    pool = below_limit if below_limit else candidates
    return sorted(pool, key=lambda item: (item["max_i_ka"], item["estimated_voltage_drop_pu"]))[0]


def choose_transformer(
    required_kva: float,
    available_onan_kva: float | Phase39Config | None = None,
    config: Phase39Config | None = None,
) -> dict[str, Any]:
    """Choose the smallest transformer meeting the required/available kVA.

    Tags the result with `rating_source` and `upsized` flags so callers
    can enforce rating discipline without silent upsizing.
    """

    if isinstance(available_onan_kva, Phase39Config) and config is None:
        config = available_onan_kva
        available_onan_kva = None
    if config is None:
        raise ValueError("config is required to choose a Phase 3.9 transformer")
    required = _non_negative(required_kva, "required_kva")
    if available_onan_kva is not None:
        required = max(required, _non_negative(available_onan_kva, "available_onan_kva"))
    required_mva = required / 1000.0
    transformers = load_transformer_catalogue(_catalogue_path(config, "transformer_catalogue"))
    candidates = [item for item in transformers if item["sn_mva"] >= required_mva]
    if not candidates:
        raise ValueError(
            "No transformer catalogue entry satisfies the required kVA. "
            "Add a larger explicitly-caveated transformer assumption before synthesis."
        )
    selected = sorted(candidates, key=lambda item: item["sn_mva"])[0].copy()
    selected["required_kva"] = required
    selected["available_onan_kva"] = available_onan_kva
    selected["upsized"] = bool(selected["sn_mva"] * 1000.0 > required * 1.10)
    selected["selection_method"] = "smallest_transformer_meeting_required_or_available_onan_kva"
    return selected


def compute_three_phase_current_ka(p_kw: float, q_kvar: float, vn_kv: float) -> float:
    """Compute three-phase current in kA from P/Q and line-line voltage."""

    vn = _positive(vn_kv, "vn_kv")
    apparent_mva = sqrt(float(p_kw) ** 2 + float(q_kvar) ** 2) / 1000.0
    return apparent_mva / (sqrt(3.0) * vn)


def estimate_voltage_drop_pu(
    p_kw: float,
    q_kvar: float,
    r_ohm: float,
    x_ohm: float,
    vn_kv: float,
) -> float:
    """Estimate three-phase voltage drop in per unit using a simple P/Q model."""

    vn = _positive(vn_kv, "vn_kv")
    drop = (float(r_ohm) * float(p_kw) + float(x_ohm) * float(q_kvar)) / (1000.0 * vn * vn)
    return max(0.0, drop)


def _normalise_cable(record: dict[str, Any]) -> CableType:
    cable_type_id = str(record.get("cable_type_id") or record.get("cable_id") or "").strip()
    if not cable_type_id:
        raise ValueError("Cable entry missing cable_type_id")
    voltage_class = str(record.get("voltage_class") or classify_voltage(record.get("vn_kv"))).upper()
    cable = CableType(
        cable_type_id=cable_type_id,
        voltage_class=voltage_class,
        vn_kv=_positive(record.get("vn_kv", record.get("nominal_voltage_kv")), "vn_kv"),
        installation_type=str(record.get("installation_type", "unknown")),
        conductor_material=str(record.get("conductor_material", "unknown")),
        cross_section_mm2=_positive(record.get("cross_section_mm2"), "cross_section_mm2"),
        r_ohm_per_km=_positive(record.get("r_ohm_per_km"), "r_ohm_per_km"),
        x_ohm_per_km=_non_negative(record.get("x_ohm_per_km"), "x_ohm_per_km"),
        c_nf_per_km=_optional_non_negative(record.get("c_nf_per_km")),
        max_i_ka=_positive(record.get("max_i_ka"), "max_i_ka"),
        allowed_loading_fraction=_positive(record.get("allowed_loading_fraction", 0.8), "allowed_loading_fraction"),
        derating_soil=_positive(record.get("derating_soil", DEFAULT_DERATING_SOIL), "derating_soil"),
        derating_depth=_positive(record.get("derating_depth", DEFAULT_DERATING_DEPTH), "derating_depth"),
        derating_grouping=_positive(record.get("derating_grouping", DEFAULT_DERATING_GROUPING), "derating_grouping"),
        derating_ambient=_positive(record.get("derating_ambient", DEFAULT_DERATING_AMBIENT), "derating_ambient"),
        source=str(record.get("source", "phase3_9_assumption")),
        caveat=str(record.get("caveat", "Conservative placeholder; replace with sourced DNO/equipment data.")),
    )
    if cable.allowed_loading_fraction > 1.0:
        raise ValueError(f"Cable {cable.cable_type_id} allowed_loading_fraction must be <= 1.0")
    return cable


def _normalise_transformer(record: dict[str, Any]) -> TransformerType:
    transformer_type_id = str(record.get("transformer_type_id") or record.get("transformer_id") or "").strip()
    if not transformer_type_id:
        raise ValueError("Transformer entry missing transformer_type_id")
    transformer = TransformerType(
        transformer_type_id=transformer_type_id,
        sn_mva=_positive(record.get("sn_mva"), "sn_mva"),
        vn_hv_kv=_positive(record.get("vn_hv_kv"), "vn_hv_kv"),
        vn_lv_kv=_positive(record.get("vn_lv_kv"), "vn_lv_kv"),
        vk_percent=_positive(record.get("vk_percent"), "vk_percent"),
        vkr_percent=_non_negative(record.get("vkr_percent"), "vkr_percent"),
        pfe_kw=_non_negative(record.get("pfe_kw", 0.0), "pfe_kw"),
        i0_percent=_non_negative(record.get("i0_percent", 0.0), "i0_percent"),
        vector_group=str(record.get("vector_group", "Dyn11")),
        shift_degree=int(record.get("shift_degree", 30)),
        tap_neutral=int(record.get("tap_neutral", 0)),
        tap_min=int(record.get("tap_min", -2)),
        tap_max=int(record.get("tap_max", 2)),
        tap_step_percent=float(record.get("tap_step_percent", 2.5)),
        tap_pos=int(record.get("tap_pos", 0)),
        rating_source=str(record.get("rating_source", "engineering_estimate")),
        notes=str(record.get("notes", "")),
        source=str(record.get("source", "phase3_9_assumption")),
        caveat=str(record.get("caveat", "Conservative placeholder; replace with sourced transformer data.")),
    )
    if not validate_transformer_voltage_transition(transformer.vn_hv_kv, transformer.vn_lv_kv):
        raise ValueError(f"Transformer {transformer.transformer_type_id} does not represent a voltage transition")
    return transformer


def _estimate_drop_for_current(cable: dict[str, Any], current_ka: float, length_km: float) -> float:
    vn_kv = float(cable["vn_kv"])
    apparent_kva = sqrt(3.0) * vn_kv * current_ka * 1000.0
    p_kw = apparent_kva * DEFAULT_SELECTION_POWER_FACTOR
    q_kvar = apparent_kva * sqrt(max(0.0, 1.0 - DEFAULT_SELECTION_POWER_FACTOR**2))
    return estimate_voltage_drop_pu(
        p_kw,
        q_kvar,
        float(cable["r_ohm_per_km"]) * length_km,
        float(cable["x_ohm_per_km"]) * length_km,
        vn_kv,
    )


def _catalogue_path(config: Phase39Config, key: str) -> Path:
    try:
        return config.equipment_catalogues[key].path
    except KeyError as exc:
        raise KeyError(f"Missing equipment catalogue config key: {key}") from exc


def _read_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    data = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Catalogue YAML must contain a mapping: {resolved}")
    return data


def _positive(value: Any, name: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed!r}")
    return parsed


def _non_negative(value: Any, name: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise ValueError(f"{name} must be nonnegative, got {parsed!r}")
    return parsed


def _optional_non_negative(value: Any) -> float | None:
    if value is None:
        return None
    return _non_negative(value, "c_nf_per_km")
