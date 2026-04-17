"""SimBench canonicalization."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from src.canonical.common import (
    CanonicalWriter,
    ForeignKeySpec,
    TableResult,
    TableSpec,
    coerce_bool,
    coerce_numeric,
    ensure_columns,
)
from src.config import Config

SIMBENCH_TIME_FORMAT = "%d.%m.%Y %H:%M"


def write_simbench_tables(config: Config, writer: CanonicalWriter) -> List[TableResult]:
    root = Path(config.raw_lake_path) / "simbench" / "1-complete_data-mixed-all"

    substation_spec = TableSpec(
        name="sb_substation",
        family="simbench",
        description="Canonical SimBench substations.",
        primary_keys=["substation_id"],
    )
    coordinates_spec = TableSpec(
        name="sb_coordinates",
        family="simbench",
        description="Canonical SimBench coordinate reference points.",
        primary_keys=["coord_id"],
    )
    node_spec = TableSpec(
        name="sb_node",
        family="simbench",
        description="Canonical SimBench nodes/buses.",
        primary_keys=["node_id"],
        foreign_keys=[
            ForeignKeySpec("substation_id", "sb_substation", "substation_id"),
            ForeignKeySpec("coord_id", "sb_coordinates", "coord_id"),
        ],
    )
    line_type_spec = TableSpec(
        name="sb_line_type",
        family="simbench",
        description="Canonical SimBench line type lookup.",
        primary_keys=["line_type_id"],
    )
    line_spec = TableSpec(
        name="sb_line",
        family="simbench",
        description="Canonical SimBench lines.",
        primary_keys=["line_id"],
        foreign_keys=[
            ForeignKeySpec("node_a_id", "sb_node", "node_id"),
            ForeignKeySpec("node_b_id", "sb_node", "node_id"),
            ForeignKeySpec("line_type_id", "sb_line_type", "line_type_id"),
        ],
    )
    transformer_type_spec = TableSpec(
        name="sb_transformer_type",
        family="simbench",
        description="Canonical SimBench transformer type lookup.",
        primary_keys=["transformer_type_id"],
    )
    transformer_spec = TableSpec(
        name="sb_transformer",
        family="simbench",
        description="Canonical SimBench transformers.",
        primary_keys=["transformer_id"],
        foreign_keys=[
            ForeignKeySpec("node_hv_id", "sb_node", "node_id"),
            ForeignKeySpec("node_lv_id", "sb_node", "node_id"),
            ForeignKeySpec("transformer_type_id", "sb_transformer_type", "transformer_type_id"),
            ForeignKeySpec("substation_id", "sb_substation", "substation_id"),
        ],
    )
    load_spec = TableSpec(
        name="sb_load",
        family="simbench",
        description="Canonical SimBench loads.",
        primary_keys=["load_id"],
        foreign_keys=[
            ForeignKeySpec("node_id", "sb_node", "node_id"),
        ],
    )
    power_plant_spec = TableSpec(
        name="sb_power_plant",
        family="simbench",
        description="Canonical SimBench power plants.",
        primary_keys=["power_plant_id"],
        foreign_keys=[ForeignKeySpec("node_id", "sb_node", "node_id")],
    )
    res_spec = TableSpec(
        name="sb_res",
        family="simbench",
        description="Canonical SimBench renewable energy sources.",
        primary_keys=["res_id"],
        foreign_keys=[ForeignKeySpec("node_id", "sb_node", "node_id")],
    )
    measurement_spec = TableSpec(
        name="sb_measurement",
        family="simbench",
        description="Canonical SimBench measurement points.",
        primary_keys=["measurement_id"],
    )
    external_net_spec = TableSpec(
        name="sb_external_net",
        family="simbench",
        description="Canonical SimBench external network injections.",
        primary_keys=["external_net_id"],
        foreign_keys=[ForeignKeySpec("node_id", "sb_node", "node_id")],
    )
    load_profile_spec = TableSpec(
        name="sb_load_profile",
        family="simbench",
        description="Canonical SimBench load profile registry.",
        primary_keys=["profile_id"],
    )
    load_profile_value_spec = TableSpec(
        name="sb_load_profile_value",
        family="simbench",
        description="Canonical SimBench load profile values with active and reactive components.",
        primary_keys=["profile_id", "ts"],
        foreign_keys=[ForeignKeySpec("profile_id", "sb_load_profile", "profile_id")],
        time_columns=["ts"],
    )
    powerplant_profile_spec = TableSpec(
        name="sb_powerplant_profile",
        family="simbench",
        description="Canonical SimBench power plant profile registry.",
        primary_keys=["profile_id"],
    )
    powerplant_profile_value_spec = TableSpec(
        name="sb_powerplant_profile_value",
        family="simbench",
        description="Canonical SimBench power plant profile values.",
        primary_keys=["profile_id", "ts"],
        foreign_keys=[ForeignKeySpec("profile_id", "sb_powerplant_profile", "profile_id")],
        time_columns=["ts"],
    )
    res_profile_spec = TableSpec(
        name="sb_res_profile",
        family="simbench",
        description="Canonical SimBench renewable profile registry.",
        primary_keys=["profile_id"],
    )
    res_profile_value_spec = TableSpec(
        name="sb_res_profile_value",
        family="simbench",
        description="Canonical SimBench renewable profile values.",
        primary_keys=["profile_id", "ts"],
        foreign_keys=[ForeignKeySpec("profile_id", "sb_res_profile", "profile_id")],
        time_columns=["ts"],
    )

    writer.write_table(
        substation_spec,
        ensure_columns(
            _read_csv(root / "Substation.csv").rename(
                columns={
                    "id": "substation_id",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="Substation.csv"),
            ["substation_id", "subnet", "volt_lvl", "raw_source_file"],
        ),
    )

    writer.write_table(
        coordinates_spec,
        ensure_columns(
            _read_csv(root / "Coordinates.csv").rename(
                columns={
                    "id": "coord_id",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="Coordinates.csv"),
            ["coord_id", "x", "y", "subnet", "volt_lvl", "raw_source_file"],
        ),
    )

    writer.write_table(
        node_spec,
        ensure_columns(
            _read_csv(root / "Node.csv").rename(
                columns={
                    "id": "node_id",
                    "type": "node_type",
                    "vmSetp": "vm_setp",
                    "vaSetp": "va_setp",
                    "vmR": "vm_r",
                    "vmMin": "vm_min",
                    "vmMax": "vm_max",
                    "substation": "substation_id",
                    "coordID": "coord_id",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="Node.csv"),
            [
                "node_id",
                "node_type",
                "vm_setp",
                "va_setp",
                "vm_r",
                "vm_min",
                "vm_max",
                "substation_id",
                "coord_id",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        line_type_spec,
        ensure_columns(
            _read_csv(root / "LineType.csv").rename(
                columns={
                    "id": "line_type_id",
                    "r": "r_ohm_per_km_or_pu",
                    "x": "x_ohm_per_km_or_pu",
                    "b": "b_nf_per_km_or_pu",
                    "iMax": "i_max_ka_or_a",
                    "type": "line_category",
                }
            ).assign(raw_source_file="LineType.csv"),
            [
                "line_type_id",
                "r_ohm_per_km_or_pu",
                "x_ohm_per_km_or_pu",
                "b_nf_per_km_or_pu",
                "i_max_ka_or_a",
                "line_category",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        line_spec,
        ensure_columns(
            _read_csv(root / "Line.csv").rename(
                columns={
                    "id": "line_id",
                    "nodeA": "node_a_id",
                    "nodeB": "node_b_id",
                    "type": "line_type_id",
                    "length": "length_km",
                    "loadingMax": "loading_max_pct",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="Line.csv"),
            [
                "line_id",
                "node_a_id",
                "node_b_id",
                "line_type_id",
                "length_km",
                "loading_max_pct",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    transformer_types = _read_csv(root / "TransformerType.csv").rename(
        columns={
            "id": "transformer_type_id",
            "sR": "s_r_mva",
            "vmHV": "vm_hv_kv",
            "vmLV": "vm_lv_kv",
            "va0": "va0_deg",
            "vmImp": "vm_imp_pct",
            "pCu": "p_cu_kw_or_mw",
            "pFe": "p_fe_kw_or_mw",
            "iNoLoad": "i_no_load_pct",
            "tapable": "tapable",
            "tapside": "tap_side",
            "dVm": "d_vm_pct",
            "dVa": "d_va_deg",
            "tapNeutr": "tap_neutr",
            "tapMin": "tap_min",
            "tapMax": "tap_max",
        }
    )
    transformer_types["tapable"] = coerce_bool(transformer_types["tapable"])
    transformer_types["raw_source_file"] = "TransformerType.csv"
    writer.write_table(
        transformer_type_spec,
        ensure_columns(
            transformer_types,
            [
                "transformer_type_id",
                "s_r_mva",
                "vm_hv_kv",
                "vm_lv_kv",
                "va0_deg",
                "vm_imp_pct",
                "p_cu_kw_or_mw",
                "p_fe_kw_or_mw",
                "i_no_load_pct",
                "tapable",
                "tap_side",
                "d_vm_pct",
                "d_va_deg",
                "tap_neutr",
                "tap_min",
                "tap_max",
                "raw_source_file",
            ],
        ),
    )

    transformers = _read_csv(root / "Transformer.csv").rename(
        columns={
            "id": "transformer_id",
            "nodeHV": "node_hv_id",
            "nodeLV": "node_lv_id",
            "type": "transformer_type_id",
            "tappos": "tap_pos",
            "autoTap": "auto_tap",
            "autoTapSide": "auto_tap_side",
            "loadingMax": "loading_max_pct",
            "substation": "substation_id",
            "voltLvl": "volt_lvl",
        }
    )
    transformers["auto_tap"] = coerce_bool(transformers["auto_tap"])
    transformers["raw_source_file"] = "Transformer.csv"
    writer.write_table(
        transformer_spec,
        ensure_columns(
            transformers,
            [
                "transformer_id",
                "node_hv_id",
                "node_lv_id",
                "transformer_type_id",
                "tap_pos",
                "auto_tap",
                "auto_tap_side",
                "loading_max_pct",
                "substation_id",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        load_spec,
        ensure_columns(
            _read_csv(root / "Load.csv").rename(
                columns={
                    "id": "load_id",
                    "node": "node_id",
                    "profile": "profile_id",
                    "pLoad": "p_load_mw",
                    "qLoad": "q_load_mvar",
                    "sR": "s_r_mva",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="Load.csv"),
            [
                "load_id",
                "node_id",
                "profile_id",
                "p_load_mw",
                "q_load_mvar",
                "s_r_mva",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        power_plant_spec,
        ensure_columns(
            _read_csv(root / "PowerPlant.csv").rename(
                columns={
                    "id": "power_plant_id",
                    "node": "node_id",
                    "type": "plant_type",
                    "profile": "profile_id",
                    "pPP": "p_pp_mw",
                    "qPP": "q_pp_mvar",
                    "sR": "s_r_mva",
                    "pMin": "p_min_mw",
                    "pMax": "p_max_mw",
                    "qMin": "q_min_mvar",
                    "qMax": "q_max_mvar",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="PowerPlant.csv"),
            [
                "power_plant_id",
                "node_id",
                "plant_type",
                "profile_id",
                "calc_type",
                "dspf",
                "p_pp_mw",
                "q_pp_mvar",
                "s_r_mva",
                "p_min_mw",
                "p_max_mw",
                "q_min_mvar",
                "q_max_mvar",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        res_spec,
        ensure_columns(
            _read_csv(root / "RES.csv").rename(
                columns={
                    "id": "res_id",
                    "node": "node_id",
                    "type": "res_type",
                    "profile": "profile_id",
                    "pRES": "p_res_mw",
                    "qRES": "q_res_mvar",
                    "sR": "s_r_mva",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="RES.csv"),
            [
                "res_id",
                "node_id",
                "res_type",
                "profile_id",
                "calc_type",
                "p_res_mw",
                "q_res_mvar",
                "s_r_mva",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        measurement_spec,
        ensure_columns(
            _read_csv(root / "Measurement.csv").rename(
                columns={
                    "id": "measurement_id",
                    "element1": "element_1",
                    "element2": "element_2",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="Measurement.csv"),
            [
                "measurement_id",
                "element_1",
                "element_2",
                "variable",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    writer.write_table(
        external_net_spec,
        ensure_columns(
            _read_csv(root / "ExternalNet.csv").rename(
                columns={
                    "id": "external_net_id",
                    "node": "node_id",
                    "calc_type": "calc_type",
                    "dspf": "dspf",
                    "pExtNet": "p_ext_net_mw",
                    "qExtNet": "q_ext_net_mvar",
                    "pWardShunt": "p_ward_shunt_mw",
                    "qWardShunt": "q_ward_shunt_mvar",
                    "rXWard": "rx_ward",
                    "xXward": "x_xward",
                    "vmXward": "vm_xward",
                    "voltLvl": "volt_lvl",
                }
            ).assign(raw_source_file="ExternalNet.csv"),
            [
                "external_net_id",
                "node_id",
                "calc_type",
                "dspf",
                "p_ext_net_mw",
                "q_ext_net_mvar",
                "p_ward_shunt_mw",
                "q_ward_shunt_mvar",
                "rx_ward",
                "x_xward",
                "vm_xward",
                "subnet",
                "volt_lvl",
                "raw_source_file",
            ],
        ),
    )

    load_profile_raw = _read_csv(root / "LoadProfile.csv")
    load_profile_time = pd.to_datetime(load_profile_raw["time"], format=SIMBENCH_TIME_FORMAT, utc=True, errors="coerce")
    load_profile_bases = sorted(
        {
            column.rsplit("_", 1)[0]
            for column in load_profile_raw.columns
            if column != "time" and (column.endswith("_pload") or column.endswith("_qload"))
        }
    )
    writer.write_table(
        load_profile_spec,
        pd.DataFrame(
            {
                "profile_id": load_profile_bases,
                "profile_class": ["paired_pq"] * len(load_profile_bases),
                "raw_source_file": ["LoadProfile.csv"] * len(load_profile_bases),
                "notes": ["Derived from *_pload/*_qload columns"] * len(load_profile_bases),
            }
        ),
    )
    load_profile_rows = []
    for base_id in load_profile_bases:
        load_profile_rows.append(
            pd.DataFrame(
                {
                    "profile_id": base_id,
                    "ts": load_profile_time,
                    "p_value_pu": coerce_numeric(load_profile_raw.get(f"{base_id}_pload")),
                    "q_value_pu": coerce_numeric(load_profile_raw.get(f"{base_id}_qload")),
                    "raw_source_file": "LoadProfile.csv",
                }
            )
        )
    writer.write_table(
        load_profile_value_spec,
        pd.concat(load_profile_rows, ignore_index=True) if load_profile_rows else pd.DataFrame(
            columns=["profile_id", "ts", "p_value_pu", "q_value_pu", "raw_source_file"]
        ),
    )

    power_profile_raw = _read_csv(root / "PowerPlantProfile.csv")
    pd.to_datetime(power_profile_raw["time"], format=SIMBENCH_TIME_FORMAT, utc=True, errors="coerce")
    power_profile_ids = [column for column in power_profile_raw.columns if column != "time"]
    writer.write_table(
        powerplant_profile_spec,
        pd.DataFrame(
            {
                "profile_id": power_profile_ids,
                "profile_class": ["powerplant"] * len(power_profile_ids),
                "raw_source_file": ["PowerPlantProfile.csv"] * len(power_profile_ids),
                "notes": ["Per-unit generation profile"] * len(power_profile_ids),
            }
        ),
    )
    writer.write_table(
        powerplant_profile_value_spec,
        power_profile_raw.melt(id_vars=["time"], var_name="profile_id", value_name="value_pu")
        .assign(
            ts=lambda frame: pd.to_datetime(frame["time"], format=SIMBENCH_TIME_FORMAT, utc=True, errors="coerce"),
            raw_source_file="PowerPlantProfile.csv",
        )
        .drop(columns=["time"]),
    )

    res_profile_raw = _read_csv(root / "RESProfile.csv")
    writer.write_table(
        res_profile_spec,
        pd.DataFrame(
            {
                "profile_id": [column for column in res_profile_raw.columns if column != "time"],
                "profile_class": ["renewable"] * (len(res_profile_raw.columns) - 1),
                "raw_source_file": ["RESProfile.csv"] * (len(res_profile_raw.columns) - 1),
                "notes": ["Per-unit renewable profile"] * (len(res_profile_raw.columns) - 1),
            }
        ),
    )
    writer.write_table(
        res_profile_value_spec,
        res_profile_raw.melt(id_vars=["time"], var_name="profile_id", value_name="value_pu")
        .assign(
            ts=lambda frame: pd.to_datetime(frame["time"], format=SIMBENCH_TIME_FORMAT, utc=True, errors="coerce"),
            raw_source_file="RESProfile.csv",
        )
        .drop(columns=["time"]),
    )

    specs = [
        substation_spec,
        coordinates_spec,
        node_spec,
        line_type_spec,
        line_spec,
        transformer_type_spec,
        transformer_spec,
        load_spec,
        power_plant_spec,
        res_spec,
        measurement_spec,
        external_net_spec,
        load_profile_spec,
        load_profile_value_spec,
        powerplant_profile_spec,
        powerplant_profile_value_spec,
        res_profile_spec,
        res_profile_value_spec,
    ]
    return [writer.result(spec.name) for spec in specs]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")
