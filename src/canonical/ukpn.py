"""UKPN canonicalization."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List

import pandas as pd

from src.canonical.common import (
    CanonicalWriter,
    ForeignKeySpec,
    TableResult,
    TableSpec,
    coerce_numeric,
    ensure_columns,
    parse_datetime_utc,
    parse_percent_number,
    split_geopoint,
)
from src.config import Config


def write_ukpn_tables(config: Config, writer: CanonicalWriter) -> List[TableResult]:
    root = Path(config.raw_lake_path) / "ukpn"

    specs = [
        TableSpec("ukpn_grid_primary_site", "ukpn", "Derived primary/grid site anchor table.", ["sitefunctionallocation"]),
        TableSpec("ukpn_grid_transformer_static", "ukpn", "Primary transformer static dataset.", ["functionalocation"], foreign_keys=[ForeignKeySpec("sitefunctionallocation", "ukpn_grid_primary_site", "sitefunctionallocation")]),
        TableSpec("ukpn_secondary_site", "ukpn", "Derived secondary site anchor table.", ["functionallocation"]),
        TableSpec("ukpn_secondary_transformer", "ukpn", "Secondary transformer static dataset.", ["transformerfunctionallocation"], foreign_keys=[ForeignKeySpec("secondarysitefunctionallocation", "ukpn_secondary_site", "functionallocation")]),
        TableSpec("ukpn_ltds_circuit", "ukpn", "LTDS circuit data.", ["id"], foreign_keys=[ForeignKeySpec("fromsubstation_sitefunctionallocation", "ukpn_grid_primary_site", "sitefunctionallocation")]),
        TableSpec("ukpn_ltds_transformer_2w", "ukpn", "LTDS transformer 2-winding data.", ["id"], foreign_keys=[ForeignKeySpec("sitefunctionallocation", "ukpn_grid_primary_site", "sitefunctionallocation")]),
        TableSpec("ukpn_ltds_transformer_3w", "ukpn", "LTDS transformer 3-winding data.", ["id"], foreign_keys=[ForeignKeySpec("sitefunctionallocation", "ukpn_grid_primary_site", "sitefunctionallocation")]),
        TableSpec("ukpn_ltds_true_peak_demand", "ukpn", "LTDS true peak demand data.", ["id"], foreign_keys=[ForeignKeySpec("functional_location", "ukpn_grid_primary_site", "sitefunctionallocation")]),
        TableSpec("ukpn_ltds_fault_level_3ph", "ukpn", "LTDS three-phase fault level data.", ["id"], foreign_keys=[ForeignKeySpec("sitefunctionallocation", "ukpn_grid_primary_site", "sitefunctionallocation")]),
        TableSpec("ukpn_smart_meter_lv_feeder_hh", "ukpn", "LV feeder smart-meter aggregates.", ["secondary_substation_id", "lv_feeder_id", "data_collection_log_timestamp"], time_columns=["data_collection_log_timestamp", "insert_time", "last_modified_time"]),
        TableSpec("ukpn_smart_meter_substation_hh", "ukpn", "Substation smart-meter aggregates.", ["secondary_substation_id", "data_collection_log_timestamp"], time_columns=["data_collection_log_timestamp", "insert_time", "last_modified_time"]),
        TableSpec("ukpn_grid_transformer_flow_hh", "ukpn", "Half-hourly transformer operational flow dataset.", ["tx_id", "timestamp"], time_columns=["timestamp"]),
    ]
    specs_by_name = {spec.name: spec for spec in specs}

    primary_transformers = _read_csv(root / "grid_and_primary_sites" / "ukpn-primary-transformers.csv")
    secondary_transformers = _read_table(
        root / "secondary_sites",
        "ukpn-secondary-site-transformers",
        preferred_suffix=".parquet",
    )
    smart_meter_feeder = _read_table(
        root / "smart_meter_lv_feeder",
        "ukpn-smart-meter-consumption-lv-feeder",
        preferred_suffix=".parquet",
    )
    smart_meter_substation = _read_table(
        root / "smart_meter_substation",
        "ukpn-smart-meter-consumption-substation",
        preferred_suffix=".parquet",
    )

    ltds_circuit = _build_ltds_circuit(_read_csv(root / "ltds_circuit" / "ltds-table-1-circuit-data.csv"))
    ltds_transformer_2w = _build_ltds_transformer_2w(_read_csv(root / "ltds_transformer_2w" / "ltds-table-2a-transformer-2w.csv"))
    ltds_transformer_3w = _build_ltds_transformer_3w(_read_csv(root / "ltds_transformer_3w" / "ltds-table-2b-transformer-data-3w.csv"))
    ltds_true_peak = _build_ltds_true_peak(_read_csv(root / "ltds_true_peak_demand" / "ltds-table-3b-load-data-true.csv"))
    ltds_fault_level = _build_ltds_fault_level(_read_csv(root / "ltds_fault_level_3ph" / "ltds-table-4a-3ph-fault-level.csv"))

    primary_sites = _supplement_primary_sites(
        _build_grid_primary_site(primary_transformers),
        [
            (ltds_circuit["fromsubstation_sitefunctionallocation"], ltds_circuit["licencearea"]),
            (ltds_transformer_2w["sitefunctionallocation"], ltds_transformer_2w["licencearea"]),
            (ltds_transformer_3w["sitefunctionallocation"], ltds_transformer_3w["licencearea"]),
            (ltds_true_peak["functional_location"], ltds_true_peak["licencearea"]),
            (ltds_fault_level["sitefunctionallocation"], ltds_fault_level["licencearea"]),
        ],
    )

    writer.write_table(specs_by_name["ukpn_grid_primary_site"], primary_sites)
    writer.write_table(specs_by_name["ukpn_grid_transformer_static"], _build_grid_transformer_static(primary_transformers))
    writer.write_table(specs_by_name["ukpn_secondary_site"], _build_secondary_site(secondary_transformers, smart_meter_substation))
    writer.write_table(specs_by_name["ukpn_secondary_transformer"], _build_secondary_transformer(secondary_transformers))
    writer.write_table(specs_by_name["ukpn_ltds_circuit"], ltds_circuit)
    writer.write_table(specs_by_name["ukpn_ltds_transformer_2w"], ltds_transformer_2w)
    writer.write_table(specs_by_name["ukpn_ltds_transformer_3w"], ltds_transformer_3w)
    writer.write_table(specs_by_name["ukpn_ltds_true_peak_demand"], ltds_true_peak)
    writer.write_table(specs_by_name["ukpn_ltds_fault_level_3ph"], ltds_fault_level)
    writer.write_table(specs_by_name["ukpn_smart_meter_lv_feeder_hh"], _build_smart_meter_lv(smart_meter_feeder))
    writer.write_table(specs_by_name["ukpn_smart_meter_substation_hh"], _build_smart_meter_substation(smart_meter_substation))
    writer.write_table(
        specs_by_name["ukpn_grid_transformer_flow_hh"],
        _build_transformer_flow(_read_csv(root / "grid_transformer_flow_hh" / "ukpn-grid-transformer-operational-data-half-hourly.csv")),
    )

    return [writer.result(spec.name) for spec in specs]


def _build_grid_primary_site(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby("Site Functional Location", dropna=False)
        .agg(
            licencearea=("Licence Area", "first"),
            sitename=("Site Description", "first"),
            sitetype=("SiteType", "first"),
            sitevoltage=("Operational Voltage (kV)", "first"),
            powertransformercount=("Functional Location", "count"),
            transratingsummer_mva=("ONAN Rating (kVA)", lambda values: pd.to_numeric(values, errors="coerce").max() / 1000 if len(values) else pd.NA),
            transratingwinter_mva=("ONAN Rating (kVA)", lambda values: pd.to_numeric(values, errors="coerce").max() / 1000 if len(values) else pd.NA),
            reversepower=("Reverse Power Capability", lambda values: max((parse_percent_number(value) or 0) for value in values) if len(values) else pd.NA),
            spatial_coordinates=("Spatial Coordinates", "first"),
            what3words=("what3words", "first"),
        )
        .reset_index()
        .rename(columns={"Site Functional Location": "sitefunctionallocation"})
    )
    grouped["raw_source_file"] = "ukpn-primary-transformers.csv"
    grouped["sitevoltage"] = grouped["sitevoltage"].astype("string")
    return ensure_columns(
        grouped,
        [
            "sitefunctionallocation",
            "licencearea",
            "sitename",
            "sitetype",
            "sitevoltage",
            "gridref",
            "street",
            "suburb",
            "parish",
            "towncity",
            "postcode",
            "datecommissioned",
            "powertransformercount",
            "maxdemandsummer_mva_or_mw",
            "maxdemandwinter_mva_or_mw",
            "transratingsummer_mva",
            "transratingwinter_mva",
            "reversepower",
            "county",
            "next_assessmentdate",
            "assessmentdate",
            "measuredresistance_ohm",
            "calculatedresistance",
            "last_report",
            "siteclassification",
            "spatial_coordinates",
            "local_authority",
            "local_authority_code",
            "what3words",
            "raw_source_file",
        ],
    )


def _build_grid_transformer_static(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "functionalocation": frame["Functional Location"],
            "sitefunctionallocation": frame["Site Functional Location"],
            "type": frame["Type"],
            "sitetype": frame["SiteType"],
            "functionalocationname": frame["Functional Location Name"],
            "sitedesc": frame["Site Description"],
            "operationalvoltage": frame["Operational Voltage (kV)"].astype("string"),
            "equipment": frame["Equipment"].astype("string"),
            "onanrating_kva": coerce_numeric(frame["ONAN Rating (kVA)"]),
            "primary_winding_voltage": coerce_numeric(frame["Primary Winding Voltage"]),
            "secondary_winding_voltage": coerce_numeric(frame["Secondary Winding Voltage"]),
            "tertiary_winding_voltage": coerce_numeric(frame["Tertiary Winding Voltage"]),
            "make": frame["Make"],
            "model": frame["Model"],
            "dno": frame["Licence Area"],
            "reverse_power_capability": frame["Reverse Power Capability"].map(parse_percent_number),
            "spatial_coordinates": frame["Spatial Coordinates"],
            "what3words": frame["what3words"],
            "raw_source_file": "ukpn-primary-transformers.csv",
        }
    )
    return result.drop_duplicates(subset=["functionalocation"]).reset_index(drop=True)


def _build_secondary_site(transformers: pd.DataFrame, smart_meter_substation: pd.DataFrame) -> pd.DataFrame:
    group_column = _first_present_column(
        transformers,
        "Secondary Site Functional Location",
        "secondarysitefunctionallocation",
    )
    grouped = (
        transformers.groupby(group_column, dropna=False)
        .agg(
            dno=(_first_present_column(transformers, "DNO", "dno"), "first"),
            numberoftransformers=(_first_present_column(transformers, "Transformer Functional Location", "transformerfunctionallocation"), "count"),
            onanrating_kva=(_first_present_column(transformers, "Onan Rating (kVA)", "onanrating", "onanrating_kva"), lambda values: pd.Series(values).astype("string").map(parse_percent_number).max()),
            geopoint=(_first_present_column(transformers, "geopoint"), "first"),
        )
        .reset_index()
        .rename(columns={group_column: "functionallocation"})
    )
    feeder_geo = smart_meter_substation[["secondary_substation_id", "geopoint"]].drop_duplicates()
    grouped = grouped.merge(
        feeder_geo,
        how="left",
        left_on="functionallocation",
        right_on="secondary_substation_id",
        suffixes=("", "_smart_meter"),
    )
    geo_source = _normalize_geopoint_series(grouped["geopoint"].fillna(grouped["geopoint_smart_meter"]))
    latitude, longitude = split_geopoint(geo_source)
    grouped["latitude"] = latitude
    grouped["longitude"] = longitude
    grouped["geopoint"] = geo_source
    grouped["raw_source_file"] = transformers.attrs.get("raw_source_file", "ukpn-secondary-site-transformers.parquet")
    return ensure_columns(
        grouped,
        [
            "functionallocation",
            "dno",
            "substationalias",
            "substationdesign",
            "substationvoltage",
            "numberoftransformers",
            "utilisation_band",
            "demand_headroom",
            "onanrating_kva",
            "source",
            "primaryfeeder",
            "primaryfeederfunctionallocation",
            "confinedspace",
            "customer_count",
            "companyarea",
            "localauthority",
            "localauthoritycode",
            "llsoaname",
            "llsoacode",
            "parishname",
            "parishcode",
            "postcode",
            "latitude",
            "longitude",
            "indooroutdoor",
            "buildinguprn",
            "buildingaddress",
            "buildingpostcode",
            "gridref",
            "geopoint",
            "what3words",
            "predicted_year_of_reinforcement",
            "accessstreet",
            "raw_source_file",
        ],
    )


def _build_secondary_transformer(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "transformerfunctionallocation": _series(frame, "Transformer Functional Location", "transformerfunctionallocation"),
            "secondarysitefunctionallocation": _series(frame, "Secondary Site Functional Location", "secondarysitefunctionallocation"),
            "opvolts": _series(frame, "Operating Voltage (kV)", "opvolts").astype("string"),
            "primarywinding": coerce_numeric(_series(frame, "Primary Winding (kV)", "primarywinding")),
            "secondarywinding": coerce_numeric(_series(frame, "Secondary Winding (V)", "secondarywinding")),
            "onanrating_kva": _series(frame, "Onan Rating (kVA)", "onanrating", "onanrating_kva").astype("string").map(parse_percent_number),
            "equipment_number": _series(frame, "Equipment Number", "equipment_number").astype("string"),
            "equipment_class": _series(frame, "Equipment Class", "equipment_class"),
            "dno": _series(frame, "DNO", "dno"),
            "manufacturer": _series(frame, "Manufacturer", "manufacturer"),
            "geopoint": _normalize_geopoint_series(_series(frame, "geopoint")),
            "raw_source_file": frame.attrs.get("raw_source_file", "ukpn-secondary-site-transformers.parquet"),
        }
    )
    return result.drop_duplicates(subset=["transformerfunctionallocation"]).reset_index(drop=True)


def _build_ltds_circuit(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "id": coerce_numeric(frame["ID"]).astype("Int64"),
            "gridsupplypoint": frame["GridSupplyPoint"],
            "fromsubstation": frame["FromSubstation"],
            "fromnode": frame["FromNode"],
            "tonode": frame["ToNode"],
            "tosubstation": frame["ToSubstation"],
            "linename": frame["LineName"],
            "operating_voltage_kv": coerce_numeric(frame["OperatingVoltage (kV)"]),
            "positive_sequence_impedance_r_percent": coerce_numeric(frame["Positive_Sequence_Impedance_R_Percent"]),
            "positive_sequence_impedance_x_percent": coerce_numeric(frame["Positive_Sequence_Impedance_X_Percent"]),
            "susceptance_b_percent": coerce_numeric(frame["Susceptance_B_ Percent"]),
            "rating_amps_summer": coerce_numeric(frame["Rating_Amps_Summer"]),
            "rating_amps_winter": coerce_numeric(frame["Rating_Amps_Winter"]),
            "circuit_length_km": coerce_numeric(frame["Circuit_Length (km)"]),
            "fromsubstation_sitefunctionallocation": frame["FromSubstation_SiteFunctionalLocation"],
            "licencearea": frame["LicenceArea"],
            "raw_source_file": "ltds-table-1-circuit-data.csv",
        }
    )
    return result


def _build_ltds_transformer_2w(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "id": coerce_numeric(frame["ID"]).astype("Int64"),
            "gridsupplypoint": frame["GridSupplyPoint"],
            "hv_node": frame["HV_Node"],
            "hv_substation": frame["HV_Substation"],
            "voltage_hv_kv": coerce_numeric(frame["Voltage_HV (kV)"]),
            "lv_node": frame["LV_Node"],
            "lv_substation": frame["LV_Substation"],
            "voltage_lv_kv": coerce_numeric(frame["Voltage_LV (kV)"]),
            "vector_group": frame["Vector_Group"],
            "positive_sequence_impedance_r_percent": coerce_numeric(frame["Positive_Sequence_Impedance_R_Percent"]),
            "positive_sequence_impedance_x_percent": coerce_numeric(frame["Positive_Sequence_Impedance_X_Percent"]),
            "zero_sequence_impedance_x_percent": coerce_numeric(frame["Zero_Sequence_Impedance_X_Percent"]),
            "tap_range_max_percent": coerce_numeric(frame["Tap_Range_Max_Percent"]),
            "tap_range_min_percent": coerce_numeric(frame["Tap_Range_Min_Percent"]),
            "transformer_rating_mva_winter": coerce_numeric(frame["Transformer_Rating_MVA_Winter"]),
            "transformer_rating_mva_summer": coerce_numeric(frame["Transformer_Rating_MVA_Summer"]),
            "reverse_power_capability_percent": frame["Reverse_Power_Capability_Percent"].map(parse_percent_number),
            "method_of_earthing_hv": frame["Method_of_Earthing_HV"],
            "method_of_earthing_lv": frame["Method_of_Earthing_LV"],
            "sitefunctionallocation": frame["SiteFunctionalLocation"],
            "licencearea": frame["LicenceArea"],
            "raw_source_file": "ltds-table-2a-transformer-2w.csv",
        }
    )
    return result


def _build_ltds_transformer_3w(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "id": coerce_numeric(frame["ID"]).astype("Int64"),
            "gridsupplypoint": frame["GridSupplyPoint"],
            "hv_node": frame["HV_Node"],
            "hv_substation": frame["HV_Substation"],
            "voltage_hv_kv": coerce_numeric(frame["Voltage_HV (kV)"]),
            "lv_node_1": frame["LV_Node_1"],
            "lv_substation_1": frame["LV_Substation_1"],
            "voltage_lv_1_kv": coerce_numeric(frame["Voltage_LV_1 (kV)"]),
            "lv_node_2": frame["LV_Node_2"],
            "lv_substation_2": frame["LV_Substation_2"],
            "voltage_lv_2_kv": coerce_numeric(frame["Voltage_LV_2 (kV)"]),
            "vector_group_hv": frame["Vector_Group_HV"],
            "vector_group_lv1": frame["Vector_Group_LV1"],
            "vector_group_lv2": frame["Vector_Group_LV2"],
            "positive_sequence_impedance_r_hv_lv1_percent": coerce_numeric(frame["Positive_Sequence_Impedance_R_HV_LV1_Percent"]),
            "positive_sequence_impedance_r_hv_lv2_percent": coerce_numeric(frame["Positive_Sequence_Impedance_R_HV_LV2_Percent"]),
            "positive_sequence_impedance_r_lv1_lv2_percent": coerce_numeric(frame["Positive_Sequence_Impedance_R_LV1_LV2_Percent"]),
            "positive_sequence_impedance_x_hv_lv1_percent": coerce_numeric(frame["Positive_Sequence_Impedance_X_HV_LV1_Percent"]),
            "positive_sequence_impedance_x_hv_lv2_percent": coerce_numeric(frame["Positive_Sequence_Impedance_X_HV_LV2_Percent"]),
            "positive_sequence_impedance_x_lv1_lv2_percent": coerce_numeric(frame["Positive_Sequence_Impedance_X_LV1_LV2_Percent"]),
            "zero_sequence_impedance_x_hv_lv1_percent": coerce_numeric(frame["Zero_Sequence_Impedance_X_HV_LV1_Percent"]),
            "zero_sequence_impedance_x_hv_lv2_percent": coerce_numeric(frame["Zero_Sequence_Impedance_X_HV_LV2_Percent"]),
            "zero_sequence_impedance_x_lv1_lv2_percent": coerce_numeric(frame["Zero_Sequence_Impedance_X_LV1_LV2_Percent"]),
            "tap_range_min_percent_hv": coerce_numeric(frame["Tap_Range_Min_Percent_HV"]),
            "tap_range_min_percent_lv1": coerce_numeric(frame["Tap_Range_Min_Percent_LV1"]),
            "tap_range_min_percent_lv2": coerce_numeric(frame["Tap_Range_Min_Percent_LV2"]),
            "tap_range_max_percent_hv": coerce_numeric(frame["Tap_Range_Max_Percent_HV"]),
            "tap_range_max_percent_lv1": coerce_numeric(frame["Tap_Range_Max_Percent_LV1"]),
            "tap_range_max_percent_lv2": coerce_numeric(frame["Tap_Range_Max_Percent_LV2"]),
            "transformer_rating_mva_summer_hv": coerce_numeric(frame["Transformer_Rating_MVA_Summer_HV"]),
            "transformer_rating_mva_winter_hv": coerce_numeric(frame["Transformer_Rating_MVA_Winter_HV"]),
            "transformer_rating_mva_summer_lv1": coerce_numeric(frame["Transformer_Rating_MVA_Summer_LV1"]),
            "transformer_rating_mva_winter_lv1": coerce_numeric(frame["Transformer_Rating_MVA_Winter_LV1"]),
            "transformer_rating_mva_summer_lv2": coerce_numeric(frame["Transformer_Rating_MVA_Summer_LV2"]),
            "transformer_rating_mva_winter_lv2": coerce_numeric(frame["Transformer_Rating_MVA_Winter_LV2"]),
            "reverse_power_capability_percent": frame["Reverse_Power_Capability_Percent"].map(parse_percent_number),
            "method_of_earthing_hv": frame["Method_of_Earthing_HV"],
            "method_of_earthing_lv1": frame["Method_of_Earthing_LV1"],
            "method_of_earthing_lv2": frame["Method_of_Earthing_LV2"],
            "sitefunctionallocation": frame["SiteFunctionalLocation"],
            "licencearea": frame["LicenceArea"],
            "raw_source_file": "ltds-table-2b-transformer-data-3w.csv",
        }
    )
    return result


def _build_ltds_true_peak(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": coerce_numeric(frame["ID"]).astype("Int64"),
            "gridsupplypoint": frame["GridSupplyPoint"],
            "substation": frame["Substation"],
            "season": frame["Season"],
            "maximum_demand_24_25_mw": coerce_numeric(frame["Maximum_Demand_24_25_MW"]),
            "maximum_demand_24_25_pf": coerce_numeric(frame["Maximum_Demand_24_25_PF"]),
            "forecast_m_d_mw_25_26": coerce_numeric(frame["Forecast_M_D_MW_25_26"]),
            "forecast_m_d_mw_26_27": coerce_numeric(frame["Forecast_M_D_MW_26_27"]),
            "forecast_m_d_mw_27_28": coerce_numeric(frame["Forecast_M_D_MW_27_28"]),
            "forecast_m_d_mw_28_29": coerce_numeric(frame["Forecast_M_D_MW_28_29"]),
            "forecast_m_d_mw_29_30": coerce_numeric(frame["Forecast_M_D_MW_29_30"]),
            "firm_capacity_mw": coerce_numeric(frame["Firm_Capacity_MW"]),
            "minimum_load_scaling_factor": coerce_numeric(frame["Minimum Load Scaling Factor"]),
            "functional_location": frame["Functional_Location"],
            "licencearea": frame["LicenceArea"],
            "raw_source_file": "ltds-table-3b-load-data-true.csv",
        }
    )


def _build_ltds_fault_level(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": coerce_numeric(frame["ID"]).astype("Int64"),
            "gridsupplypoint": frame["GridSupplyPoint"],
            "substation": frame["Substation"],
            "nodename": frame["NodeName"],
            "voltage_level_kv": coerce_numeric(frame["Voltage_Level_kV"]),
            "system_impedance_r_percent": coerce_numeric(frame["System_Impedance_R_Percent"]),
            "system_impedance_x_percent": coerce_numeric(frame["System_Impedance_X_Percent"]),
            "existing_system_fault_currents_peak_make_ka": coerce_numeric(frame["Existing_System_Fault_Currents_Peak_Make_kA"]),
            "existing_system_fault_currents_rms_break_ka": coerce_numeric(frame["Existing_System_Fault_Currents_RMS_Break_kA"]),
            "fault_rating_peak_make_ka": coerce_numeric(frame["Fault_Rating_Peak_Make_kA"]),
            "fault_rating_peak_break_ka": coerce_numeric(frame["Fault_Rating_Peak_Break_kA"]),
            "sitefunctionallocation": frame["SiteFunctionalLocation"],
            "licencearea": frame["LicenceArea"],
            "raw_source_file": "ltds-table-4a-3ph-fault-level.csv",
        }
    )


def _build_smart_meter_lv(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "secondary_substation_id": frame["secondary_substation_id"].astype("string"),
            "lv_feeder_id": frame["lv_feeder_id"].astype("string"),
            "data_collection_log_timestamp": parse_datetime_utc(frame["data_collection_log_timestamp"]),
            "dataset_id": frame["dataset_id"],
            "dno": frame["dno"],
            "dno_alias": frame["dno_alias"],
            "geopoint": _normalize_geopoint_series(_series(frame, "substation_geo_location", "geopoint")),
            "aggregated_device_count_active": coerce_numeric(frame["aggregated_device_count_active"]).astype("Int64"),
            "primary_consumption_active_import_kwh_or_kw": coerce_numeric(frame["primary_consumption_active_import"]),
            "secondary_consumption_active_import_kwh_or_kw": coerce_numeric(frame["secondary_consumption_active_import"]),
            "total_consumption_active_import_kwh_or_kw": coerce_numeric(frame["total_consumption_active_import"]),
            "aggregated_device_count_reactive": coerce_numeric(frame["aggregated_device_count_reactive"]).astype("Int64"),
            "total_consumption_reactive_import_kvarh_or_kvar": coerce_numeric(frame["total_consumption_reactive_import"]),
            "insert_time": parse_datetime_utc(frame["insert_time"]),
            "last_modified_time": parse_datetime_utc(frame["last_modified_time"]),
            "raw_source_file": frame.attrs.get("raw_source_file", "ukpn-smart-meter-consumption-lv-feeder.parquet"),
        }
    )
    return result


def _build_smart_meter_substation(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "secondary_substation_id": frame["secondary_substation_id"].astype("string"),
            "data_collection_log_timestamp": parse_datetime_utc(frame["data_collection_log_timestamp"]),
            "dataset_id": frame["dataset_id"],
            "dno": frame["dno"],
            "dno_alias": frame["dno_alias"],
            "geopoint": _normalize_geopoint_series(frame["geopoint"]),
            "aggregated_device_count_active": coerce_numeric(frame["aggregated_device_count_active"]).astype("Int64"),
            "primary_consumption_active_import_kwh_or_kw": coerce_numeric(frame["primary_consumption_active_import"]),
            "secondary_consumption_active_import_kwh_or_kw": coerce_numeric(frame["secondary_consumption_active_import"]),
            "total_consumption_active_import_kwh_or_kw": coerce_numeric(frame["total_consumption_active_import"]),
            "aggregated_device_count_reactive": coerce_numeric(frame["aggregated_device_count_reactive"]).astype("Int64"),
            "total_consumption_reactive_import_kvarh_or_kvar": coerce_numeric(frame["total_consumption_reactive_import"]),
            "insert_time": parse_datetime_utc(frame["insert_time"]),
            "last_modified_time": parse_datetime_utc(frame["last_modified_time"]),
            "raw_source_file": frame.attrs.get("raw_source_file", "ukpn-smart-meter-consumption-substation.parquet"),
        }
    )
    return result


def _build_transformer_flow(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tx_id": frame["tx_id"],
            "timestamp": parse_datetime_utc(frame["timestamp"]),
            "active_power_mw": coerce_numeric(frame["active_power_mw"]),
            "current_amps": coerce_numeric(frame["current_amps"]),
            "raw_source_file": "ukpn-grid-transformer-operational-data-half-hourly.csv",
        }
    )


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.attrs["raw_source_file"] = path.name
    return frame


def _read_table(dataset_dir: Path, base_name: str, preferred_suffix: str = ".parquet") -> pd.DataFrame:
    preferred_path = dataset_dir / f"{base_name}{preferred_suffix}"
    if preferred_path.exists():
        if preferred_suffix == ".parquet":
            frame = pd.read_parquet(preferred_path)
        else:
            frame = pd.read_csv(preferred_path)
        frame.attrs["raw_source_file"] = preferred_path.name
        return frame

    for suffix in (".csv", ".parquet"):
        candidate = dataset_dir / f"{base_name}{suffix}"
        if not candidate.exists():
            continue
        if suffix == ".parquet":
            frame = pd.read_parquet(candidate)
        else:
            frame = pd.read_csv(candidate)
        frame.attrs["raw_source_file"] = candidate.name
        return frame

    raise FileNotFoundError(f"Could not find raw UKPN table for {base_name} in {dataset_dir}")


def _series(frame: pd.DataFrame, *column_names: str) -> pd.Series:
    for column_name in column_names:
        if column_name in frame.columns:
            return frame[column_name]
    return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="object")


def _first_present_column(frame: pd.DataFrame, *column_names: str) -> str:
    for column_name in column_names:
        if column_name in frame.columns:
            return column_name
    raise KeyError(f"None of the expected columns were found: {column_names}")


def _normalize_geopoint_series(series: pd.Series) -> pd.Series:
    return series.map(_normalize_geopoint_value)


def _normalize_geopoint_value(value):
    if value is None or pd.isna(value):
        return pd.NA
    if isinstance(value, (bytes, bytearray)) and len(value) >= 21:
        try:
            byte_order = value[0]
            if byte_order == 1:
                geom_type = struct.unpack("<I", value[1:5])[0]
                x_coord, y_coord = struct.unpack("<dd", value[5:21])
            else:
                geom_type = struct.unpack(">I", value[1:5])[0]
                x_coord, y_coord = struct.unpack(">dd", value[5:21])
            if geom_type == 1:
                return f"{y_coord},{x_coord}"
        except Exception:
            return pd.NA
    return value


def _supplement_primary_sites(
    primary_sites: pd.DataFrame,
    reference_series: List[tuple[pd.Series, pd.Series]],
) -> pd.DataFrame:
    result = primary_sites.copy()
    existing = set(result["sitefunctionallocation"].dropna().astype("string"))
    placeholder_rows = []

    for key_series, licence_series in reference_series:
        for key_value, licence_value in zip(key_series.astype("string"), licence_series.astype("string")):
            if pd.isna(key_value):
                continue
            key_text = str(key_value)
            if not key_text or key_text in existing:
                continue
            existing.add(key_text)
            placeholder_rows.append(
                {
                    "sitefunctionallocation": key_text,
                    "licencearea": licence_value if not pd.isna(licence_value) else pd.NA,
                    "sitename": pd.NA,
                    "sitetype": "LTDS placeholder",
                    "sitevoltage": pd.NA,
                    "powertransformercount": pd.NA,
                    "transratingsummer_mva": pd.NA,
                    "transratingwinter_mva": pd.NA,
                    "reversepower": pd.NA,
                    "spatial_coordinates": pd.NA,
                    "what3words": pd.NA,
                    "raw_source_file": "ltds_supplemented_reference",
                }
            )

    if placeholder_rows:
        placeholder_frame = pd.DataFrame(placeholder_rows)
        placeholder_frame = ensure_columns(placeholder_frame, list(primary_sites.columns))
        result = pd.concat([result, placeholder_frame], ignore_index=True)
    return ensure_columns(result.drop_duplicates(subset=["sitefunctionallocation"]).reset_index(drop=True), list(primary_sites.columns))
