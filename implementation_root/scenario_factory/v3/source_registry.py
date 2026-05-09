from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DEFAULT_GRID_EV_ADVISORY_DATA, DEFAULT_PROJECT_ROOT


@dataclass(frozen=True)
class SourceDataset:
    dataset_id: str
    role: str
    path: Path
    authority_level: str
    active_in_v2: bool
    required_for_v3: bool
    caveat: str

    def to_record(self) -> dict[str, object]:
        record = asdict(self)
        record["path"] = str(self.path)
        record["exists"] = self.path.exists()
        record["v2_status"] = "active" if self.active_in_v2 else "not-active"
        return record


def default_source_datasets(
    project_root: Path = DEFAULT_PROJECT_ROOT,
    grid_ev_data: Path = DEFAULT_GRID_EV_ADVISORY_DATA,
) -> list[SourceDataset]:
    canonical = project_root / "implementation_root" / "canonical"
    processed = project_root / "data" / "processed" / "os" / "london"
    phase39 = project_root / "data" / "digital_twin_outputs" / "v3" / "topology" / "phase3_9"
    return [
        SourceDataset(
            "os_uprn_london",
            "customer and service-terminal proxy",
            processed / "uprn_london.parquet",
            "geospatial_proxy",
            True,
            True,
            "UPRN supports representative demand placement, not measured consumption.",
        ),
        SourceDataset(
            "os_buildings_london",
            "building footprint context",
            processed / "buildings_london.parquet",
            "geospatial_proxy",
            True,
            True,
            "Used for physical plausibility and customer context.",
        ),
        SourceDataset(
            "os_roads_london",
            "road-constrained cable routing context",
            processed / "roads_london.parquet",
            "geospatial_proxy",
            True,
            True,
            "Road paths constrain representative cable routes; not hidden UKPN LV cable truth.",
        ),
        SourceDataset(
            "secondary_area_containers_v2",
            "current V3 generated secondary-area inventory",
            phase39 / "snapshot=phase39_pylovo_v3_service_enriched_100_fix1_rnm_seed" / "area_inventory.parquet",
            "generated_evidence",
            True,
            True,
            "Area-level V3 topology inventory; accepts current area_inventory contract when legacy containers are unavailable.",
        ),
        SourceDataset(
            "ukpn_secondary_sites",
            "secondary substation site evidence",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_secondary_sites" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            False,
            True,
            "Anchor secondary-area identities where join keys and locations are available.",
        ),
        SourceDataset(
            "ukpn_secondary_site_transformers",
            "secondary transformer rating evidence",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_secondary_site_transformers" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            False,
            True,
            "Use for transformer capacity assumptions and QA.",
        ),
        SourceDataset(
            "ukpn_primary_transformers",
            "primary transformer static asset evidence",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_primary_transformers" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            False,
            True,
            "Use for upstream capacity context and primary/secondary roll-up constraints where join evidence exists.",
        ),
        SourceDataset(
            "ukpn_grid_transformers",
            "grid transformer static asset evidence",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_grid_transformers" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            False,
            True,
            "Use for higher-voltage transformer context; do not infer hidden LV connectivity from it alone.",
        ),
        SourceDataset(
            "ukpn_grid_transformer_operational_half_hourly",
            "grid transformer half-hourly network usage evidence",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_grid_transformer_operational_data_half_hourly" / "snapshot=20260423T082255Z",
            "ukpn_open_data_usage",
            False,
            True,
            "Use for upstream loading calibration and roll-up validation, not individual customer demand.",
        ),
        SourceDataset(
            "ukpn_primary_transformer_power_flow_historic_monthly",
            "primary transformer historic monthly power-flow evidence",
            canonical / "ukpn" / "ukpn.network_usage.ukpn_primary_transformer_power_flow_historic_monthly" / "snapshot=20260423T082255Z",
            "ukpn_open_data_usage",
            False,
            True,
            "Use as monthly upstream utilisation context where spatial and asset joins are reliable.",
        ),
        SourceDataset(
            "ukpn_ltds_circuit_data",
            "LTDS circuit and upstream planning context",
            canonical / "ukpn" / "ukpn.network_infrastructure.ltds_table_1_circuit_data" / "snapshot=20260423T082255Z",
            "ukpn_open_data_planning",
            False,
            True,
            "Use for upstream network planning context and constraints; it is not a complete LV cable map.",
        ),
        SourceDataset(
            "ukpn_ltds_transformer_2w",
            "LTDS two-winding transformer planning data",
            canonical / "ukpn" / "ukpn.network_infrastructure.ltds_table_2a_transformer_2w" / "snapshot=20260423T082255Z",
            "ukpn_open_data_planning",
            False,
            True,
            "Use for transformer capacity and upstream planning checks where keys align.",
        ),
        SourceDataset(
            "ukpn_ltds_transformer_3w",
            "LTDS three-winding transformer planning data",
            canonical / "ukpn" / "ukpn.network_infrastructure.ltds_table_2b_transformer_data_3w" / "snapshot=20260423T082255Z",
            "ukpn_open_data_planning",
            False,
            True,
            "Use for transformer capacity and upstream planning checks where keys align.",
        ),
        SourceDataset(
            "ukpn_ltds_true_peak_demand",
            "LTDS true peak demand evidence",
            canonical / "ukpn" / "ukpn.network_infrastructure.ltds_table_3b_load_data_true" / "snapshot=20260423T082255Z",
            "ukpn_open_data_planning",
            False,
            True,
            "Use for peak-demand roll-up validation and stress scenario bounds.",
        ),
        SourceDataset(
            "ukpn_overhead_lines_lv_hv_33_66_132kv",
            "UKPN overhead line route evidence across LV, HV, 33kV, 66kV, and 132kV",
            canonical / "ukpn",
            "ukpn_open_data_geometry",
            False,
            True,
            "Above-ground/overhead assets are real route evidence where present; underground LV cable truth remains unavailable and representative.",
        ),
        SourceDataset(
            "ukpn_smart_meter_consumption_substation",
            "substation aggregate load calibration",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_substation" / "snapshot=20260423T082255Z",
            "ukpn_open_data_aggregate",
            False,
            True,
            "Calibrates base load magnitude; privacy-aggregated, not individual customer load.",
        ),
        SourceDataset(
            "ukpn_smart_meter_consumption_lv_feeder",
            "LV feeder aggregate load calibration",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_lv_feeder" / "snapshot=20260423T082255Z",
            "ukpn_open_data_aggregate",
            False,
            True,
            "Best available LV feeder magnitude evidence where coverage exists.",
        ),
        SourceDataset(
            "ukpn_secondary_site_utilisation",
            "secondary utilisation benchmark",
            canonical / "ukpn" / "ukpn.network_usage.ukpn_secondary_site_utilisation" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            False,
            True,
            "Use for generated base-load plausibility and utilisation alignment.",
        ),
        SourceDataset(
            "ukpn_low_carbon_technologies_secondary",
            "LCT penetration context",
            canonical / "ukpn" / "ukpn.network_infrastructure.ukpn_low_carbon_technologies_secondary" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            False,
            True,
            "Useful for secondary-area EV/HP/PV context.",
        ),
        SourceDataset(
            "ukpn_public_ev_station_inventory",
            "public EV station inventory",
            canonical / "ukpn" / "ukpn.network_infrastructure.uk_ev_charging_stations" / "snapshot=20260423T082255Z",
            "ukpn_open_data",
            True,
            True,
            "Station-to-PCC assignment must prevent MW stations on weak service laterals.",
        ),
        SourceDataset(
            "simbench_mixed_all_0_sw",
            "benchmark and temporal shape reference",
            canonical / "simbench" / "simbench.1_complete_data_mixed_all_0_sw.loadprofile" / "snapshot=20260423T082255Z",
            "benchmark",
            True,
            True,
            "Use as benchmark/profile shape source, not as London topology truth.",
        ),
        SourceDataset(
            "grid_ev_advisory_acn",
            "empirical EV charging sessions",
            grid_ev_data / "4- ACN-Data-Static-main",
            "empirical_session_data",
            False,
            True,
            "Use as session-shape library with site/time caveats.",
        ),
        SourceDataset(
            "grid_ev_advisory_dundee",
            "UK EV session prior",
            grid_ev_data / "5-Dundee",
            "empirical_session_data",
            False,
            True,
            "Use for UK public-charging timing, duration, and energy priors.",
        ),
        SourceDataset(
            "grid_ev_advisory_optimise_prime",
            "UK EV fleet/depot/flexibility evidence",
            grid_ev_data / "1- OptimizePrime",
            "uk_empirical_trial",
            False,
            True,
            "Use for fleet, depot, flexibility, and demand-response calibration.",
        ),
    ]


def registry_frame(sources: Iterable[SourceDataset]) -> pd.DataFrame:
    return pd.DataFrame([source.to_record() for source in sources])


def missing_required_sources(sources: Iterable[SourceDataset]) -> pd.DataFrame:
    frame = registry_frame(sources)
    return frame[(frame["required_for_v3"]) & (~frame["exists"])]
