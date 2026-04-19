"""Build depot identity crosswalk linking operational names, IDs, and locations."""

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from src.config import Config


def _read_canonical_table(config: Config, family: str, table_name: str) -> pd.DataFrame:
    """Read canonical table from parquet dataset."""
    dataset_path = config.canonical_path / family / table_name
    dataset = ds.dataset(dataset_path, format="parquet")
    return dataset.to_table().to_pandas()


def build_depot_identity_crosswalk(config: Config) -> pd.DataFrame:
    """
    Build comprehensive depot identity crosswalk.

    Links:
    - depot_id (operational key)
    - site_id (physical location)
    - site_name (location label)
    - power_meter_id (electrical metering point)
    - connection_point_kva (capacity)
    - inferred_name (from seeded coordinates + regional context)
    """
    # Load canonical depot and site tables
    depots = _read_canonical_table(config, "optimise_prime", "op_depot")
    sites = _read_canonical_table(config, "optimise_prime", "op_building_site")
    _read_canonical_table(config, "optimise_prime", "op_chargepoint")

    # Filter to active depots only
    depots = depots[~depots["is_deleted"]].copy()

    # Merge depot with site information
    result = depots[[
        "depot_id", "power_meter_id", "connection_point_kva",
        "dno_region", "fleet_id", "created_timestamp_utc", "updated_timestamp_utc"
    ]].copy()

    # Join with sites to get location context
    sites_slim = sites[[
        "site_id", "site_name", "site_role"
    ]].copy()
    sites_slim = sites_slim.rename(columns={"site_name": "location_label", "site_id": "power_meter_site_id"})

    # Merge on power_meter_id -> site_id
    depot_to_site = {}
    for idx, row in depots.iterrows():
        meter_id = row["power_meter_id"]
        matching_sites = sites[sites["site_id"] == meter_id]
        if not matching_sites.empty:
            depot_to_site[row["depot_id"]] = {
                "site_id": meter_id,
                "site_name": matching_sites.iloc[0]["site_name"],
                "site_role": matching_sites.iloc[0]["site_role"],
            }

    result["site_id"] = result["depot_id"].map(lambda d: depot_to_site.get(d, {}).get("site_id"))
    result["location_label"] = result["depot_id"].map(lambda d: depot_to_site.get(d, {}).get("site_name"))
    result["site_role"] = result["depot_id"].map(lambda d: depot_to_site.get(d, {}).get("site_role"))

    # Load seeded coordinates for depot names
    seed_coords = _load_seeded_coords(config)
    result = result.merge(seed_coords, on="depot_id", how="left")

    # Add classification tier BEFORE inferring names
    result["tier"] = _classify_depot_tier(result["connection_point_kva"])

    # Build inferred common name from capacity tier + location
    result["inferred_name"] = _infer_depot_name(result)

    return result[[
        "depot_id",
        "power_meter_id",
        "site_id",
        "location_label",
        "site_role",
        "inferred_name",
        "connection_point_kva",
        "dno_region",
        "tier",
        "assumed_latitude",
        "assumed_longitude",
        "assumed_region",
        "created_timestamp_utc",
        "updated_timestamp_utc",
    ]].sort_values("depot_id").reset_index(drop=True)


def _load_seeded_coords(config: Config) -> pd.DataFrame:
    """Load seeded depot coordinates."""
    seed_file = Path(config.project_root) / "depot_coordinate_seeds.csv"
    if not seed_file.exists():
        return pd.DataFrame(columns=["depot_id", "assumed_latitude", "assumed_longitude", "assumed_region"])

    df = pd.read_csv(seed_file)
    return df[[
        "depot_id", "latitude", "longitude", "assumed_region"
    ]].rename(columns={
        "latitude": "assumed_latitude",
        "longitude": "assumed_longitude"
    })


def _infer_depot_name(df: pd.DataFrame) -> pd.Series:
    """Infer common depot name from tier and location."""
    tier_names = {
        "FLAGSHIP": "Flagship Hub",
        "SECONDARY": "Secondary Hub",
        "MEDIUM": "Medium Hub",
        "SMALL": "Small Hub",
        "MINIMAL": "Minimal Hub",
        "REMOTE": "Remote Hub"
    }

    names = []
    for idx, row in df.iterrows():
        tier = tier_names.get(row["tier"], "Hub")
        location = row.get("assumed_region", "Unknown")
        names.append(f"{tier} - {location}")

    return pd.Series(names, index=df.index)


def _classify_depot_tier(kva: pd.Series) -> pd.Series:
    """Classify depot into operational tier by capacity."""
    def tier(x):
        if pd.isna(x):
            return "UNKNOWN"
        if x >= 2000:
            return "FLAGSHIP"
        elif x >= 200:
            return "SECONDARY"
        elif x >= 100:
            return "MEDIUM"
        elif x >= 50:
            return "SMALL"
        elif x > 0:
            return "MINIMAL"
        else:
            return "UNKNOWN"

    return kva.apply(tier)


def export_identity_crosswalk(config: Config, output_format: str = "csv") -> str:
    """Export crosswalk to CSV/Parquet for downstream use."""
    crosswalk = build_depot_identity_crosswalk(config)

    output_dir = Path(config.output_path) / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_format == "csv":
        outfile = output_dir / "depot_identity_crosswalk_v1.0.csv"
        crosswalk.to_csv(outfile, index=False)
    else:
        outfile = output_dir / "depot_identity_crosswalk_v1.0.parquet"
        crosswalk.to_parquet(outfile, index=False)

    return str(outfile)
