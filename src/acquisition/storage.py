"""Raw data lake storage layout management."""

from pathlib import Path
from src.logging_setup import get_logger

logger = get_logger(__name__)


class RawLakeStorage:
    """Manages /raw/ directory structure for Phase 1."""

    def __init__(self, raw_lake_path: str):
        """Initialize storage manager."""
        self.raw_lake = Path(raw_lake_path)
        self.simbench_path = self.raw_lake / "simbench"
        self.optimise_prime_path = self.raw_lake / "optimise_prime"
        self.ukpn_path = self.raw_lake / "ukpn"

    def ensure_all_layouts(self) -> None:
        """Create all required directory layouts."""
        self.ensure_simbench_layout()
        self.ensure_optimise_prime_layout()
        self.ensure_ukpn_layout()
        logger.info(f"Raw lake directory structure initialized at {self.raw_lake}")

    def ensure_simbench_layout(self) -> Path:
        """Create /raw/simbench/{network_name}/ structure."""
        self.simbench_path.mkdir(parents=True, exist_ok=True)

        # Create subdirectory for LV mixed profiles
        lv_mixed = self.simbench_path / "lv_mixed"
        lv_mixed.mkdir(parents=True, exist_ok=True)

        # Create subdirectories for other potential networks
        for network_type in ["mv_rural", "lv_commercial", "lv_residential"]:
            (self.simbench_path / network_type).mkdir(parents=True, exist_ok=True)

        logger.debug(f"SimBench layout created at {self.simbench_path}")
        return self.simbench_path

    def ensure_optimise_prime_layout(self) -> Path:
        """Create /raw/optimise_prime/ws2/ structure."""
        self.optimise_prime_path.mkdir(parents=True, exist_ok=True)

        # Create WS2 subdirectory
        ws2_path = self.optimise_prime_path / "ws2"
        ws2_path.mkdir(parents=True, exist_ok=True)

        logger.debug(f"Optimise Prime layout created at {self.optimise_prime_path}")
        return self.optimise_prime_path

    def ensure_ukpn_layout(self) -> Path:
        """Create /raw/ukpn/{dataset}/ snapshot structure."""
        self.ukpn_path.mkdir(parents=True, exist_ok=True)

        # Create dataset subdirectories with snapshot date structure
        datasets = [
            "grid_and_primary_sites",
            "secondary_sites",
            "transformers",
            "smart_meter_lv_feeder",
            "smart_meter_substation",
            "grid_transformer_flow_hh",
            "grid_transformer_flow_monthly",
            "ltds_circuit",
            "ltds_transformer_2w",
            "ltds_transformer_3w",
            "ltds_true_peak_demand",
            "ltds_fault_level_3ph",
        ]

        for dataset in datasets:
            dataset_path = self.ukpn_path / dataset
            dataset_path.mkdir(parents=True, exist_ok=True)

        logger.debug(f"UKPN layout created at {self.ukpn_path}")
        return self.ukpn_path

    def get_simbench_network_path(self, network_name: str) -> Path:
        """Get path for specific SimBench network."""
        path = self.simbench_path / network_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_optimise_prime_ws2_path(self) -> Path:
        """Get path for Optimise Prime WS2."""
        path = self.optimise_prime_path / "ws2"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_ukpn_dataset_path(self, dataset_name: str, snapshot_date: str = "") -> Path:
        """Get path for UKPN dataset with optional snapshot date."""
        dataset_path = self.ukpn_path / dataset_name

        if snapshot_date:
            dataset_path = dataset_path / snapshot_date

        dataset_path.mkdir(parents=True, exist_ok=True)
        return dataset_path
