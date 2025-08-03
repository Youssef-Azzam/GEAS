"""Configuration management for Digital Twin Phase 1."""

import os
from pathlib import Path
from typing import Iterable, Optional
from dotenv import load_dotenv
from src.exceptions import ConfigurationError


class Config:
    """Centralized configuration management."""

    def __init__(self):
        """Initialize configuration from environment and defaults."""
        load_dotenv()

        # Project root
        self.project_root = Path(__file__).parent.parent

        # External raw source root
        base_data_path = os.getenv(
            "EXTERNAL_RAW_DATA_ROOT",
            "./data"
        )
        self.external_raw_root = Path(base_data_path)

        # Legacy source paths retained for older phase runners.
        self.optimise_prime_data_path = str(self.external_raw_root)
        self.simbench_base_path = os.path.join(str(self.external_raw_root), "2- SimBench")
        self.ukpn_data_path = os.path.join(str(self.external_raw_root), "3- UKPN")

        # Authoritative numbered source folders for the rebuilt implementation root.
        self.numbered_source_folders = {
            "1- OptimizePrime": {
                "source_system": "optimise_prime",
                "optional": False,
            },
            "2- SimBench": {
                "source_system": "simbench",
                "optional": False,
            },
            "3- UKPN": {
                "source_system": "ukpn",
                "optional": False,
            },
            "4- ACN-Data-Static-main": {
                "source_system": "acn",
                "optional": True,
            },
            "5-Dundee": {
                "source_system": "dundee",
                "optional": False,
            },
        }

        # Raw data lake paths
        self.raw_lake_path = self.project_root / "raw"
        self.optimise_prime_raw = self.raw_lake_path / "optimise_prime"
        self.simbench_raw = self.raw_lake_path / "simbench"
        self.ukpn_raw = self.raw_lake_path / "ukpn"

        # Rebuilt implementation root outputs
        self.implementation_root = self.project_root / "implementation_root"
        self.registry_path = self.implementation_root / "registry"
        self.migration_path = self.implementation_root / "migration"
        self.graph_path = self.implementation_root / "graph"
        self.graph_ukpn_path = self.graph_path / "ukpn"
        self.implementation_reports_path = self.implementation_root / "reports"
        self.implementation_docs_path = self.implementation_root / "docs"

        # Legacy output paths
        self.output_path = self.project_root
        self.logs_path = self.project_root / "logs"
        self.canonical_path = self.project_root / "canonical"
        self.bridge_path = self.project_root / "bridge"
        self.schema_path = self.project_root / "schema"
        self.jobs_path = self.project_root / "jobs"
        self.reports_path = self.project_root / "reports"
        self.erds_path = self.project_root / "erds"
        self.specs_path = self.project_root / "specs"
        self.data_dictionary_path = self.project_root / "data_dictionary"

        # Database
        self.database_url = os.getenv(
            "DATABASE_URL",
            "postgresql://user:password@localhost/digitaltwin"
        )

        # Logging
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

        # Phase 1 metadata
        self.phase = 1
        self.version = "1.0"
        self.snapshot_date = self._get_snapshot_date()

    def _get_snapshot_date(self) -> str:
        """Get current snapshot date in ISO8601 format."""
        from datetime import datetime
        return datetime.utcnow().isoformat()

    @property
    def unit_standards(self) -> dict:
        """Return unit standardization registry."""
        return {
            "power": "kW (active)",
            "reactive_power": "kvar",
            "energy": "kWh",
            "timestamp": "UTC ISO8601",
            "time_resolution": "30-minute canonical (1-minute raw preserved)",
            "voltage": "pu (per-unit, 1.0 = nominal)",
            "impedance": "ohms (per phase)",
        }

    @property
    def access_matrix(self) -> dict:
        """Return access control matrix."""
        return {
            "simbench": {
                "classification": "public_benchmark",
                "access_level": "unrestricted",
                "source": "https://simbench.de/"
            },
            "optimise_prime_ws2": {
                "classification": "public_trial_data",
                "access_level": "restricted_to_project_team",
                "source": "UKPN trial partnership"
            },
            "ukpn_public": {
                "classification": "public_utility",
                "access_level": "portal_login (free tier)",
                "source": "https://ukpowernetworks.opendatasoft.com/"
            },
            "derived": {
                "classification": "project_internal",
                "access_level": "restricted",
                "retention": "indefinite"
            }
        }

    def verify_paths(self) -> bool:
        """Verify that required source paths exist."""
        paths_to_check = [
            (self.optimise_prime_data_path, "Optimise Prime WS2"),
            (self.simbench_base_path, "SimBench"),
            (self.ukpn_data_path, "UKPN"),
        ]

        for path, name in paths_to_check:
            if not os.path.exists(path):
                raise ConfigurationError(f"Source path not found: {name} at {path}")

        return True

    def verify_phase0_paths(
        self,
        selected_source_folders: Iterable[str] | None = None,
        *,
        include_optional: bool = False,
    ) -> bool:
        """Verify that the external raw root and selected numbered folders exist."""
        if not self.external_raw_root.exists():
            raise ConfigurationError(
                f"External raw root not found: {self.external_raw_root}"
            )

        if selected_source_folders is None:
            selected_source_folders = [
                folder_name
                for folder_name, metadata in self.numbered_source_folders.items()
                if include_optional or not metadata.get("optional", False)
            ]

        for folder_name in selected_source_folders:
            folder_path = self.external_raw_root / folder_name
            metadata = self.numbered_source_folders.get(folder_name)
            if metadata is None:
                raise ConfigurationError(f"Unsupported numbered source folder: {folder_name}")
            if folder_path.exists():
                continue
            if metadata.get("optional", False):
                continue
            raise ConfigurationError(f"Required external source folder missing: {folder_path}")

        return True

    def ensure_log_directory(self) -> None:
        """Create log directory only."""
        self.logs_path.mkdir(exist_ok=True, parents=True)

    def ensure_output_directories(self) -> None:
        """Create output directories if they don't exist."""
        for path in [self.logs_path, self.raw_lake_path]:
            path.mkdir(exist_ok=True, parents=True)

    def ensure_phase0_output_directories(self) -> None:
        """Create implementation-root directories for external inventory artifacts."""
        for path in [
            self.logs_path,
            self.implementation_root,
            self.registry_path,
            self.migration_path,
            self.graph_path,
            self.graph_ukpn_path,
            self.implementation_reports_path,
            self.implementation_docs_path,
        ]:
            path.mkdir(exist_ok=True, parents=True)

    def ensure_phase2_graph_output_directories(self) -> None:
        """Create implementation-root directories for rebuilt Phase 2 graph artifacts."""
        for path in [
            self.logs_path,
            self.implementation_root,
            self.graph_path,
            self.graph_ukpn_path,
            self.implementation_reports_path,
            self.implementation_docs_path,
        ]:
            path.mkdir(exist_ok=True, parents=True)

    def ensure_phase2_output_directories(self) -> None:
        """Create all Phase 2 output directories."""
        for path in [
            self.canonical_path,
            self.schema_path,
            self.reports_path,
            self.erds_path,
            self.specs_path,
            self.data_dictionary_path,
        ]:
            path.mkdir(exist_ok=True, parents=True)

    def ensure_phase3_output_directories(self) -> None:
        """Create all Phase 3 output directories."""
        for path in [
            self.bridge_path,
            self.schema_path,
            self.reports_path,
            self.erds_path,
            self.specs_path,
            self.data_dictionary_path,
        ]:
            path.mkdir(exist_ok=True, parents=True)


# Global config instance
_config_instance: Optional[Config] = None


def get_config() -> Config:
    """Get global config instance (singleton)."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance
