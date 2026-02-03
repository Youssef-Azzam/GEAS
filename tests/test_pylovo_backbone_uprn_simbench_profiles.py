from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation_root.scenario_factory.pylovo_backbone_uprn_simbench_scenarios import _build_manifest
from implementation_root.topology.phase3_9.pylovo_backbone_uprn_simbench_profiles import (
    ProfileConfig,
    assert_no_raw_simbench_magnitude_use,
    build_profile_library,
)


def test_simbench_profiles_normalize_to_unit_peak(tmp_path):
    source = pd.DataFrame(
        {
            "time": ["01.01.2016 00:00", "01.01.2016 00:15", "01.01.2016 00:30", "01.01.2016 00:45"],
            "H0-A_pload": [2.0, 4.0, 8.0, 4.0],
            "H0-A_qload": [1.0, 2.0, 4.0, 2.0],
        }
    )
    source_path = tmp_path / "loadprofile.parquet"
    source.to_parquet(source_path, index=False)

    library, report = build_profile_library(
        loadprofile_path=source_path,
        output_root=tmp_path,
        config=ProfileConfig(solver_resolution_minutes=30, normalization_method="unit_peak"),
    )

    assert report["profile_count"] == 1
    assert library["p_shape"].max() == 1.0
    assert library["q_shape"].max() == 1.0
    assert bool(report["uses_raw_simbench_magnitudes_as_uk_demand"]) is False


def test_raw_simbench_magnitudes_are_not_used_as_uk_demand():
    terminals = pd.DataFrame(
        {
            "service_terminal_id": ["t1"],
            "p_base_kw": [0.75],
        }
    )
    base_ts = pd.DataFrame(
        {
            "service_terminal_id": ["t1", "t1"],
            "p_kw": [0.0, 0.75],
        }
    )
    assert_no_raw_simbench_magnitude_use(base_ts, terminals)


def test_production_proxy_and_stress_training_are_disjoint():
    manifest = _build_manifest(["phase3_9_secondary_area:LPN-S000000006008"], timesteps=48)
    assert not (manifest["production_proxy"] & manifest["stress_training"]).any()
    assert (manifest["production_proxy"] | manifest["stress_training"]).all()
