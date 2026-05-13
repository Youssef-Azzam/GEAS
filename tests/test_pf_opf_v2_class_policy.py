from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from implementation_root.surrogate.pf_opf_v2.class_policy import (
    CLASS_POLICY_VERSION,
    canonical_class_record,
    classes_from_pf_targets,
    stamp_class_policy,
)
from implementation_root.surrogate.pf_opf_v2.temporal_metrics import class_from_pf_targets


def test_canonical_class_policy_assigns_all_primary_subclasses() -> None:
    cases = [
        (1.000, 1.000, 50.0, "SAFE-1"),
        (0.985, 1.000, 50.0, "SAFE-2"),
        (0.971, 1.000, 88.0, "SAFE-3"),
        (0.965, 1.000, 91.0, "NEAR-1"),
        (0.955, 1.000, 95.0, "NEAR-2"),
        (0.951, 1.000, 99.0, "NEAR-3"),
        (0.949, 1.000, 101.0, "VIOLATION-1"),
        (0.935, 1.000, 107.0, "VIOLATION-2"),
        (0.920, 1.000, 115.0, "VIOLATION-3"),
    ]

    for v_min, v_max, loading, expected in cases:
        record = canonical_class_record(v_min, v_max, loading, 50.0, pf_converged=True)
        assert record["primary_subclass"] == expected
        assert record["primary_class_canonical"] == expected.split("-")[0]

    infeasible = canonical_class_record(None, None, None, None, pf_converged=False)
    assert infeasible["primary_class_canonical"] == "INFEASIBLE"
    assert infeasible["primary_subclass"] == "INFEASIBLE"
    assert infeasible["regression_eligible"] is False


def test_temporal_metrics_use_canonical_thermal_near_threshold() -> None:
    classes = class_from_pf_targets(
        np.array([1.0, 1.0, 1.0]),
        np.array([89.0, 90.0, 100.0]),
        np.array([30.0, 30.0, 30.0]),
    )

    assert classes.tolist() == ["SAFE", "NEAR", "VIOLATION"]
    assert classes_from_pf_targets([0.969], [10.0], [10.0]).tolist() == ["NEAR"]


def test_stamp_class_policy_tracks_legacy_disagreement_and_regression_eligibility() -> None:
    labels = pd.DataFrame(
        [
            {
                "primary_class": "SAFE",
                "pf_converged": True,
                "v_min_pu": 0.94,
                "v_max_pu": 1.0,
                "max_line_loading_percent": 10.0,
                "max_trafo_loading_percent": 10.0,
            },
            {
                "primary_class": "SAFE",
                "pf_converged": False,
                "v_min_pu": None,
                "v_max_pu": None,
                "max_line_loading_percent": None,
                "max_trafo_loading_percent": None,
            },
        ]
    )

    stamped = stamp_class_policy(labels)

    assert set(stamped["class_policy_version"]) == {CLASS_POLICY_VERSION}
    assert stamped.loc[0, "primary_class_canonical"] == "VIOLATION"
    assert bool(stamped.loc[0, "canonical_policy_disagrees"]) is True
    assert bool(stamped.loc[0, "false_safe_versus_canonical"]) is True
    assert stamped.loc[1, "primary_class_canonical"] == "INFEASIBLE"
    assert bool(stamped.loc[1, "regression_eligible"]) is False


def test_class_policy_imports_from_compact_kaggle_bundle_without_config(tmp_path: Path) -> None:
    """Kaggle scenario bundles only need class_policy, not training config."""

    project_root = Path(__file__).resolve().parents[1]
    files = [
        "implementation_root/__init__.py",
        "implementation_root/solver/__init__.py",
        "implementation_root/solver/stress_score.py",
        "implementation_root/surrogate/__init__.py",
        "implementation_root/surrogate/pf_opf_v2/__init__.py",
        "implementation_root/surrogate/pf_opf_v2/class_policy.py",
    ]
    for rel_path in files:
        source = project_root / rel_path
        destination = tmp_path / rel_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            destination.touch()
            continue
        shutil.copy2(source, destination)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from implementation_root.surrogate.pf_opf_v2.class_policy "
                "import CLASS_POLICY_VERSION; print(CLASS_POLICY_VERSION)"
            ),
        ],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert CLASS_POLICY_VERSION in result.stdout
