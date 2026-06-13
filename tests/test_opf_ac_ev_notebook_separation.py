from __future__ import annotations

from pathlib import Path

from implementation_root.surrogate.opf_ac_ev.training import (
    SCENARIO_FEATURE_CANDIDATES,
    SCENARIO_TARGETS,
    TERMINAL_FEATURE_CANDIDATES,
    TERMINAL_TARGET,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_SOURCE = PROJECT_ROOT / "implementation_root" / "surrogate" / "opf_ac_ev" / "training.py"
INTAKE_SOURCE = PROJECT_ROOT / "scripts" / "build_kaggle_opf_ac_ev_label_package.py"


def _source_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_public_training_module_has_no_hf_download_or_embedded_token_logic():
    text = _source_text(TRAINING_SOURCE)

    forbidden = [
        "HF_TOKEN",
        "HF_REPO_ID",
        "HF_PATH_PREFIX",
        "list_hf_opf_ac_ev_zips",
        "download_hf_zips",
        "extract_zip_overlays",
        "DOWNLOAD_FROM_HF",
        "hf_hub_download",
    ]
    assert all(token not in text for token in forbidden)
    assert "train_opf_ac_ev_surrogate_models" in text
    assert "safe_feature_columns" in text
    assert set(SCENARIO_FEATURE_CANDIDATES).isdisjoint(SCENARIO_TARGETS)
    assert TERMINAL_TARGET not in TERMINAL_FEATURE_CANDIDATES


def test_public_intake_builder_requires_runtime_credentials():
    text = _source_text(INTAKE_SOURCE)

    assert "HF_TOKEN" in text
    assert "opf_ac_ev_labels_v1" in text
    assert 'HF_WORKER_TOKEN_ENV = "HF_TOKEN"' in text
    assert 'os.environ.get("{HF_WORKER_TOKEN_ENV}", "")' in text
    assert "GEAS_KAGGLE_ACCOUNTS_FILE" in text
    assert "hf_" + ("a" * 20) not in text
    assert "train_opf_ac_ev_surrogate_models" not in text
