from __future__ import annotations

import pandas as pd
import pytest

from implementation_root.solver.opf_ac_ev_contract import (
    OPF_AC_EV_CONTRACT_VERSION,
    SOLVER_STATUS_DETAILS,
    base_label_record,
    empty_frame,
    normalize_hf_path,
    required_columns_by_file,
    validate_energy_accounting,
    validate_frame_columns,
    validate_opf_ac_ev_contract,
    write_empty_contract,
)


def test_empty_contract_writes_all_files_and_validates(tmp_path):
    write_empty_contract(tmp_path, reason="unit_test")

    report = validate_opf_ac_ev_contract(tmp_path, write_report_files=True)

    assert report["pass"] is True
    assert report["contract_version"] == OPF_AC_EV_CONTRACT_VERSION
    for item in report["files"]:
        assert item["exists"] is True
        assert item["missing_columns"] == []


def test_validate_frame_columns_reports_missing_columns():
    frame = pd.DataFrame({"scenario_id": ["s1"]})

    report = validate_frame_columns(frame, "opf_ac_schedule_labels.parquet")

    assert report["pass"] is False
    assert "secondary_area_id" in report["missing_columns"]


def test_status_taxonomy_is_not_collapsed_into_invalid_reason():
    for status in SOLVER_STATUS_DETAILS:
        record = base_label_record(
            scenario_id="scenario",
            secondary_area_id="area",
            scenario_family="family",
            source_root_id="root",
            source_zip_hf_path="prefix\\source.zip",
            formulation_type="all48_radial_branch_flow_socp",
            engine_name="cvxpy_radial_branch_flow_socp",
            solver_status_detail=status,
            invalid_reason="specific detail",
        )

        assert record["solver_status_detail"] == status
        assert record["invalid_reason"] == "specific detail"
        assert record["source_zip_hf_path"] == "prefix/source.zip"


def test_invalid_status_fails_fast():
    with pytest.raises(ValueError):
        base_label_record(
            scenario_id="scenario",
            secondary_area_id="area",
            scenario_family=None,
            source_root_id=None,
            source_zip_hf_path=None,
            formulation_type="all48_radial_branch_flow_socp",
            engine_name="cvxpy_radial_branch_flow_socp",
            solver_status_detail="invalid_reason_bucket",
        )


def test_energy_accounting_detects_bad_schedule_error(tmp_path):
    schedule = empty_frame("opf_ac_schedule_labels.parquet")
    schedule.loc[0, "scenario_id"] = "s1"
    schedule.loc[0, "energy_conservation_error_kwh"] = 0.5
    terminal = empty_frame("opf_ac_terminal_labels.parquet")
    schedule.to_parquet(tmp_path / "opf_ac_schedule_labels.parquet", index=False)
    terminal.to_parquet(tmp_path / "opf_ac_terminal_labels.parquet", index=False)

    report = validate_energy_accounting(tmp_path, tolerance_kwh=1e-3)

    assert report["pass"] is False
    assert report["schedule_bad_count"] == 1


def test_empty_frame_has_required_columns():
    required = required_columns_by_file()

    for file_name, columns in required.items():
        frame = empty_frame(file_name)
        assert list(frame.columns) == list(columns)


def test_normalize_hf_path_is_optional_and_slash_safe():
    assert normalize_hf_path(None) is None
    assert normalize_hf_path("") is None
    assert normalize_hf_path("a\\b\\c.zip") == "a/b/c.zip"
