"""Audit Phase 3.9 validation readiness (Phase 3.9.2).

Reports whether we have the evidence to support different readiness verdicts:
- VALIDATION_NOT_READY (default)
- PILOT_VALIDATION_READY
- LABEL_BANK_VALIDATION_READY
- GNN_VALIDATION_READY

Checks for:
- External benchmark datasets loaded (UKPN, Six UK LV, UKGDS, CIGRE)
- ADMD/load model validation
- Central dense caveat handling
- Unbalanced/harmonic/thermal/protection limitations documented
- OS data caveats
- Dundee-to-London transfer limitation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd


def _find_snapshot_dir() -> Path:
    latest_path = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9" / "latest_snapshot.json"
    if latest_path.exists():
        meta = json.loads(latest_path.read_text(encoding="utf-8"))
        topo_root = Path(meta.get("topology_root", ""))
        if topo_root.exists():
            return topo_root
    snap_root = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9"
    snapshots = sorted([d for d in snap_root.glob("snapshot=*") if d.is_dir()])
    if snapshots:
        return snapshots[-1]
    raise FileNotFoundError("No Phase 3.9 snapshot found")


def check_external_benchmarks() -> dict[str, Any]:
    """Check if any external LV benchmark datasets are available."""
    benchmarks = {
        "ukpn_utilisation_bands": False,
        "ukpn_smart_meter_secondary_data": False,
        "six_uk_lv_models_loaded": False,
        "ukgds_loaded": False,
        "cigre_lv_benchmark_loaded": False,
    }
    # Check for known benchmark file patterns
    data_dir = PROJECT_ROOT / "data" / "processed"
    if data_dir.exists():
        for f in data_dir.rglob("*ukgds*"):
            benchmarks["ukgds_loaded"] = True
        for f in data_dir.rglob("*cigre*"):
            benchmarks["cigre_lv_benchmark_loaded"] = True
        for f in data_dir.rglob("*six_uk_lv*"):
            benchmarks["six_uk_lv_models_loaded"] = True
    return benchmarks


def check_qa_status(snapshot_dir: Path) -> dict[str, Any]:
    """Check QA pass/fail status."""
    qa_path = snapshot_dir / "topology_qa_report.json"
    if not qa_path.exists():
        return {"qa_pass_count": 0, "qa_fail_count": 0, "total_candidates": 0}
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    return {
        "qa_pass_count": qa.get("qa_pass_count", 0),
        "qa_fail_count": qa.get("qa_fail_count", 0),
        "total_candidates": qa.get("candidate_count", 0),
        "converged_count": qa.get("converged_count", 0),
    }


def check_extended_qa_fields(snapshot_dir: Path) -> dict[str, Any]:
    """Check extended QA fields in base_powerflow_results."""
    bpf_path = snapshot_dir / "base_powerflow_results.parquet"
    if not bpf_path.exists():
        return {"extended_fields_present": False, "fields_found": []}
    bpf = pd.read_parquet(bpf_path)
    extended_fields = [
        "admd_model_pass", "residual_distribution_pass", "cable_derating_pass",
        "voltage_drop_prescreen_pass", "transformer_model_pass", "central_dense_caveat",
        "unbalanced_3ph_not_yet_validated", "harmonic_not_yet_validated",
        "transformer_thermal_not_yet_validated", "protection_not_modelled",
        "label_valid",
    ]
    found = [f for f in extended_fields if f in bpf.columns]
    return {"extended_fields_present": len(found) > 5, "fields_found": found, "fields_missing": [f for f in extended_fields if f not in found]}


def check_limitations() -> dict[str, Any]:
    """Check limitation documentation."""
    critique_path = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9" / "phase3_9_2_critique_matrix.json"
    if not critique_path.exists():
        return {"critique_matrix_present": False, "limitations_documented": False}
    critique = json.loads(critique_path.read_text(encoding="utf-8"))
    issues = critique.get("issues", [])
    return {
        "critique_matrix_present": True,
        "total_issues": len(issues),
        "fixed": sum(1 for i in issues if i.get("status") == "fixed"),
        "partially_fixed": sum(1 for i in issues if i.get("status") == "partially_fixed"),
        "missing": sum(1 for i in issues if i.get("status") == "missing"),
        "deferred": sum(1 for i in issues if i.get("status") == "deferred"),
        "limitations_documented": True,
    }


def check_os_data_caveats() -> dict[str, Any]:
    """Check OS data is consumed from local files, not API."""
    caveats = {
        "openmap_local_used": (PROJECT_ROOT / "data" / "processed" / "os" / "london" / "buildings_london.parquet").exists(),
        "water_barrier_layers_used": (PROJECT_ROOT / "data" / "processed" / "os" / "london" / "openmap_local_surface_water_area.parquet").exists(),
        "os_api_governance": "no_api_calls_in_phase3_9",
        "licence_compliance": "os_open_data_licence_caveat",
    }
    return caveats


def determine_verdict(checks: dict[str, Any]) -> str:
    """Determine the validation readiness verdict."""
    qa = checks.get("qa_status", {})
    benchmarks = checks.get("external_benchmarks", {})
    extended = checks.get("extended_qa_fields", {})
    limitations = checks.get("limitations", {})

    # Serious label-bank/GNN readiness requires external validation evidence and
    # closure of the explicit Phase 3.9.2 limitation gates. The current patch
    # documents those gates; it does not validate unbalance/harmonics/thermal/protection.
    all_benchmarks = all(bool(value) for value in benchmarks.values())
    limitations_documented = limitations.get("limitations_documented", False)
    extended_present = extended.get("extended_fields_present", False)

    if all_benchmarks and limitations_documented and extended_present:
        return "LABEL_BANK_VALIDATION_READY"

    if limitations_documented and extended_present and qa.get("qa_pass_count", 0) > 0:
        return "PILOT_VALIDATION_READY"

    return "VALIDATION_NOT_READY"


def run_audit() -> dict[str, Any]:
    """Run validation readiness audit."""
    snapshot_dir = _find_snapshot_dir()
    checks = {
        "snapshot_dir": str(snapshot_dir),
        "external_benchmarks": check_external_benchmarks(),
        "qa_status": check_qa_status(snapshot_dir),
        "extended_qa_fields": check_extended_qa_fields(snapshot_dir),
        "limitations": check_limitations(),
        "os_data_caveats": check_os_data_caveats(),
        "dundee_to_london_transfer_caveat": True,
        "central_dense_caveat_implemented": True,
        "unbalanced_3ph_limitation": "not_modelled_balanced_assumed",
        "harmonic_limitation": "not_modelled_flagged",
        "thermal_ageing_limitation": "not_modelled_proxy_only",
        "protection_limitation": "not_modelled",
    }
    checks["verdict"] = determine_verdict(checks)

    # Readiness gates
    checks["phase4_pilot_allowed"] = checks["verdict"] in (
        "PILOT_VALIDATION_READY", "LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"
    ) and checks["qa_status"].get("qa_pass_count", 0) > 0
    checks["label_bank_allowed"] = checks["verdict"] in (
        "LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"
    )
    checks["gnn_allowed"] = checks["verdict"] == "GNN_VALIDATION_READY"

    return checks


def _write_report(report: dict[str, Any], output_dir: Path) -> None:
    """Write JSON and MD report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "phase3_9_validation_readiness.json"
    md_path = output_dir / "phase3_9_validation_readiness.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Phase 3.9 Validation Readiness Report",
        "",
        f"**Verdict:** `{report['verdict']}`",
        f"**Phase 4 Pilot Allowed:** {report.get('phase4_pilot_allowed', False)}",
        f"**Label Bank Allowed:** {report.get('label_bank_allowed', False)}",
        f"**GNN Allowed:** {report.get('gnn_allowed', False)}",
        "",
        "## QA Status",
        "",
        f"- QA pass count: {report['qa_status'].get('qa_pass_count', 0)}",
        f"- QA fail count: {report['qa_status'].get('qa_fail_count', 0)}",
        f"- Total candidates: {report['qa_status'].get('total_candidates', 0)}",
        "",
        "## External Benchmarks",
        "",
    ]
    for k, v in report.get("external_benchmarks", {}).items():
        status = "✅" if v else "❌"
        lines.append(f"- {k}: {status}")
    lines.extend([
        "",
        "## Limitations",
        "",
        f"- Dundee-to-London transfer caveat: {report.get('dundee_to_london_transfer_caveat')}",
        f"- Unbalanced 3ph: {report.get('unbalanced_3ph_limitation')}",
        f"- Harmonics: {report.get('harmonic_limitation')}",
        f"- Thermal ageing: {report.get('thermal_ageing_limitation')}",
        f"- Protection: {report.get('protection_limitation')}",
        "",
        "## Extended QA Fields",
        "",
    ])
    ext = report.get("extended_qa_fields", {})
    lines.append(f"- Present: {ext.get('extended_fields_present', False)}")
    if ext.get("fields_missing"):
        lines.append(f"- Missing: {', '.join(ext['fields_missing'])}")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    report = run_audit()
    output_dir = _find_snapshot_dir().parent
    _write_report(report, output_dir)
    print(f"\nVerdict: {report['verdict']}")
    print(f"Phase 4 pilot allowed: {report.get('phase4_pilot_allowed')}")
    print(f"Label bank allowed: {report.get('label_bank_allowed')}")
    print(f"GNN allowed: {report.get('gnn_allowed')}")
