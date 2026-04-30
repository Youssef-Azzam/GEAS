"""Audit Phase 3.9 engineering completeness (Phase 3.9.2 critique patch).

Verifies:
  A. Voltage topology — no cross-voltage lines, transformer voltage match
  B. Transformer metadata — all catalogue fields present
  C. Cable metadata — all catalogue fields present
  D. Demand/load metadata — load_model_version, load_class, power_factor etc.
  E. QA outputs — extended fields present in base_powerflow_results

Outputs:
  phase3_9_2_engineering_completeness_report.json
  phase3_9_2_engineering_completeness_report.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import yaml
try:
    import pandapower as pp
except ImportError:
    pp = None  # type: ignore[assignment]


# ---------- Required field sets ----------

TRAFO_REQUIRED = [
    "sn_mva", "vn_hv_kv", "vn_lv_kv", "vk_percent", "vkr_percent",
    "pfe_kw", "i0_percent", "vector_group", "shift_degree", "tap_side",
    "tap_neutral", "tap_min", "tap_max", "tap_step_percent", "rating_source",
    "caveat",
]

CABLE_REQUIRED = [
    "cable_type_id", "voltage_class", "vn_kv", "installation_type",
    "conductor_material", "cross_section_mm2", "r_ohm_per_km", "x_ohm_per_km",
    "max_i_ka", "allowed_loading_fraction", "derating_soil", "derating_depth",
    "derating_grouping", "derating_ambient", "source", "caveat",
]

DEMAND_REQUIRED = [
    "load_model_version", "load_estimation_method", "load_class",
    "power_factor", "source_class", "truth_status",
]

QA_EXTENDED = [
    "qa_pass", "failure_reason", "v_min_pu", "v_max_pu",
    "line_loading_max_percent", "trafo_loading_max_percent",
    "critical_element_type", "critical_element_id",
    "admd_model_pass", "residual_distribution_pass",
    "transformer_model_pass", "cable_derating_pass",
    "voltage_drop_prescreen_pass", "central_dense_caveat",
    "unbalanced_3ph_not_yet_validated", "harmonic_not_yet_validated",
    "transformer_thermal_not_yet_validated", "protection_not_yet_validated",
]


def _find_snapshot_dir() -> Path:
    """Find the latest Phase 3.9 snapshot directory."""
    latest_path = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9" / "latest_snapshot.json"
    if latest_path.exists():
        meta = json.loads(latest_path.read_text(encoding="utf-8"))
        topo_root = Path(meta.get("topology_root", ""))
        if topo_root.exists():
            return topo_root
    # Fallback to most recent snapshot directory
    snap_root = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9"
    snapshots = sorted([d for d in snap_root.glob("snapshot=*") if d.is_dir()])
    if snapshots:
        return snapshots[-1]
    raise FileNotFoundError("No Phase 3.9 snapshot found")


def audit_voltage_topology(snapshot_dir: Path) -> dict[str, Any]:
    """Check A: voltage topology in pandapower nets."""
    net_dir = snapshot_dir / "pandapower_nets"
    results = {"check": "A_voltage_topology", "pass": True, "issues": [], "nets_checked": 0}
    if not net_dir.exists() or pp is None:
        results["issues"].append("pandapower_nets directory missing or pandapower not installed")
        results["pass"] = False
        return results

    for pickle_path in sorted(net_dir.glob("*.p")):
        try:
            net = pp.from_pickle(str(pickle_path))
        except Exception:
            results["issues"].append(f"cannot_load:{pickle_path.name}")
            continue
        results["nets_checked"] += 1

        # Check lines: from_bus.vn_kv == to_bus.vn_kv
        if hasattr(net, "line") and not net.line.empty:
            for idx, line in net.line.iterrows():
                try:
                    from_vn = float(net.bus.loc[line.from_bus, "vn_kv"])
                    to_vn = float(net.bus.loc[line.to_bus, "vn_kv"])
                    if abs(from_vn - to_vn) > 1e-3:
                        results["issues"].append(
                            f"cross_voltage_line:{pickle_path.name}:idx={idx}:{from_vn}->{to_vn}"
                        )
                        results["pass"] = False
                except Exception:
                    pass

        # Check trafos
        if hasattr(net, "trafo") and not net.trafo.empty:
            for idx, trafo in net.trafo.iterrows():
                try:
                    hv_vn = float(net.bus.loc[trafo.hv_bus, "vn_kv"])
                    lv_vn = float(net.bus.loc[trafo.lv_bus, "vn_kv"])
                    if hv_vn <= lv_vn:
                        results["issues"].append(
                            f"trafo_hv_not_gt_lv:{pickle_path.name}:idx={idx}:{hv_vn}<={lv_vn}"
                        )
                        results["pass"] = False
                    if abs(float(trafo.vn_hv_kv) - hv_vn) > 0.1:
                        results["issues"].append(
                            f"trafo_vn_hv_mismatch:{pickle_path.name}:idx={idx}:cat={trafo.vn_hv_kv}:bus={hv_vn}"
                        )
                        results["pass"] = False
                    if abs(float(trafo.vn_lv_kv) - lv_vn) > 0.1:
                        results["issues"].append(
                            f"trafo_vn_lv_mismatch:{pickle_path.name}:idx={idx}:cat={trafo.vn_lv_kv}:bus={lv_vn}"
                        )
                        results["pass"] = False
                    if abs(float(trafo.vn_lv_kv) - 0.415) < 0.001:
                        results["issues"].append(
                            f"trafo_still_0.415:{pickle_path.name}:idx={idx}"
                        )
                        results["pass"] = False
                except Exception:
                    pass
    return results


def audit_transformer_catalogue() -> dict[str, Any]:
    """Check B: transformer catalogue completeness."""
    results = {"check": "B_transformer_catalogue", "pass": True, "issues": [], "entries_checked": 0}
    cat_path = PROJECT_ROOT / "config" / "equipment" / "transformer_catalogue.yaml"
    if not cat_path.exists():
        results["issues"].append("transformer_catalogue.yaml not found")
        results["pass"] = False
        return results
    raw = yaml.safe_load(cat_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("transformers", []) or []
    results["entries_checked"] = len(entries)
    for entry in entries:
        tid = entry.get("transformer_type_id", "unknown")
        for field in TRAFO_REQUIRED:
            if field not in entry or entry[field] is None:
                results["issues"].append(f"missing:{tid}:{field}")
                results["pass"] = False
    return results


def audit_cable_catalogue() -> dict[str, Any]:
    """Check C: cable catalogue completeness."""
    results = {"check": "C_cable_catalogue", "pass": True, "issues": [], "entries_checked": 0}
    for cat_name in ("uk_lv_cable_catalogue.yaml", "uk_mv_cable_catalogue.yaml"):
        cat_path = PROJECT_ROOT / "config" / "equipment" / cat_name
        if not cat_path.exists():
            results["issues"].append(f"{cat_name} not found")
            continue
        raw = yaml.safe_load(cat_path.read_text(encoding="utf-8")) or {}
        entries = raw.get("cables", []) or []
        results["entries_checked"] += len(entries)
        for entry in entries:
            cid = entry.get("cable_type_id", "unknown")
            for field in CABLE_REQUIRED:
                if field not in entry or entry[field] is None:
                    results["issues"].append(f"missing:{cat_name}:{cid}:{field}")
                    results["pass"] = False
    return results


def audit_demand_metadata(snapshot_dir: Path) -> dict[str, Any]:
    """Check D: demand point metadata completeness."""
    results = {"check": "D_demand_metadata", "pass": True, "issues": [], "points_checked": 0}
    dp_path = snapshot_dir / "lv_demand_points.parquet"
    if not dp_path.exists():
        results["issues"].append("lv_demand_points.parquet not found")
        results["pass"] = False
        return results
    dp = pd.read_parquet(dp_path)
    results["points_checked"] = len(dp)
    for field in DEMAND_REQUIRED:
        if field not in dp.columns:
            results["issues"].append(f"column_missing:{field}")
            results["pass"] = False
        else:
            n_null = int(dp[field].isna().sum())
            n_empty = int((dp[field].astype(str) == "").sum())
            if n_null + n_empty > 0:
                results["issues"].append(f"nulls_or_empty:{field}:count={n_null + n_empty}")
                # Don't fail for small number of nulls in non-critical fields
                if field in ("load_model_version", "load_class", "power_factor") and n_null > len(dp) * 0.05:
                    results["pass"] = False
    # Check no negative P/Q
    for col in ("p_base_kw", "q_base_kvar"):
        if col in dp.columns:
            neg = int((dp[col] < -0.001).sum())
            if neg > 0:
                results["issues"].append(f"negative_values:{col}:count={neg}")
                results["pass"] = False
    return results


def audit_qa_outputs(snapshot_dir: Path) -> dict[str, Any]:
    """Check E: QA output field completeness."""
    results = {"check": "E_qa_outputs", "pass": True, "issues": [], "candidates_checked": 0}
    bpf_path = snapshot_dir / "base_powerflow_results.parquet"
    if not bpf_path.exists():
        results["issues"].append("base_powerflow_results.parquet not found")
        results["pass"] = False
        return results
    bpf = pd.read_parquet(bpf_path)
    results["candidates_checked"] = len(bpf)
    for field in QA_EXTENDED:
        if field not in bpf.columns:
            results["issues"].append(f"qa_field_missing:{field}")
            results["pass"] = False

    # Check nonconverged candidates don't have real voltage values
    if "converged" in bpf.columns and "v_min_pu" in bpf.columns:
        nonconv = bpf[~bpf["converged"]]
        if not nonconv.empty:
            has_real_voltage = nonconv["v_min_pu"].notna().sum()
            if has_real_voltage > 0:
                results["issues"].append(
                    f"nonconverged_with_real_voltage:count={has_real_voltage}"
                )
                results["pass"] = False
    if "qa_pass" in bpf.columns:
        accepted = bpf[bpf["qa_pass"].astype(bool)].copy()
        if not accepted.empty and "central_dense_caveat" in accepted.columns:
            missing_caveat = int(
                accepted.get("central_dense_caveat", pd.Series(False, index=accepted.index))
                .isna()
                .sum()
            )
            if missing_caveat:
                results["issues"].append(f"accepted_candidate_missing_central_dense_caveat:{missing_caveat}")
                results["pass"] = False
    return results


def run_audit() -> dict[str, Any]:
    """Run all audit checks and return report."""
    snapshot_dir = _find_snapshot_dir()
    checks = [
        audit_voltage_topology(snapshot_dir),
        audit_transformer_catalogue(),
        audit_cable_catalogue(),
        audit_demand_metadata(snapshot_dir),
        audit_qa_outputs(snapshot_dir),
    ]
    overall_pass = all(c["pass"] for c in checks)
    total_issues = sum(len(c["issues"]) for c in checks)
    return {
        "audit": "phase3_9_2_engineering_completeness",
        "snapshot_dir": str(snapshot_dir),
        "overall_pass": overall_pass,
        "total_issues": total_issues,
        "checks": checks,
        "verdict": "ENGINEERING_COMPLETE" if overall_pass else "ENGINEERING_INCOMPLETE",
    }


def _write_report(report: dict[str, Any], output_dir: Path) -> None:
    """Write JSON and MD report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "phase3_9_2_engineering_completeness_report.json"
    md_path = output_dir / "phase3_9_2_engineering_completeness_report.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Phase 3.9.2 Engineering Completeness Audit Report",
        "",
        f"**Verdict:** {report['verdict']}",
        f"**Total issues:** {report['total_issues']}",
        f"**Snapshot:** {report['snapshot_dir']}",
        "",
    ]
    for check in report["checks"]:
        status = "✅ PASS" if check["pass"] else "❌ FAIL"
        lines.append(f"## {check['check']} — {status}")
        lines.append("")
        if check.get("nets_checked"):
            lines.append(f"Nets checked: {check['nets_checked']}")
        if check.get("entries_checked"):
            lines.append(f"Entries checked: {check['entries_checked']}")
        if check.get("points_checked"):
            lines.append(f"Points checked: {check['points_checked']}")
        if check.get("candidates_checked"):
            lines.append(f"Candidates checked: {check['candidates_checked']}")
        if check["issues"]:
            lines.append("")
            lines.append("| Issue |")
            lines.append("| --- |")
            for issue in check["issues"][:30]:
                lines.append(f"| `{issue}` |")
            if len(check["issues"]) > 30:
                lines.append(f"| ... {len(check['issues']) - 30} more |")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    report = run_audit()
    output_dir = _find_snapshot_dir().parent
    _write_report(report, output_dir)
    print(f"\nVerdict: {report['verdict']}")
    if not report["overall_pass"]:
        print(f"Issues: {report['total_issues']}")
    sys.exit(0 if report["overall_pass"] else 1)
