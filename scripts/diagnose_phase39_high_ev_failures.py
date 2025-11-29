from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PHASE39_ROOT = Path("implementation_root/topology/phase3_9")
OUTPUT_JSON = PHASE39_ROOT / "high_ev_failure_diagnosis.json"
OUTPUT_MD = PHASE39_ROOT / "high_ev_failure_diagnosis.md"


def main() -> None:
    snapshot_dir = _latest_high_ev_snapshot()
    base = pd.read_parquet(snapshot_dir / "base_powerflow_results.parquet")
    candidates = pd.read_parquet(snapshot_dir / "topology_candidates.parquet")
    containers = pd.read_parquet(snapshot_dir / "secondary_area_containers.parquet")
    demands = pd.read_parquet(snapshot_dir / "lv_demand_points.parquet")

    selected_area_ids = sorted(candidates["secondary_area_id"].dropna().astype(str).unique().tolist())
    selected_containers = containers[containers["secondary_area_id"].astype(str).isin(selected_area_ids)].copy()
    selected_demands = demands[demands["secondary_area_id"].astype(str).isin(selected_area_ids)].copy()
    for column in ["p_base_kw", "q_base_kvar", "p_ev_capacity_kw"]:
        if column in selected_demands.columns:
            selected_demands[column] = pd.to_numeric(selected_demands[column], errors="coerce").fillna(0.0)

    merged = candidates.merge(base, on=["topology_candidate_id", "secondary_area_id"], how="left")
    merged["qa_pass"] = merged.get("qa_pass", False).fillna(False).astype(bool)
    merged["failure_reason"] = merged.get("failure_reason", "").fillna("").astype(str)
    merged["solver_status"] = merged.get("solver_status", "").fillna("").astype(str)

    classifications = merged.apply(_classify_failure, axis=1, result_type="expand")
    classified = pd.concat([merged, classifications], axis=1)
    area_summaries = _area_summaries(selected_containers, selected_demands, classified)

    diagnosis = {
        "artifact": "high_ev_failure_diagnosis",
        "source_snapshot_id": snapshot_dir.name.removeprefix("snapshot="),
        "source_snapshot_dir": str(snapshot_dir),
        "candidate_count": int(len(classified)),
        "qa_pass_count": int(classified["qa_pass"].sum()),
        "qa_fail_count": int((~classified["qa_pass"]).sum()),
        "selected_secondary_area_count": len(selected_area_ids),
        "failure_class_counts": _failure_class_counts(classified),
        "root_cause_summary": _root_cause_summary(classified, area_summaries),
        "area_summaries": area_summaries,
        "candidate_failures": _records(
            classified[
                [
                    "topology_candidate_id",
                    "secondary_area_id",
                    "candidate_type",
                    "qa_pass",
                    "solver_status",
                    "failure_reason",
                    "failure_classes",
                    "need_dedicated_mv_lv_transformer",
                    "need_area_splitting",
                    "need_reinforcement_candidate",
                ]
            ]
        ),
    }
    OUTPUT_JSON.write_text(json.dumps(_clean(diagnosis), indent=2, allow_nan=False), encoding="utf-8")
    OUTPUT_MD.write_text(_markdown(diagnosis), encoding="utf-8")
    print(json.dumps({k: diagnosis[k] for k in ["source_snapshot_id", "candidate_count", "qa_pass_count", "qa_fail_count"]}, indent=2))


def _latest_high_ev_snapshot() -> Path:
    candidates = []
    for path in PHASE39_ROOT.glob("snapshot=phase39_2_high_ev*"):
        if (path / "base_powerflow_results.parquet").exists():
            candidates.append(path)
    if not candidates:
        for path in PHASE39_ROOT.glob("snapshot=*high_ev*"):
            if (path / "base_powerflow_results.parquet").exists():
                candidates.append(path)
    if not candidates:
        raise FileNotFoundError("No high_public_ev Phase 3.9 output snapshot found.")
    return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]


def _classify_failure(row: pd.Series) -> dict[str, Any]:
    reason = str(row.get("failure_reason", "") or "")
    status = str(row.get("solver_status", "") or "")
    classes = set()
    if "trafo_loading" in reason:
        classes.add("transformer_overload")
    if "line_loading" in reason:
        classes.add("lv_line_overload")
    if "service" in str(row.get("critical_element_id", "")).lower():
        classes.add("service_overload")
    if "v_min" in reason or "voltage" in reason:
        classes.add("low_voltage")
    if "nonconverged" in status or "powerflow_not_converged" in reason:
        classes.add("nonconvergence")
    if bool(row.get("central_dense_caveat", False) or row.get("central_london_like", False)):
        classes.add("central_dense_meshed_caveat")
    if int(row.get("public_ev_count", 0) or 0) >= 20:
        classes.add("too_many_ev_stations_assigned_to_one_secondary")
    estimated_p_kw = float(row.get("estimated_p_kw", 0.0) or 0.0)
    onan_kva = float(row.get("onan_kva_total", 0.0) or 0.0)
    if onan_kva > 0 and estimated_p_kw > onan_kva * 1.5:
        classes.add("need_dedicated_mv_lv_transformer")
        classes.add("need_area_splitting")
        classes.add("need_reinforcement_candidate")
    if not classes and not bool(row.get("qa_pass", False)):
        classes.add("other")
    return {
        "failure_classes": sorted(classes),
        "need_dedicated_mv_lv_transformer": "need_dedicated_mv_lv_transformer" in classes,
        "need_area_splitting": "need_area_splitting" in classes,
        "need_reinforcement_candidate": "need_reinforcement_candidate" in classes,
    }


def _area_summaries(containers: pd.DataFrame, demands: pd.DataFrame, classified: pd.DataFrame) -> list[dict[str, Any]]:
    by_type = (
        demands.groupby(["secondary_area_id", "demand_type"], dropna=False)
        .agg(
            demand_point_count=("demand_point_id", "count"),
            p_base_kw=("p_base_kw", "sum"),
            q_base_kvar=("q_base_kvar", "sum"),
            p_ev_capacity_kw=("p_ev_capacity_kw", "sum"),
        )
        .reset_index()
    )
    rows = []
    for _, area in containers.sort_values("public_ev_count", ascending=False).iterrows():
        area_id = str(area["secondary_area_id"])
        area_failures = classified[classified["secondary_area_id"].astype(str).eq(area_id)]
        demand_rows = by_type[by_type["secondary_area_id"].astype(str).eq(area_id)]
        total_base_kw = float(demand_rows["p_base_kw"].sum()) if not demand_rows.empty else 0.0
        onan = float(pd.to_numeric(pd.Series([area.get("onan_kva_total")]), errors="coerce").fillna(0.0).iloc[0])
        rows.append(
            {
                "secondary_area_id": area_id,
                "public_ev_count": int(area.get("public_ev_count", 0) or 0),
                "customer_count": _num(area.get("customer_count")),
                "uprn_count": _num(area.get("uprn_count")),
                "building_count": _num(area.get("building_count")),
                "onan_kva_total": onan,
                "base_demand_kw": total_base_kw,
                "base_kw_to_onan_kva_ratio": total_base_kw / onan if onan > 0 else None,
                "transformer_rating_source": str(area.get("transformer_rating_source", "")),
                "central_dense_caveat": bool(area.get("central_london_like", False) or area.get("meshed_lv_required_review", False)),
                "review_required": bool(area.get("review_required", False)),
                "qa_pass_candidate_count": int(area_failures["qa_pass"].sum()) if not area_failures.empty else 0,
                "qa_fail_candidate_count": int((~area_failures["qa_pass"]).sum()) if not area_failures.empty else 0,
                "dominant_failure_classes": sorted(
                    {
                        failure
                        for failures in area_failures.get("failure_classes", pd.Series(dtype=object))
                        for failure in (failures or [])
                    }
                ),
                "demand_by_type": _records(demand_rows.drop(columns=["secondary_area_id"])),
            }
        )
    return rows


def _failure_class_counts(classified: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for failures in classified["failure_classes"]:
        for failure in failures:
            counts[failure] = counts.get(failure, 0) + 1
    return dict(sorted(counts.items()))


def _root_cause_summary(classified: pd.DataFrame, area_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "all_candidates_nonconverged": bool(classified["solver_status"].astype(str).str.contains("nonconverged").all()),
        "all_selected_areas_central_dense": bool(all(row["central_dense_caveat"] for row in area_summaries)),
        "max_public_ev_count": max((row["public_ev_count"] for row in area_summaries), default=0),
        "max_base_kw_to_onan_kva_ratio": max(
            (row["base_kw_to_onan_kva_ratio"] or 0.0 for row in area_summaries),
            default=0.0,
        ),
        "engineering_interpretation": (
            "The previous high-EV path selected dense central areas with many EV stations and "
            "base demand far above observed/area transformer ratings. Existing-grid RNM-lite candidates "
            "therefore failed as nonconverged power flows. These areas need a separate reinforcement "
            "study lane with dedicated/parallel MV-LV transformer equivalents, area splitting, and "
            "explicit non-production label semantics."
        ),
    }


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [_clean(row) for row in frame.to_dict(orient="records")]


def _num(value: Any) -> float | None:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(parsed) else float(parsed)


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(_clean(k)): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _markdown(diagnosis: dict[str, Any]) -> str:
    lines = [
        "# High Public-EV Phase 3.9 Failure Diagnosis",
        "",
        f"- Source snapshot: `{diagnosis['source_snapshot_id']}`",
        f"- Candidates: {diagnosis['candidate_count']}",
        f"- QA pass: {diagnosis['qa_pass_count']}",
        f"- QA fail: {diagnosis['qa_fail_count']}",
        f"- Selected areas: {diagnosis['selected_secondary_area_count']}",
        "",
        "## Failure Classes",
        "",
    ]
    for failure, count in diagnosis["failure_class_counts"].items():
        lines.append(f"- `{failure}`: {count}")
    lines.extend(
        [
            "",
            "## Root Cause",
            "",
            diagnosis["root_cause_summary"]["engineering_interpretation"],
            "",
            "## Area Summary",
            "",
            "| Secondary area | EV count | Base kW | ONAN kVA | Base/ONAN | Central dense | QA pass | QA fail | Dominant failure classes |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for row in diagnosis["area_summaries"]:
        ratio = row["base_kw_to_onan_kva_ratio"]
        ratio_text = "" if ratio is None else f"{ratio:.1f}"
        lines.append(
            f"| `{row['secondary_area_id']}` | {row['public_ev_count']} | "
            f"{row['base_demand_kw']:.1f} | {row['onan_kva_total']:.1f} | {ratio_text} | "
            f"{row['central_dense_caveat']} | {row['qa_pass_candidate_count']} | "
            f"{row['qa_fail_candidate_count']} | {', '.join(row['dominant_failure_classes'])} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
