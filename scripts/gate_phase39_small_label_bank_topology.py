from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PHASE39_SNAPSHOT_ID = "phase39_small_label_bank_020"
DESIGN_PATH = Path("implementation_root/label_bank/phase39_small_expansion_design.json")
OUTPUT_JSON = Path("implementation_root/label_bank/phase39_small_expansion_topology_gate.json")
OUTPUT_MD = Path("implementation_root/label_bank/phase39_small_expansion_topology_gate.md")
TOPOLOGY_ROOT = Path("implementation_root/topology/phase3_9") / f"snapshot={PHASE39_SNAPSHOT_ID}"
HIGH_PUBLIC_EV_THRESHOLD = 6


def main() -> None:
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    design = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    selected_area_ids = [str(item) for item in design.get("selected_secondary_area_ids", [])]

    candidates = pd.read_parquet(TOPOLOGY_ROOT / "topology_candidates.parquet")
    qa = pd.read_parquet(TOPOLOGY_ROOT / "base_powerflow_results.parquet")
    containers = pd.read_parquet(TOPOLOGY_ROOT / "secondary_area_containers.parquet")
    demands = pd.read_parquet(TOPOLOGY_ROOT / "lv_demand_points.parquet")

    merged = candidates.merge(
        qa[
            [
                "topology_candidate_id",
                "qa_pass",
                "failure_reason",
                "v_min_pu",
                "v_max_pu",
                "line_loading_max_percent",
                "trafo_loading_max_percent",
                "solver_status",
            ]
        ],
        on="topology_candidate_id",
        how="left",
    )
    merged["qa_pass"] = merged["qa_pass"].fillna(False).astype(bool)
    for column in ["public_ev_count", "central_dense_caveat"]:
        if column not in merged.columns:
            merged[column] = 0 if column == "public_ev_count" else False
    merged["public_ev_count"] = pd.to_numeric(merged["public_ev_count"], errors="coerce").fillna(0).astype(int)
    merged["central_dense_caveat"] = merged["central_dense_caveat"].fillna(False).astype(bool)
    merged = merged[merged["secondary_area_id"].astype(str).isin(selected_area_ids)].copy()

    qa_pass = merged[merged["qa_pass"]].copy()
    qa_fail = merged[~merged["qa_pass"]].copy()
    public_ev_qa = qa_pass[qa_pass["public_ev_count"].gt(0)].copy()
    high_ev_qa = qa_pass[qa_pass["public_ev_count"].ge(HIGH_PUBLIC_EV_THRESHOLD)].copy()
    central_dense_qa = qa_pass[qa_pass["central_dense_caveat"]].copy()

    demand_counts = _demand_counts(demands)
    area_summary = (
        merged.groupby("secondary_area_id", dropna=False)
        .agg(
            candidate_count=("topology_candidate_id", "nunique"),
            qa_pass_candidate_count=("qa_pass", "sum"),
            public_ev_count=("public_ev_count", "max"),
            central_dense_caveat=("central_dense_caveat", "max"),
            candidate_types=("candidate_type", lambda s: sorted(set(s.astype(str)))),
            failure_reasons=("failure_reason", lambda s: sorted({item for item in s.fillna("").astype(str) if item})),
        )
        .reset_index()
        .merge(demand_counts, on="secondary_area_id", how="left")
    )
    area_summary[["public_ev_demand_point_count", "depot_demand_point_count"]] = area_summary[
        ["public_ev_demand_point_count", "depot_demand_point_count"]
    ].fillna(0).astype(int)
    area_summary = area_summary.merge(
        containers[
            [
                "secondary_area_id",
                "transformer_rating_source",
                "onan_kva_total",
                "utilisation_band",
                "review_required",
            ]
        ],
        on="secondary_area_id",
        how="left",
    )

    depot_exists = bool(area_summary["depot_demand_point_count"].sum() > 0)
    phase4_families = [
        "base_no_ev",
        "current_known_ev",
        "public_ev_pressure_low",
        "public_ev_pressure_medium",
    ]
    if depot_exists:
        phase4_families.append("depot_historical_replay")
    if not high_ev_qa.empty:
        phase4_families.append("public_ev_pressure_high")

    pass_gate = bool(len(qa_pass) >= 20 and len(public_ev_qa) >= 10)
    caveats: list[str] = [
        "This is a small gated expansion, not a full label bank.",
        "Phase 4 may consume qa_pass=True candidates only.",
        "Phase 3.9 topology remains representative RNM-lite, not hidden UKPN LV cable truth.",
        "Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain caveated.",
    ]
    if high_ev_qa.empty:
        caveats.append(
            f"public_ev_pressure_high excluded: no QA-passing selected candidate has public_ev_count >= {HIGH_PUBLIC_EV_THRESHOLD}."
        )
    if len(public_ev_qa) < 10:
        caveats.append("Public-EV-bearing QA-pass candidate count is below the requested minimum of 10.")
    if len(qa_pass) < 20:
        caveats.append("Total QA-pass candidate count is below the requested minimum of 20.")

    gate = {
        "artifact": "phase39_small_expansion_topology_gate",
        "phase3_9_snapshot_id": PHASE39_SNAPSHOT_ID,
        "design_artifact": str(DESIGN_PATH),
        "selected_area_count": len(selected_area_ids),
        "generated_candidate_count": int(len(merged)),
        "qa_pass_candidate_count": int(len(qa_pass)),
        "qa_fail_candidate_count": int(len(qa_fail)),
        "qa_pass_secondary_area_count": int(qa_pass["secondary_area_id"].nunique()),
        "public_ev_bearing_qa_pass_candidate_count": int(len(public_ev_qa)),
        "public_ev_bearing_qa_pass_area_count": int(public_ev_qa["secondary_area_id"].nunique()),
        "central_dense_qa_pass_candidate_count": int(len(central_dense_qa)),
        "central_dense_qa_pass_area_count": int(central_dense_qa["secondary_area_id"].nunique()),
        "high_public_ev_threshold": HIGH_PUBLIC_EV_THRESHOLD,
        "high_public_ev_qa_pass_candidate_count": int(len(high_ev_qa)),
        "allow_public_ev_pressure_high": bool(not high_ev_qa.empty),
        "depot_demand_present": depot_exists,
        "allowed_phase4_families": phase4_families,
        "phase4_topology_candidate_limit": 20,
        "phase4_target_scenario_count": 20 * len(phase4_families),
        "pass_gate": pass_gate,
        "verdict": "TOPOLOGY_GATE_PASS" if pass_gate else "TOPOLOGY_GATE_FAIL",
        "caveats": caveats,
        "selected_topology_candidates": _records(
            qa_pass[
                [
                    "topology_candidate_id",
                    "secondary_area_id",
                    "candidate_type",
                    "public_ev_count",
                    "central_dense_caveat",
                    "v_min_pu",
                    "line_loading_max_percent",
                    "trafo_loading_max_percent",
                ]
            ].sort_values(["secondary_area_id", "candidate_type"])
        ),
        "area_summary": _records(area_summary.sort_values("secondary_area_id")),
    }

    OUTPUT_JSON.write_text(json.dumps(_clean(gate), indent=2, allow_nan=False), encoding="utf-8")
    OUTPUT_MD.write_text(_markdown(gate), encoding="utf-8")
    print(json.dumps({key: gate[key] for key in [
        "verdict",
        "qa_pass_candidate_count",
        "qa_pass_secondary_area_count",
        "public_ev_bearing_qa_pass_candidate_count",
        "public_ev_bearing_qa_pass_area_count",
        "allowed_phase4_families",
    ]}, indent=2))


def _demand_counts(demands: pd.DataFrame) -> pd.DataFrame:
    if demands.empty:
        return pd.DataFrame(columns=["secondary_area_id", "public_ev_demand_point_count", "depot_demand_point_count"])
    working = demands.copy()
    if "demand_type" not in working.columns:
        working["demand_type"] = ""
    return (
        working.assign(demand_type=working["demand_type"].fillna("").astype(str))
        .groupby("secondary_area_id", dropna=False)
        .apply(
            lambda frame: pd.Series(
                {
                    "public_ev_demand_point_count": int(frame["demand_type"].eq("public_ev").sum()),
                    "depot_demand_point_count": int(frame["demand_type"].eq("depot").sum()),
                }
            )
        )
        .reset_index()
    )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [_clean(row) for row in frame.to_dict(orient="records")]


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(_clean(key)): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        value = value.item()
    return value


def _markdown(gate: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Small Expansion Topology Gate",
        "",
        f"- Verdict: `{gate['verdict']}`",
        f"- Phase 3.9 snapshot: `{gate['phase3_9_snapshot_id']}`",
        f"- Generated candidates: {gate['generated_candidate_count']}",
        f"- QA-pass candidates: {gate['qa_pass_candidate_count']}",
        f"- QA-pass secondary areas: {gate['qa_pass_secondary_area_count']}",
        f"- Public-EV-bearing QA-pass candidates: {gate['public_ev_bearing_qa_pass_candidate_count']}",
        f"- Public-EV-bearing QA-pass areas: {gate['public_ev_bearing_qa_pass_area_count']}",
        f"- Central-dense QA-pass candidates: {gate['central_dense_qa_pass_candidate_count']}",
        f"- High public-EV pressure allowed: {gate['allow_public_ev_pressure_high']}",
        f"- Allowed Phase 4 families: `{','.join(gate['allowed_phase4_families'])}`",
        "",
        "## Caveats",
        "",
    ]
    for caveat in gate["caveats"]:
        lines.append(f"- {caveat}")
    lines.extend([
        "",
        "## Area Summary",
        "",
        "| Secondary area | EV count | EV demand points | Depot demand points | QA-pass candidates | Central dense | Rating source | Failure reasons |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ])
    for row in gate["area_summary"]:
        lines.append(
            f"| `{row['secondary_area_id']}` | {row.get('public_ev_count', 0)} | "
            f"{row.get('public_ev_demand_point_count', 0)} | {row.get('depot_demand_point_count', 0)} | "
            f"{row.get('qa_pass_candidate_count', 0)} | {row.get('central_dense_caveat', False)} | "
            f"{row.get('transformer_rating_source', '')} | {', '.join(row.get('failure_reasons') or [])} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
