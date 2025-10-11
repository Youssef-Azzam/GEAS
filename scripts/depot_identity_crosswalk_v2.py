from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import nbformat as nbf
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


NAME_COORDINATE_TRUTH = [
    {"depot_name": "Islington", "lat": 51.53533651222617, "lon": -0.08979250370362137},
    {"depot_name": "Bexleyheath", "lat": 51.46310426740161, "lon": 0.13480659605677037},
    {"depot_name": "Camden", "lat": 51.538409746448266, "lon": -0.13474979759957323},
    {"depot_name": "Orpington", "lat": 51.37658026648104, "lon": 0.09861800722514795},
    {"depot_name": "Victoria", "lat": 51.496434614836645, "lon": -0.13739369445385996},
    {"depot_name": "Whitechapel", "lat": 51.51901194140723, "lon": -0.05809622867182608},
    {"depot_name": "Premier Park", "lat": 51.53636788641913, "lon": -0.26952024690039766},
    {"depot_name": "Mount Pleasant", "lat": 51.52507827287702, "lon": -0.11092841252519227},
    {"depot_name": "Dartford", "lat": 51.44441801966684, "lon": 0.20979293995924259},
]

PROMPT3_WEIGHTS = {
    "chargepoint_count_similarity": 0.20,
    "charger_inventory_similarity": 0.15,
    "total_chargepoint_kw_similarity": 0.15,
    "vehicle_count_similarity": 0.10,
    "connection_point_kva_plausibility": 0.08,
    "site_role_plausibility": 0.05,
    "hub_scale_plausibility": 0.17,
    "ev_detail_similarity": 0.05,
    "uniqueness_score": 0.05,
}

EXPECTED_FILES = {
    "prompt2_depot_identity": "canonical/optimise_prime/op_depot_identity_profile_v2.csv",
    "prompt2_site_profile": "canonical/optimise_prime/op_site_profile_v2.csv",
    "table_28_summary": "canonical/optimise_prime/op_site_vehicle_summary",
    "table_29_summary": "canonical/optimise_prime/op_site_cp_summary",
    "table_32_summary": "canonical/optimise_prime/op_site_load_profile_summary",
    "table_27_raw": "raw/optimise_prime/ws2/depot_load.csv",
}


def load_prompt3_inputs(project_root: Path) -> dict[str, pd.DataFrame]:
    prompt2_depot_identity = pd.read_csv(project_root / EXPECTED_FILES["prompt2_depot_identity"])
    prompt2_site_profile = pd.read_csv(project_root / EXPECTED_FILES["prompt2_site_profile"])
    site_vehicle_summary = ds.dataset(project_root / EXPECTED_FILES["table_28_summary"], format="parquet").to_table().to_pandas()
    site_cp_summary = ds.dataset(project_root / EXPECTED_FILES["table_29_summary"], format="parquet").to_table().to_pandas()
    site_load_profile_summary = ds.dataset(project_root / EXPECTED_FILES["table_32_summary"], format="parquet").to_table().to_pandas()
    chargepoints = ds.dataset(project_root / "canonical/optimise_prime/op_chargepoint", format="parquet").to_table().to_pandas()
    chargepoint_types = ds.dataset(project_root / "canonical/optimise_prime/op_chargepoint_type", format="parquet").to_table().to_pandas()
    depot_load_raw = pd.read_csv(project_root / EXPECTED_FILES["table_27_raw"])
    return {
        "prompt2_depot_identity": prompt2_depot_identity,
        "prompt2_site_profile": prompt2_site_profile,
        "site_vehicle_summary": site_vehicle_summary,
        "site_cp_summary": site_cp_summary,
        "site_load_profile_summary": site_load_profile_summary,
        "chargepoints": chargepoints,
        "chargepoint_types": chargepoint_types,
        "depot_load_raw": depot_load_raw,
    }


def build_name_layer(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    name_truth = pd.DataFrame(NAME_COORDINATE_TRUTH)

    site_vehicle_summary = inputs["site_vehicle_summary"].copy()
    site_cp_summary = inputs["site_cp_summary"].copy()
    site_load_profile_summary = inputs["site_load_profile_summary"].copy()

    vehicle_rollup = site_vehicle_summary.groupby("depot_name", dropna=False)[
        ["vehicle_count", "charge_rate_kw", "vehicle_model"]
    ].apply(
        lambda frame: pd.Series(
            {
                "site_vehicle_total": frame["vehicle_count"].sum(),
                "site_avg_vehicle_rate_kw": float(
                    (frame["vehicle_count"] * frame["charge_rate_kw"]).sum() / max(frame["vehicle_count"].sum(), 1)
                ),
                "site_model_count": frame["vehicle_model"].nunique(),
            }
        )
    )
    vehicle_rollup = vehicle_rollup.reset_index()

    cp_rollup = site_cp_summary.rename(columns={"site_name": "depot_name"}).copy()
    cp_rollup["cp_unit_total"] = cp_rollup["alfen_twin"] + cp_rollup["alfen_single"] + cp_rollup["swarco_twin"]
    cp_rollup["single_unit_count"] = cp_rollup["alfen_single"]
    cp_rollup["twin_unit_count"] = cp_rollup["alfen_twin"] + cp_rollup["swarco_twin"]
    cp_rollup["inventory_vector"] = cp_rollup.apply(
        lambda row: f"{int(row['alfen_twin'])}-{int(row['alfen_single'])}-{int(row['swarco_twin'])}",
        axis=1,
    )

    load_rollup = (
        site_load_profile_summary.groupby("depot_name", dropna=False)
        .agg(
            site_peak_ev_load_kw=("ev_load_kw", "max"),
            site_mean_ev_load_kw=("ev_load_kw", "mean"),
            site_energy_proxy_kwh=("ev_load_kw", "sum"),
            smart_hours=("smart_charging", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
            tou_hours=("tou_tariff", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
            profiled_hours=("profiled_connection", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
        )
        .reset_index()
    )

    name_layer = (
        name_truth.merge(cp_rollup, on="depot_name", how="left")
        .merge(vehicle_rollup, on="depot_name", how="left")
        .merge(load_rollup, on="depot_name", how="left")
    )
    return name_layer.sort_values("depot_name").reset_index(drop=True)


def build_depot_layer(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    depot_identity = inputs["prompt2_depot_identity"].copy()
    depot_identity = depot_identity.rename(columns={"total_chargepoint_kw": "legacy_total_chargepoint_kw"})
    chargepoints = inputs["chargepoints"].copy()
    chargepoint_types = inputs["chargepoint_types"].copy()
    depot_load_raw = inputs["depot_load_raw"].copy()

    chargepoint_matrix = chargepoints.merge(
        chargepoint_types[["chargepoint_type_id", "rating_kw", "sockets", "phase", "connector_type"]],
        on="chargepoint_type_id",
        how="left",
    )
    chargepoint_rollup = (
        chargepoint_matrix.groupby("depot_id", dropna=False)
        .agg(
            unit_count=("chargepoint_id", "nunique"),
            single_unit_count=("sockets", lambda s: int((pd.Series(s) == 1).sum())),
            twin_unit_count=("sockets", lambda s: int((pd.Series(s) == 2).sum())),
            avg_unit_rating_kw=("rating_kw", "mean"),
            total_chargepoint_kw=("rating_kw", "sum"),
            low_power_unit_count=("rating_kw", lambda s: int((pd.Series(s) < 5).sum())),
            high_power_unit_count=("rating_kw", lambda s: int((pd.Series(s) >= 5).sum())),
        )
        .reset_index()
    )
    chargepoint_rollup["inventory_vector"] = chargepoint_rollup.apply(
        lambda row: f"{int(row['single_unit_count'])}-{int(row['twin_unit_count'])}-{int(row['low_power_unit_count'])}-{int(row['high_power_unit_count'])}",
        axis=1,
    )

    depot_load_rollup = (
        depot_load_raw.groupby("depot_id", dropna=False)
        .agg(
            depot_peak_ev_load_kw=("ev_load", "max"),
            depot_mean_ev_load_kw=("ev_load", "mean"),
            depot_energy_proxy_kwh=("ev_load", "sum"),
            depot_capacity_kva_from_table27=("capacity_kva", "max"),
            depot_headroom_min=("final_headroom", "min"),
            depot_headroom_max=("final_headroom", "max"),
        )
        .reset_index()
    )

    depot_layer = (
        depot_identity.merge(chargepoint_rollup, on="depot_id", how="left")
        .merge(depot_load_rollup, on="depot_id", how="left")
    )
    depot_layer["chargepoint_count"] = depot_layer["chargepoint_count"].fillna(depot_layer["unit_count"]).fillna(0)
    depot_layer["site_role_classification"] = depot_layer["site_role_classification"].fillna("ambiguous")
    return depot_layer.sort_values("depot_id").reset_index(drop=True)


def infer_name_chargepoint_power(name_layer: pd.DataFrame, depot_layer: pd.DataFrame) -> pd.DataFrame:
    inferred = name_layer.copy()

    def infer_unit_rating(row: pd.Series) -> float:
        exact = depot_layer[
            (depot_layer["chargepoint_count"] == row["cp_unit_total"])
            & (depot_layer["single_unit_count"] == row["single_unit_count"])
            & (depot_layer["twin_unit_count"] == row["twin_unit_count"])
        ]
        if exact.empty:
            exact = depot_layer[depot_layer["chargepoint_count"] == row["cp_unit_total"]]
        rating = exact["avg_unit_rating_kw"].dropna()
        return float(rating.mean()) if not rating.empty else 7.3

    inferred["inferred_unit_rating_kw"] = inferred.apply(infer_unit_rating, axis=1)
    inferred["expected_total_chargepoint_kw"] = inferred["cp_unit_total"] * inferred["inferred_unit_rating_kw"]
    inferred["site_vehicle_per_charger"] = inferred["site_vehicle_total"] / inferred["cp_unit_total"].replace({0: pd.NA})
    return inferred


def bounded_similarity(left: Any, right: Any) -> float:
    if pd.isna(left) or pd.isna(right):
        return 0.5
    denominator = max(abs(float(left)), abs(float(right)), 1.0)
    return max(0.0, 1.0 - abs(float(left) - float(right)) / denominator)


def log_similarity(left: Any, right: Any) -> float:
    if pd.isna(left) or pd.isna(right):
        return 0.5
    left_log = float(np.log1p(max(float(left), 0.0)))
    right_log = float(np.log1p(max(float(right), 0.0)))
    denominator = max(left_log, right_log, 1.0)
    return max(0.0, 1.0 - abs(left_log - right_log) / denominator)


def build_candidate_matrix(name_layer: pd.DataFrame, depot_layer: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    name_cp_cluster_sizes = name_layer["cp_unit_total"].value_counts().to_dict()
    depot_cp_cluster_sizes = depot_layer["chargepoint_count"].value_counts().to_dict()

    for name_row in name_layer.to_dict(orient="records"):
        site_vehicle_per_charger = (
            float(name_row["site_vehicle_total"]) / float(name_row["cp_unit_total"])
            if pd.notna(name_row["site_vehicle_total"]) and pd.notna(name_row["cp_unit_total"]) and float(name_row["cp_unit_total"]) > 0
            else pd.NA
        )
        for depot_row in depot_layer.to_dict(orient="records"):
            chargepoint_count_similarity = bounded_similarity(name_row["cp_unit_total"], depot_row["chargepoint_count"])
            single_similarity = bounded_similarity(name_row["single_unit_count"], depot_row["single_unit_count"])
            twin_similarity = bounded_similarity(name_row["twin_unit_count"], depot_row["twin_unit_count"])
            charger_inventory_similarity = (single_similarity + twin_similarity) / 2.0
            total_chargepoint_kw_similarity = bounded_similarity(name_row["expected_total_chargepoint_kw"], depot_row["total_chargepoint_kw"])
            vehicle_count_similarity = log_similarity(name_row["site_vehicle_total"], depot_row["vehicle_count_assigned"])
            connection_point_kva_plausibility = 1.0 if pd.notna(depot_row["connection_point_kva"]) and float(depot_row["connection_point_kva"]) >= 0.75 * float(name_row["site_peak_ev_load_kw"]) else bounded_similarity(name_row["site_peak_ev_load_kw"], depot_row["connection_point_kva"])
            site_role_plausibility = 1.0 if depot_row["site_role_classification"] == "main_building_site" else 0.2
            peak_similarity = log_similarity(name_row["site_peak_ev_load_kw"], depot_row["depot_peak_ev_load_kw"])
            mean_similarity = log_similarity(name_row["site_mean_ev_load_kw"], depot_row["depot_mean_ev_load_kw"])
            hub_scale_plausibility = (peak_similarity + mean_similarity) / 2.0
            depot_vehicle_per_charger = (
                float(depot_row["vehicle_count_assigned"]) / float(depot_row["chargepoint_count"])
                if pd.notna(depot_row["vehicle_count_assigned"]) and pd.notna(depot_row["chargepoint_count"]) and float(depot_row["chargepoint_count"]) > 0
                else pd.NA
            )
            ev_detail_similarity = bounded_similarity(site_vehicle_per_charger, depot_vehicle_per_charger)
            exact_inventory_match = (
                pd.notna(name_row["cp_unit_total"])
                and pd.notna(depot_row["chargepoint_count"])
                and int(name_row["cp_unit_total"]) == int(depot_row["chargepoint_count"])
                and int(name_row["single_unit_count"]) == int(depot_row["single_unit_count"])
                and int(name_row["twin_unit_count"]) == int(depot_row["twin_unit_count"])
            )
            uniqueness_score = 0.0
            if exact_inventory_match:
                if name_cp_cluster_sizes.get(name_row["cp_unit_total"], 0) == 1 and depot_cp_cluster_sizes.get(depot_row["chargepoint_count"], 0) == 1:
                    uniqueness_score = 1.0
                else:
                    uniqueness_score = 0.6

            component_scores = {
                "chargepoint_count_similarity": chargepoint_count_similarity,
                "charger_inventory_similarity": charger_inventory_similarity,
                "total_chargepoint_kw_similarity": total_chargepoint_kw_similarity,
                "vehicle_count_similarity": vehicle_count_similarity,
                "connection_point_kva_plausibility": connection_point_kva_plausibility,
                "site_role_plausibility": site_role_plausibility,
                "hub_scale_plausibility": hub_scale_plausibility,
                "ev_detail_similarity": ev_detail_similarity,
                "uniqueness_score": uniqueness_score,
            }
            pre_global_score = sum(component_scores[key] * PROMPT3_WEIGHTS[key] for key in PROMPT3_WEIGHTS)

            rows.append(
                {
                    "depot_name": name_row["depot_name"],
                    "depot_id": depot_row["depot_id"],
                    "power_meter_site_id": depot_row["power_meter_site_id"],
                    "lat": name_row["lat"],
                    "lon": name_row["lon"],
                    "cp_unit_total": name_row["cp_unit_total"],
                    "expected_total_chargepoint_kw": name_row["expected_total_chargepoint_kw"],
                    "site_vehicle_total": name_row["site_vehicle_total"],
                    "site_peak_ev_load_kw": name_row["site_peak_ev_load_kw"],
                    "site_mean_ev_load_kw": name_row["site_mean_ev_load_kw"],
                    "depot_chargepoint_count": depot_row["chargepoint_count"],
                    "depot_total_chargepoint_kw": depot_row["total_chargepoint_kw"],
                    "depot_vehicle_count_assigned": depot_row["vehicle_count_assigned"],
                    "connection_point_kva": depot_row["connection_point_kva"],
                    "site_role_classification": depot_row["site_role_classification"],
                    "depot_peak_ev_load_kw": depot_row["depot_peak_ev_load_kw"],
                    "depot_mean_ev_load_kw": depot_row["depot_mean_ev_load_kw"],
                    **component_scores,
                    "exact_inventory_match": exact_inventory_match,
                    "pre_global_score": pre_global_score,
                }
            )

    matrix = pd.DataFrame(rows)
    matrix["candidate_rank"] = matrix.groupby("depot_name")["pre_global_score"].rank(method="first", ascending=False).astype(int)
    top_two = matrix.sort_values(["depot_name", "pre_global_score"], ascending=[True, False]).groupby("depot_name").head(2)
    margins = (
        top_two.groupby("depot_name")["pre_global_score"].agg(
            raw_top_score="max",
            raw_second_score="min",
        )
        .reset_index()
    )
    margins["raw_top_margin"] = margins["raw_top_score"] - margins["raw_second_score"]
    return matrix.merge(margins, on="depot_name", how="left")


def solve_global_assignment(candidate_matrix: pd.DataFrame) -> pd.DataFrame:
    score_pivot = candidate_matrix.pivot(index="depot_name", columns="depot_id", values="pre_global_score")
    score_pivot = score_pivot.loc[sorted(score_pivot.index), sorted(score_pivot.columns)]
    row_ind, col_ind = linear_sum_assignment(-score_pivot.to_numpy())
    assignment = pd.DataFrame(
        {
            "depot_name": score_pivot.index[row_ind],
            "depot_id": score_pivot.columns[col_ind],
            "assigned_pre_global_score": score_pivot.to_numpy()[row_ind, col_ind],
        }
    )
    return assignment


def build_final_crosswalk(
    candidate_matrix: pd.DataFrame,
    assignment: pd.DataFrame,
    name_layer: pd.DataFrame,
    depot_layer: pd.DataFrame,
    site_layer: pd.DataFrame,
) -> pd.DataFrame:
    selected = assignment.merge(candidate_matrix, on=["depot_name", "depot_id"], how="left")
    selected = selected.merge(
        depot_layer[["depot_id", "apply_prioritisation_optimisation"]],
        on="depot_id",
        how="left",
    )
    selected = selected.rename(
        columns={
            "depot_chargepoint_count": "chargepoint_count",
            "depot_total_chargepoint_kw": "total_chargepoint_kw",
            "depot_vehicle_count_assigned": "vehicle_count_assigned",
        }
    )
    selected["selected_rank"] = selected["candidate_rank"]
    selected["top_score_delta_due_to_uniqueness"] = selected["raw_top_score"] - selected["assigned_pre_global_score"]
    selected["confidence"] = selected["assigned_pre_global_score"]
    selected.loc[selected["raw_top_margin"] < 0.03, "confidence"] = selected["confidence"] - 0.12
    selected.loc[(selected["raw_top_margin"] >= 0.03) & (selected["raw_top_margin"] < 0.08), "confidence"] = selected["confidence"] - 0.06
    selected.loc[selected["selected_rank"] > 1, "confidence"] = selected["confidence"] - 0.08
    selected.loc[selected["exact_inventory_match"] == False, "confidence"] = selected["confidence"] - 0.03
    selected["confidence"] = selected["confidence"].clip(lower=0.0, upper=1.0)

    selected["review_status"] = "accepted"
    selected.loc[(selected["confidence"] < 0.75) | (selected["raw_top_margin"] < 0.08) | (selected["selected_rank"] > 1), "review_status"] = "manual_review"

    note_parts: list[list[str]] = []
    for row in selected.to_dict(orient="records"):
        notes = []
        if row["exact_inventory_match"]:
            notes.append("chargepoint inventory shape aligns strongly")
        else:
            notes.append("inventory match is approximate rather than exact")
        if row["selected_rank"] > 1:
            notes.append("global one-to-one assignment overrode the local top candidate")
        if row["raw_top_margin"] < 0.03:
            notes.append("very tight candidate margin")
        elif row["raw_top_margin"] < 0.08:
            notes.append("moderately tight candidate margin")
        if row["site_role_classification"] != "main_building_site":
            notes.append("site role is not a clean main-building-site match")
        note_parts.append(notes)
    selected["notes"] = ["; ".join(parts) for parts in note_parts]

    final_columns = [
        "depot_name",
        "depot_id",
        "power_meter_site_id",
        "lat",
        "lon",
        "connection_point_kva",
        "chargepoint_count",
        "total_chargepoint_kw",
        "vehicle_count_assigned",
        "apply_prioritisation_optimisation",
        "site_role_classification",
        "confidence",
        "review_status",
        "assigned_pre_global_score",
        "raw_top_score",
        "raw_second_score",
        "raw_top_margin",
        "selected_rank",
        "chargepoint_count_similarity",
        "charger_inventory_similarity",
        "total_chargepoint_kw_similarity",
        "vehicle_count_similarity",
        "connection_point_kva_plausibility",
        "site_role_plausibility",
        "hub_scale_plausibility",
        "ev_detail_similarity",
        "uniqueness_score",
        "exact_inventory_match",
        "notes",
    ]
    return selected[final_columns].sort_values("depot_name").reset_index(drop=True)


def write_prompt3_report(report_path: Path, final_crosswalk: pd.DataFrame, candidate_matrix: pd.DataFrame) -> None:
    lines = [
        "# Depot Identity Resolution Report v2",
        "",
        "This report resolves the WS2 depot-name layer against the active depot-id layer using Prompt 2 outputs, the manually supplied depot-name coordinates as temporary truth, and the WS2 summary tables as evidence.",
        "",
        "## Rules Applied",
        "",
        "- The depot-name geography was treated as temporary manual truth and attached after matching.",
        "- No names were invented from panel labels or neighbourhood guesses.",
        "- Brand A geographic evidence was not used.",
        "- Tables 28, 29, and 32 were used directly because they are present in the refreshed canonical layer.",
        "- A global one-to-one assignment was solved with the Hungarian algorithm instead of greedy ranking.",
        "",
        "## Candidate Score Weights",
        "",
    ]
    for key, value in PROMPT3_WEIGHTS.items():
        lines.append(f"- `{key}`: `{value:.2f}`")

    lines.extend(
        [
            "",
            "## Final Crosswalk",
            "",
            "| depot_name | depot_id | power_meter_site_id | confidence | review_status | notes |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for row in final_crosswalk.to_dict(orient="records"):
        lines.append(
            f"| {row['depot_name']} | {int(row['depot_id'])} | {int(row['power_meter_site_id'])} | {row['confidence']:.3f} | {row['review_status']} | {row['notes']} |"
        )

    weak_cases = final_crosswalk[final_crosswalk["review_status"] != "accepted"]
    lines.extend(["", "## Weak / Review Cases", ""])
    if weak_cases.empty:
        lines.append("- None.")
    else:
        for row in weak_cases.to_dict(orient="records"):
            lines.append(
                f"- `{row['depot_name']}` -> depot `{int(row['depot_id'])}` needs review because confidence is `{row['confidence']:.3f}` and top-margin is `{row['raw_top_margin']:.3f}`."
            )

    top_conflicts = (
        candidate_matrix.sort_values(["depot_name", "pre_global_score"], ascending=[True, False])
        .groupby("depot_name")
        .head(3)
    )
    lines.extend(["", "## Top-3 Candidate Preview", ""])
    for depot_name, frame in top_conflicts.groupby("depot_name", dropna=False):
        rows = ", ".join(f"depot {int(row.depot_id)} ({row.pre_global_score:.3f})" for row in frame.itertuples(index=False))
        lines.append(f"- `{depot_name}`: {rows}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_prompt3_notebook(notebook_path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Depot Identity Crosswalk v2\n\nThis notebook rebuilds the depot-name ↔ depot-id crosswalk from Prompt 2 outputs, the WS2 summary tables, and the manual depot-name coordinate truth layer."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from scripts.depot_identity_crosswalk_v2 import (\n"
            "    NAME_COORDINATE_TRUTH,\n"
            "    PROMPT3_WEIGHTS,\n"
            "    load_prompt3_inputs,\n"
            "    build_name_layer,\n"
            "    build_depot_layer,\n"
            "    infer_name_chargepoint_power,\n"
            "    build_candidate_matrix,\n"
            "    solve_global_assignment,\n"
            "    build_final_crosswalk,\n"
            ")\n"
            "project_root = Path.cwd()\n"
            "inputs = load_prompt3_inputs(project_root)\n"
            "name_layer = infer_name_chargepoint_power(build_name_layer(inputs), build_depot_layer(inputs))\n"
            "depot_layer = build_depot_layer(inputs)\n"
            "site_layer = inputs['prompt2_site_profile']\n"
            "candidate_matrix = build_candidate_matrix(name_layer, depot_layer)\n"
            "assignment = solve_global_assignment(candidate_matrix)\n"
            "final_crosswalk = build_final_crosswalk(candidate_matrix, assignment, name_layer, depot_layer, site_layer)\n"
        ),
        nbf.v4.new_markdown_cell("## Name Layer"),
        nbf.v4.new_code_cell("name_layer"),
        nbf.v4.new_markdown_cell("## Depot-id Layer"),
        nbf.v4.new_code_cell("depot_layer"),
        nbf.v4.new_markdown_cell("## Full Candidate Matrix"),
        nbf.v4.new_code_cell("candidate_matrix.sort_values(['depot_name', 'pre_global_score'], ascending=[True, False])"),
        nbf.v4.new_markdown_cell("## Chosen Final One-to-One Assignment"),
        nbf.v4.new_code_cell("assignment.sort_values('depot_id')"),
        nbf.v4.new_markdown_cell("## Confidence Per Matched Row"),
        nbf.v4.new_code_cell("final_crosswalk[['depot_name', 'depot_id', 'power_meter_site_id', 'confidence', 'review_status', 'notes']]"),
        nbf.v4.new_markdown_cell("## Weak / Review Cases"),
        nbf.v4.new_code_cell("final_crosswalk[final_crosswalk['review_status'] != 'accepted']"),
        nbf.v4.new_markdown_cell("## Final Table"),
        nbf.v4.new_code_cell("final_crosswalk[['depot_name', 'depot_id', 'power_meter_site_id', 'lat', 'lon', 'confidence', 'review_status', 'notes']]"),
    ]
    nbf.write(notebook, notebook_path)


def main() -> int:
    project_root = REPO_ROOT
    inputs = load_prompt3_inputs(project_root)
    name_layer = infer_name_chargepoint_power(build_name_layer(inputs), build_depot_layer(inputs))
    depot_layer = build_depot_layer(inputs)
    site_layer = inputs["prompt2_site_profile"]

    candidate_matrix = build_candidate_matrix(name_layer, depot_layer)
    assignment = solve_global_assignment(candidate_matrix)
    final_crosswalk = build_final_crosswalk(candidate_matrix, assignment, name_layer, depot_layer, site_layer)

    bridge_dir = project_root / "bridge"
    reports_dir = project_root / "reports"
    notebooks_dir = project_root / "notebooks"
    notebooks_dir.mkdir(exist_ok=True)

    candidate_path = bridge_dir / "depot_name_to_depot_id_candidates_v2.csv"
    final_path = bridge_dir / "depot_identity_crosswalk_final_v2.csv"
    report_path = reports_dir / "depot_identity_resolution_report_v2.md"
    notebook_path = notebooks_dir / "03_depot_identity_crosswalk_v2.ipynb"

    candidate_matrix.to_csv(candidate_path, index=False)
    final_crosswalk.to_csv(final_path, index=False)
    write_prompt3_report(report_path, final_crosswalk, candidate_matrix)
    write_prompt3_notebook(notebook_path)

    print(
        json.dumps(
            {
                "candidate_rows": int(len(candidate_matrix)),
                "final_rows": int(len(final_crosswalk)),
                "accepted_count": int((final_crosswalk["review_status"] == "accepted").sum()),
                "review_count": int((final_crosswalk["review_status"] != "accepted").sum()),
                "outputs": {
                    "candidate_csv": str(candidate_path),
                    "final_csv": str(final_path),
                    "report": str(report_path),
                    "notebook": str(notebook_path),
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
