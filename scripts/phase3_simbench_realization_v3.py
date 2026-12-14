from __future__ import annotations

import copy
import json
import math
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import nbformat as nbf
import numpy as np
import pandas as pd
import pandapower as pp
import pyarrow.dataset as ds

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD_REPO_ROOT = REPO_ROOT.parent / "grid-ev-advisory"
SIMBENCH_RAW_ROOT = REPO_ROOT / "raw" / "simbench" / "1-complete_data-mixed-all"

if str(OLD_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(OLD_REPO_ROOT))

from offline.build_net import BuildNet, validate_net_sanity  # type: ignore  # noqa: E402
from offline.simbench_csv.read_tables import ReadAllTables  # type: ignore  # noqa: E402


MATCH_WEIGHTS = {
    "voltage_class_score": 0.20,
    "demand_scale_score": 0.20,
    "transformer_capacity_score": 0.20,
    "topology_richness_score": 0.15,
    "load_class_score": 0.10,
    "headroom_proxy_score": 0.15,
}
TOP_K_SIMBENCH = 5
TOP_K_BUSES = 6
HEADROOM_V_MIN = 0.95
HEADROOM_LOADING_MAX = 100.0
DEFAULT_PF = 0.95
TOP_NETWORKS_FOR_PLACEMENT = 4
TOP_SINGLE_BUS_TRIALS = 8
TOP_PAIR_TRIALS = 10


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_parent(path)
    path.write_text(text, encoding="utf-8")


def load_parquet_dir(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return ds.dataset(path, format="parquet").to_table(columns=columns).to_pandas()


def parse_root_network_id(subnet: Any) -> str | None:
    text = "" if pd.isna(subnet) else str(subnet).strip()
    if not text:
        return None
    if "_LV" in text and text.endswith("_eq"):
        return text.split("_LV")[0]
    if "_Feeder" in text:
        return text.split("_Feeder")[0]
    if "_MV" in text:
        parts = re.findall(r"(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)", text)
        return parts[-1] if parts else text
    direct = re.match(r"^(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)$", text)
    if direct:
        return direct.group(1)
    parts = re.findall(r"(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)", text)
    return parts[0] if parts else text


def classify_voltage_class(kv: Any) -> str:
    if pd.isna(kv):
        return "unknown"
    kv = float(kv)
    if kv <= 0.6:
        return "LV"
    if kv <= 35.0:
        return "MV"
    if kv <= 150.0:
        return "HV"
    return "EHV"


def bounded_similarity(a: Any, b: Any) -> float:
    if pd.isna(a) or pd.isna(b):
        return 0.5
    denom = max(abs(float(a)), abs(float(b)), 1.0)
    return max(0.0, 1.0 - abs(float(a) - float(b)) / denom)


def log_similarity(a: Any, b: Any) -> float:
    if pd.isna(a) or pd.isna(b):
        return 0.5
    al = float(np.log1p(max(float(a), 0.0)))
    bl = float(np.log1p(max(float(b), 0.0)))
    denom = max(al, bl, 1.0)
    return max(0.0, 1.0 - abs(al - bl) / denom)


def load_class_score(ukpn_load_class: str, simbench_load_class: str) -> float:
    if ukpn_load_class == simbench_load_class:
        return 1.0
    relaxed = {
        ("urban", "mixed"),
        ("urban", "semiurban"),
        ("semiurban", "urban"),
        ("semiurban", "mixed"),
        ("urban_primary", "urban"),
        ("urban_primary", "mixed"),
        ("rural", "semiurban"),
    }
    if (ukpn_load_class, simbench_load_class) in relaxed:
        return 0.8
    if simbench_load_class == "unknown":
        return 0.5
    return 0.3


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]).replace("\n", " ") for col in columns) + " |")
    return "\n".join(lines)


def infer_simbench_load_class(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return "unknown"
    text = " ".join(sorted(values.unique()))
    if "lv_urban" in text:
        return "urban"
    if "lv_semiurb" in text:
        return "semiurban"
    if "lv_rural" in text:
        return "rural"
    if any(item.startswith("G") for item in values.unique()):
        return "commercial"
    if any(item.startswith("L") for item in values.unique()):
        return "industrial"
    return "mixed"


def build_simbench_network_features() -> pd.DataFrame:
    node = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_node")
    line = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_line")
    trafo = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_transformer")
    trafo_type = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_transformer_type")
    load = load_parquet_dir(REPO_ROOT / "canonical" / "simbench" / "sb_load")

    for frame in [node, line, trafo, load]:
        frame["simbench_network_id"] = frame["subnet"].map(parse_root_network_id)

    trafo = trafo.merge(
        trafo_type[["transformer_type_id", "s_r_mva", "vm_hv_kv", "vm_lv_kv"]],
        on="transformer_type_id",
        how="left",
    )
    trafo["simbench_network_id"] = trafo["subnet"].map(parse_root_network_id)

    node_rollup = node.groupby("simbench_network_id", dropna=False).agg(
        n_buses=("node_id", "nunique"),
        node_voltage_kv=("vm_r", "median"),
    ).reset_index()
    line_rollup = line.groupby("simbench_network_id", dropna=False).agg(
        n_lines=("line_id", "nunique"),
        total_line_length_km=("length_km", "sum"),
    ).reset_index()
    trafo_rollup = trafo.groupby("simbench_network_id", dropna=False).agg(
        n_transformers=("transformer_id", "nunique"),
        transformer_capacity_total_kva=("s_r_mva", lambda s: s.fillna(0).sum() * 1000.0),
        transformer_capacity_min_kva=("s_r_mva", lambda s: s.fillna(0).min() * 1000.0),
        transformer_capacity_median_kva=("s_r_mva", lambda s: s.fillna(0).median() * 1000.0),
        transformer_capacity_max_kva=("s_r_mva", lambda s: s.fillna(0).max() * 1000.0),
        lv_voltage_kv=("vm_lv_kv", "median"),
        hv_voltage_kv=("vm_hv_kv", "median"),
    ).reset_index()
    load_rollup = load.groupby("simbench_network_id", dropna=False).agg(
        load_count=("load_id", "nunique"),
        connected_load_total_kw=("p_load_mw", lambda s: s.fillna(0).sum() * 1000.0),
        connected_load_total_kva=("s_r_mva", lambda s: s.fillna(0).sum() * 1000.0),
        avg_load_kva=("s_r_mva", lambda s: s.fillna(0).mean() * 1000.0),
        load_class_proxy=("profile_id", infer_simbench_load_class),
    ).reset_index()

    features = node_rollup.merge(line_rollup, on="simbench_network_id", how="left")
    features = features.merge(trafo_rollup, on="simbench_network_id", how="left")
    features = features.merge(load_rollup, on="simbench_network_id", how="left")
    features = features.fillna(
        {
            "n_lines": 0,
            "total_line_length_km": 0.0,
            "n_transformers": 0,
            "transformer_capacity_total_kva": 0.0,
            "transformer_capacity_min_kva": 0.0,
            "transformer_capacity_median_kva": 0.0,
            "transformer_capacity_max_kva": 0.0,
            "load_count": 0,
            "connected_load_total_kw": 0.0,
            "connected_load_total_kva": 0.0,
            "avg_load_kva": 0.0,
            "load_class_proxy": "unknown",
        }
    )
    features = features[(features["simbench_network_id"].notna()) & (features["n_buses"] >= 20) & (features["n_transformers"] >= 1)].copy()
    features["network_voltage_kv"] = np.where(
        features["simbench_network_id"].astype(str).str.startswith("LV"),
        0.4,
        np.where(
            features["simbench_network_id"].astype(str).str.startswith("MV"),
            features["lv_voltage_kv"].fillna(features["node_voltage_kv"]),
            features["node_voltage_kv"],
        ),
    )
    features["voltage_class"] = features["network_voltage_kv"].map(classify_voltage_class)
    features["customer_density_proxy"] = features["load_count"] / features["n_buses"].replace({0: np.nan})
    features["topology_size_proxy"] = features["n_buses"] + 0.5 * features["n_lines"] + 2.0 * features["n_transformers"]
    features["transformer_capacity_distribution"] = features.apply(
        lambda row: f"min={row['transformer_capacity_min_kva']:.0f};median={row['transformer_capacity_median_kva']:.0f};max={row['transformer_capacity_max_kva']:.0f}",
        axis=1,
    )
    return features.sort_values(["voltage_class", "topology_size_proxy", "simbench_network_id"], ascending=[True, False, True]).reset_index(drop=True)


def build_ukpn_context_features() -> pd.DataFrame:
    crosswalk = pd.read_csv(REPO_ROOT / "bridge" / "depot_identity_crosswalk_final_v2.csv")
    ukpn_final = pd.read_csv(REPO_ROOT / "bridge" / "depot_to_ukpn_final_v2.csv")
    ukpn_candidates = pd.read_csv(REPO_ROOT / "bridge" / "depot_to_ukpn_candidates_v2.csv")

    top_detail = (
        ukpn_candidates.sort_values(["depot_name", "final_score"], ascending=[True, False])
        .groupby("depot_name", dropna=False)
        .head(1)
        .copy()
    )
    for col in [
        "candidate_key",
        "candidate_area",
        "transformer_count",
        "customer_count",
        "max_true_peak_kw",
        "firm_capacity_kva",
        "candidate_capacity_source",
    ]:
        if col not in top_detail.columns:
            top_detail[col] = pd.NA
    context = ukpn_final.merge(
        crosswalk[
            [
                "depot_name",
                "depot_id",
                "power_meter_site_id",
                "connection_point_kva",
                "chargepoint_count",
                "total_chargepoint_kw",
                "vehicle_count_assigned",
                "confidence",
                "review_status",
            ]
        ].rename(columns={"confidence": "identity_confidence", "review_status": "identity_review_status"}),
        on=["depot_name", "depot_id", "power_meter_site_id"],
        how="left",
    )
    context = context.merge(
        top_detail[
            [
                "depot_name",
                "candidate_key",
                "candidate_area",
                "transformer_count",
                "customer_count",
                "max_true_peak_kw",
                "firm_capacity_kva",
                "candidate_capacity_source",
            ]
        ],
        left_on=["depot_name", "chosen_ukpn_candidate"],
        right_on=["depot_name", "candidate_key"],
        how="left",
    )
    for base_col in ["candidate_area", "transformer_count", "customer_count", "max_true_peak_kw", "firm_capacity_kva", "candidate_capacity_source"]:
        if base_col not in context.columns:
            if f"{base_col}_x" in context.columns:
                context[base_col] = context[f"{base_col}_x"]
            elif f"{base_col}_y" in context.columns:
                context[base_col] = context[f"{base_col}_y"]
            else:
                context[base_col] = pd.NA
    context["depot_max_capacity_kva"] = context[["connection_point_kva", "total_chargepoint_kw"]].apply(
        lambda row: max(
            [v for v in [row["connection_point_kva"], (row["total_chargepoint_kw"] / DEFAULT_PF if pd.notna(row["total_chargepoint_kw"]) else np.nan)] if pd.notna(v)],
            default=np.nan,
        ),
        axis=1,
    )
    context["peak_demand_kw_proxy"] = context["max_true_peak_kw"].fillna(context["candidate_capacity_kva"] * 0.45)
    context["peak_demand_kw_proxy"] = context[["peak_demand_kw_proxy", "depot_max_capacity_kva"]].max(axis=1, skipna=True)
    context["customer_count_proxy"] = context["customer_count"].combine_first(context["vehicle_count_assigned"]).combine_first(context["chargepoint_count"])
    transformer_defaults = pd.Series(np.where(context["candidate_class"] == "primary", 2, 1), index=context.index)
    context["transformer_count_proxy"] = context["transformer_count"].combine_first(transformer_defaults)
    context["transformer_capacity_proxy_kva"] = context["firm_capacity_kva"].fillna(context["candidate_capacity_kva"])
    context["ukpn_load_class_proxy"] = np.where(
        context["candidate_class"] == "primary",
        "urban_primary",
        np.where(
            context["candidate_area"] == "LPN",
            "urban",
            np.where(context["candidate_area"] == "SPN", "semiurban", np.where(context["candidate_area"] == "EPN", "rural", "mixed")),
        ),
    )
    context["target_voltage_class"] = np.where(
        (context["candidate_class"] == "primary") | (context["depot_max_capacity_kva"] > 1500.0),
        "MV",
        "LV",
    )
    context["ukpn_context_id"] = context.apply(
        lambda row: f"ukpn_ctx_depot_{int(row['depot_id'])}_{str(row['candidate_id']).replace(':', '_')}",
        axis=1,
    )
    cols = [
        "ukpn_context_id",
        "depot_name",
        "depot_id",
        "power_meter_site_id",
        "lat",
        "lon",
        "candidate_id",
        "candidate_class",
        "candidate_name",
        "candidate_area",
        "candidate_voltage_kv",
        "candidate_capacity_kva",
        "depot_max_capacity_kva",
        "peak_demand_kw_proxy",
        "customer_count_proxy",
        "transformer_count_proxy",
        "transformer_capacity_proxy_kva",
        "ukpn_load_class_proxy",
        "target_voltage_class",
        "confidence",
        "review_status",
        "identity_confidence",
        "identity_review_status",
        "raw_top_margin",
    ]
    return context[cols].rename(columns={"candidate_id": "ukpn_site_id", "candidate_class": "ukpn_class"}).sort_values("depot_name").reset_index(drop=True)


def family_bucket(network_id: Any) -> str:
    text = "" if pd.isna(network_id) else str(network_id)
    if "." in text:
        return text.split(".")[0]
    return text


def topology_requirement(context_row: pd.Series) -> float:
    customer = float(context_row["customer_count_proxy"])
    depot_kva = float(context_row["depot_max_capacity_kva"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    base = max(120.0, customer * 3.4 + depot_kva * 0.32 + peak_kw * 0.06)
    if str(context_row["ukpn_class"]) == "primary":
        base = max(base, 280.0)
    if str(context_row["ukpn_load_class_proxy"]) == "urban":
        base *= 1.10
    if str(context_row["ukpn_load_class_proxy"]) == "semiurban":
        base *= 0.95
    return float(base)


def required_surrogate_kw(context_row: pd.Series) -> float:
    depot_kva = float(context_row["depot_max_capacity_kva"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    if str(context_row["ukpn_class"]) == "primary":
        return float(max(peak_kw * 0.95, depot_kva * 2.2))
    return float(max(peak_kw * 0.8, depot_kva * 1.45))


def required_transformer_kva(context_row: pd.Series) -> float:
    depot_kva = float(context_row["depot_max_capacity_kva"])
    transformer_proxy = float(context_row["transformer_capacity_proxy_kva"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    if str(context_row["ukpn_class"]) == "primary":
        return float(max(transformer_proxy * 0.75, peak_kw * 1.6, depot_kva * 3.0))
    return float(max(transformer_proxy * 0.65, peak_kw * 1.25, depot_kva * 2.2, 500.0))


def voltage_realization_score_v3(target_voltage_class: str, simbench_voltage_class: str, depot_kva: float) -> float:
    if target_voltage_class == "LV":
        if depot_kva <= 90.0:
            return {"LV": 1.0, "MV": 0.62, "HV": 0.10, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
        if depot_kva <= 180.0:
            return {"LV": 0.92, "MV": 0.82, "HV": 0.12, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
        if depot_kva <= 320.0:
            return {"LV": 0.80, "MV": 1.0, "HV": 0.15, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
        return {"LV": 0.45, "MV": 1.0, "HV": 0.35, "EHV": 0.0}.get(simbench_voltage_class, 0.0)
    if target_voltage_class == "MV":
        return {"LV": 0.30, "MV": 1.0, "HV": 0.72, "EHV": 0.10}.get(simbench_voltage_class, 0.0)
    if target_voltage_class == simbench_voltage_class:
        return 1.0
    return 0.35


def topology_richness_score_v3(context_row: pd.Series, candidate_row: pd.Series) -> float:
    desired = topology_requirement(context_row)
    richness = float(candidate_row["topology_size_proxy"])
    ratio = richness / max(desired, 1.0)
    if ratio >= 1.3:
        return 1.0
    if ratio >= 1.0:
        return 0.90 + min((ratio - 1.0) / 0.3, 1.0) * 0.10
    if ratio >= 0.75:
        return 0.60 + (ratio - 0.75) / 0.25 * 0.30
    return max(0.15, ratio * 0.80)


def headroom_proxy_score_v3(context_row: pd.Series, candidate_row: pd.Series) -> float:
    required = float(context_row["depot_max_capacity_kva"]) * 1.10
    available = float(candidate_row["transformer_capacity_total_kva"]) - float(candidate_row["connected_load_total_kva"]) / DEFAULT_PF
    ratio = available / max(required, 1.0)
    if ratio >= 2.0:
        return 1.0
    if ratio >= 1.25:
        return 0.88 + min((ratio - 1.25) / 0.75, 1.0) * 0.12
    if ratio >= 1.0:
        return 0.72 + (ratio - 1.0) / 0.25 * 0.16
    if ratio >= 0.8:
        return 0.45 + (ratio - 0.8) / 0.2 * 0.27
    return max(0.05, ratio * 0.55)


def structural_penalty_v3(context_row: pd.Series, candidate_row: pd.Series) -> tuple[float, list[str]]:
    penalties = 0.0
    reasons: list[str] = []
    depot_kva = float(context_row["depot_max_capacity_kva"])
    customer = float(context_row["customer_count_proxy"])
    peak_kw = float(context_row["peak_demand_kw_proxy"])
    trafo_total = float(candidate_row["transformer_capacity_total_kva"])
    topology = float(candidate_row["topology_size_proxy"])
    voltage_class = str(candidate_row["voltage_class"])
    family = family_bucket(candidate_row["simbench_network_id"])

    if voltage_class == "LV" and depot_kva >= 120.0 and topology < 200.0:
        penalties += 0.12
        reasons.append("lv_topology_too_small")
    if voltage_class == "LV" and max(customer, peak_kw / 10.0) >= 45.0 and topology < 230.0:
        penalties += 0.08
        reasons.append("urban_context_richer_than_candidate")
    if voltage_class == "LV" and trafo_total < max(630.0, depot_kva * 2.4):
        penalties += 0.10
        reasons.append("lv_transformer_capacity_low")
    if family in {"LV4", "LV6"} and depot_kva >= 120.0:
        penalties += 0.08
        reasons.append("tiny_lv_family_penalty")
    if voltage_class == "MV" and depot_kva <= 80.0 and str(context_row["ukpn_load_class_proxy"]) != "urban_primary":
        penalties += 0.04
        reasons.append("mv_for_small_depot_penalty")
    return penalties, reasons


def global_consistency_select_v3(candidates: pd.DataFrame, ukpn_context: pd.DataFrame) -> pd.DataFrame:
    usage_by_family: Counter[str] = Counter()
    usage_by_network: Counter[str] = Counter()
    final_rows: list[pd.Series] = []
    rows: list[pd.Series] = []
    for _, context in ukpn_context.sort_values(["depot_max_capacity_kva", "peak_demand_kw_proxy"], ascending=[False, False]).iterrows():
        subset = candidates[candidates["ukpn_context_id"] == context["ukpn_context_id"]].copy()
        if subset.empty:
            continue
        subset["family_bucket"] = subset["simbench_network_id"].map(family_bucket)
        subset["global_consistency_penalty"] = subset.apply(
            lambda row: (
                usage_by_family[str(row["family_bucket"])] * (0.09 if row["topology_size_proxy"] < 220.0 else 0.04)
                + usage_by_network[str(row["simbench_network_id"])] * 0.05
            ),
            axis=1,
        )
        subset["selection_score"] = subset["similarity_score"] - subset["global_consistency_penalty"]
        subset = subset.sort_values(["selection_score", "similarity_score", "simbench_network_id"], ascending=[False, False, True]).reset_index(drop=True)
        top_score = float(subset.iloc[0]["selection_score"])
        top_family = str(subset.iloc[0]["family_bucket"])
        distinct_subset = subset[subset["family_bucket"].astype(str) != top_family]
        second_score = float(distinct_subset.iloc[0]["selection_score"]) if not distinct_subset.empty else float("nan")
        raw_margin = top_score - (second_score if math.isfinite(second_score) else 0.0)
        subset["selection_rank"] = range(1, len(subset) + 1)
        subset["selection_top_margin"] = raw_margin
        selected = subset.iloc[0].copy()
        usage_by_family[str(selected["family_bucket"])] += 1
        usage_by_network[str(selected["simbench_network_id"])] += 1
        final_rows.append(selected)
        rows.append(subset)
    if rows:
        updated = pd.concat(rows, ignore_index=True)
    else:
        updated = candidates.copy()
        updated["selection_score"] = updated["similarity_score"]
        updated["selection_rank"] = updated["rank"]
        updated["selection_top_margin"] = pd.NA
    final = pd.DataFrame(final_rows).sort_values("depot_name").reset_index(drop=True) if final_rows else pd.DataFrame()
    return updated, final
