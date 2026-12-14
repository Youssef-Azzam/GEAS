from __future__ import annotations

import copy
import json
import math
import re
import sys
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
    "voltage_class_score": 0.25,
    "customer_density_score": 0.20,
    "peak_demand_scale_score": 0.20,
    "transformer_distribution_score": 0.15,
    "load_class_score": 0.20,
}
TOP_K_SIMBENCH = 3
TOP_K_BUSES = 5
HEADROOM_V_MIN = 0.95
HEADROOM_LOADING_MAX = 100.0
DEFAULT_PF = 0.95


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


def voltage_surrogate_score(target_voltage_class: str, simbench_voltage_class: str, depot_kva: float) -> float:
    if target_voltage_class == simbench_voltage_class:
        return 1.0
    if target_voltage_class == "LV" and simbench_voltage_class == "MV":
        return 0.55 if depot_kva >= 250.0 else 0.30
    if target_voltage_class == "MV" and simbench_voltage_class == "LV":
        return 0.50 if depot_kva <= 700.0 else 0.15
    if {target_voltage_class, simbench_voltage_class} <= {"MV", "HV"}:
        return 0.4
    return 0.0


def choose_simbench_pool(context_row: pd.Series, simbench_features: pd.DataFrame) -> pd.DataFrame:
    target = str(context_row["target_voltage_class"])
    depot_kva = float(context_row["depot_max_capacity_kva"])
    if target == "LV":
        if depot_kva > 350.0:
            return simbench_features[simbench_features["voltage_class"].isin(["LV", "MV"])].copy()
        return simbench_features[simbench_features["voltage_class"] == "LV"].copy()
    return simbench_features[simbench_features["voltage_class"].isin(["MV", "HV"])].copy()


def score_ukpn_to_simbench(ukpn_context: pd.DataFrame, simbench_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for _, context in ukpn_context.iterrows():
        pool = choose_simbench_pool(context, simbench_features)
        if pool.empty:
            pool = simbench_features.copy()
        for _, sb in pool.iterrows():
            comp = {
                "voltage_class_score": voltage_surrogate_score(str(context["target_voltage_class"]), str(sb["voltage_class"]), float(context["depot_max_capacity_kva"])),
                "customer_density_score": float(np.mean([log_similarity(context["customer_count_proxy"], sb["load_count"]), bounded_similarity(context["customer_count_proxy"], sb["n_buses"])])),
                "peak_demand_scale_score": log_similarity(context["peak_demand_kw_proxy"], sb["connected_load_total_kw"]),
                "transformer_distribution_score": float(np.mean([bounded_similarity(context["transformer_count_proxy"], sb["n_transformers"]), log_similarity(context["transformer_capacity_proxy_kva"], sb["transformer_capacity_total_kva"])])),
                "load_class_score": load_class_score(str(context["ukpn_load_class_proxy"]), str(sb["load_class_proxy"])),
            }
            score = sum(MATCH_WEIGHTS[k] * comp[k] for k in MATCH_WEIGHTS)
            rows.append(
                {
                    "ukpn_context_id": context["ukpn_context_id"],
                    "depot_name": context["depot_name"],
                    "depot_id": context["depot_id"],
                    "power_meter_site_id": context["power_meter_site_id"],
                    "ukpn_site_id": context["ukpn_site_id"],
                    "ukpn_class": context["ukpn_class"],
                    "simbench_network_id": sb["simbench_network_id"],
                    "rank": 0,
                    "similarity_score": score,
                    "matching_method": "rule_prefilter_weighted_knn",
                    "rationale": f"target {context['target_voltage_class']} vs {sb['voltage_class']}; peak {context['peak_demand_kw_proxy']:.0f} kW vs load {sb['connected_load_total_kw']:.0f} kW",
                    "voltage_class_score": comp["voltage_class_score"],
                    "customer_density_score": comp["customer_density_score"],
                    "peak_demand_scale_score": comp["peak_demand_scale_score"],
                    "transformer_distribution_score": comp["transformer_distribution_score"],
                    "load_class_score": comp["load_class_score"],
                    "review_status": "accepted",
                    "notes": "representative SimBench surrogate match from repaired depot-to-UKPN bridge",
                }
            )
    candidates = pd.DataFrame(rows).sort_values(["ukpn_context_id", "similarity_score", "simbench_network_id"], ascending=[True, False, True]).reset_index(drop=True)
    candidates["rank"] = candidates.groupby("ukpn_context_id").cumcount() + 1
    top = candidates.groupby("ukpn_context_id")["similarity_score"].max().reset_index(name="raw_top_score")
    second = (
        candidates.groupby("ukpn_context_id")
        .apply(lambda frame: frame["similarity_score"].iloc[1] if len(frame) > 1 else np.nan)
        .reset_index(name="raw_second_score")
    )
    top = top.merge(second, on="ukpn_context_id", how="left")
    top["raw_top_margin"] = top["raw_top_score"].fillna(0.0) - top["raw_second_score"].fillna(0.0)
    candidates = candidates.merge(top, on="ukpn_context_id", how="left")
    candidates["review_status"] = np.where(
        (candidates["similarity_score"] < 0.70) | ((candidates["rank"] == 1) & (candidates["raw_top_margin"] < 0.02)) | (candidates["voltage_class_score"] < 0.75),
        "manual_review",
        "accepted",
    )
    candidates = candidates[candidates["rank"] <= TOP_K_SIMBENCH].copy()
    final = candidates[candidates["rank"] == 1].copy()
    return candidates, final


RAW_TABLES_CACHE: dict[str, pd.DataFrame] | None = None


def load_raw_simbench_tables() -> dict[str, pd.DataFrame]:
    global RAW_TABLES_CACHE
    if RAW_TABLES_CACHE is None:
        tables = ReadAllTables(str(SIMBENCH_RAW_ROOT))
        if "power_plant" in tables and "res" in tables:
            common = sorted(set(tables["power_plant"].columns) & set(tables["res"].columns))
            overlap = len(tables["power_plant"][common].merge(tables["res"][common], how="inner"))
            if overlap == len(tables["power_plant"]) == len(tables["res"]):
                tables["power_plant"] = tables["power_plant"].iloc[0:0].copy()
        RAW_TABLES_CACHE = tables
    return RAW_TABLES_CACHE


def filter_raw_tables(tables: dict[str, pd.DataFrame], network_id: str) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for key, frame in tables.items():
        if "subnet" not in frame.columns or key in {"line_type", "transformer_type", "load_profile", "res_profile", "study_case", "measurement"}:
            out[key] = frame.copy()
        else:
            out[key] = frame[frame["subnet"].map(parse_root_network_id) == network_id].copy()
    return out


def build_net_for_network(network_id: str) -> Any:
    tables = filter_raw_tables(load_raw_simbench_tables(), network_id)
    net, grid_index = BuildNet(tables, feeder_id=network_id)
    source_mode = "direct"
    if len(net.ext_grid) == 0 and len(net.trafo) > 0:
        slack_bus = int(net.trafo.iloc[0]["hv_bus"])
        pp.create_ext_grid(net, bus=slack_bus, vm_pu=1.0, va_degree=0.0, name=f"{network_id}_synthetic_slack")
        source_mode = "synthetic_slack_at_trafo_hv"
    elif len(net.ext_grid) == 0 and len(net.bus) > 0:
        slack_bus = int(net.bus.index[0])
        pp.create_ext_grid(net, bus=slack_bus, vm_pu=1.0, va_degree=0.0, name=f"{network_id}_synthetic_slack")
        source_mode = "synthetic_slack_at_first_bus"
    return net, grid_index, source_mode, str(validate_net_sanity(net))


def line_capacity_kva(max_i_ka: Any, vn_kv: Any) -> float:
    if pd.isna(max_i_ka) or pd.isna(vn_kv):
        return 0.0
    current_ka = float(max_i_ka)
    if current_ka > 20.0:
        current_ka = current_ka / 1000.0
    return math.sqrt(3.0) * float(vn_kv) * current_ka * 1000.0


def build_bus_features(net: Any) -> pd.DataFrame:
    buses = net.bus.copy().reset_index().rename(columns={"index": "bus_idx"})
    buses["connected_load_kva"] = 0.0
    buses["adjacent_line_capacity_kva"] = 0.0
    buses["adjacent_trafo_capacity_kva"] = 0.0
    buses["candidate_role"] = np.where(buses["type"].astype(str).str.contains("b", case=False, na=False), "busbar", "other")
    if len(net.load) > 0:
        load_df = net.load.copy()
        load_df["load_kva"] = np.sqrt((load_df["p_mw"] * 1000.0) ** 2 + (load_df["q_mvar"] * 1000.0) ** 2)
        load_rollup = load_df.groupby("bus")["load_kva"].sum()
        buses.loc[buses["bus_idx"].isin(load_rollup.index), "connected_load_kva"] = buses["bus_idx"].map(load_rollup).fillna(0.0)
        buses.loc[buses["bus_idx"].isin(load_rollup.index), "candidate_role"] = "load_bus"
    line_caps = {}
    if len(net.line) > 0:
        for _, row in net.line.iterrows():
            for bus_col in ["from_bus", "to_bus"]:
                bus_idx = int(row[bus_col])
                vn_kv = float(net.bus.at[bus_idx, "vn_kv"])
                line_caps[bus_idx] = max(line_caps.get(bus_idx, 0.0), line_capacity_kva(row.get("max_i_ka"), vn_kv))
    buses["adjacent_line_capacity_kva"] = buses["bus_idx"].map(line_caps).fillna(0.0)
    trafo_caps = {}
    if len(net.trafo) > 0:
        for _, row in net.trafo.iterrows():
            cap = float(row.get("sn_mva", 0.0)) * 1000.0
            trafo_caps[int(row["hv_bus"])] = max(trafo_caps.get(int(row["hv_bus"]), 0.0), cap)
            trafo_caps[int(row["lv_bus"])] = max(trafo_caps.get(int(row["lv_bus"]), 0.0), cap)
    buses["adjacent_trafo_capacity_kva"] = buses["bus_idx"].map(trafo_caps).fillna(0.0)
    buses["node_rated_capacity_kva"] = buses.apply(
        lambda row: max(float(row["adjacent_line_capacity_kva"]), float(row["adjacent_trafo_capacity_kva"]), float(row["connected_load_kva"]) * 1.5, 50.0),
        axis=1,
    )
    buses["is_ext_grid_bus"] = buses["bus_idx"].isin(net.ext_grid["bus"].tolist() if len(net.ext_grid) > 0 else [])
    buses["structural_fit"] = np.where(buses["candidate_role"] == "load_bus", 1.0, np.where(buses["candidate_role"] == "busbar", 0.8, 0.6))
    return buses.sort_values(["node_rated_capacity_kva", "connected_load_kva", "bus_idx"], ascending=[False, False, True]).reset_index(drop=True)


def runpp_ok(net: Any) -> bool:
    try:
        pp.runpp(net, numba=False, algorithm="nr", max_iteration=50, init="auto")
        return True
    except Exception:
        return False


def current_max_loading(frame: pd.DataFrame) -> float:
    if frame is None or frame.empty or "loading_percent" not in frame.columns:
        return 0.0
    return float(pd.to_numeric(frame["loading_percent"], errors="coerce").fillna(0.0).max())


def depot_q_mvar(active_kw: float) -> float:
    phi = math.acos(DEFAULT_PF)
    return (active_kw * math.tan(phi)) / 1000.0


def estimate_headroom_kw(net: Any, bus_idx: int, max_kw: float) -> tuple[float, dict[str, Any]]:
    base = copy.deepcopy(net)
    if not runpp_ok(base):
        return 0.0, {"baseline_ok": False}
    base_vmin = float(pd.to_numeric(base.res_bus["vm_pu"], errors="coerce").min())
    base_loading = max(current_max_loading(getattr(base, "res_line", pd.DataFrame())), current_max_loading(getattr(base, "res_trafo", pd.DataFrame())))
    if base_vmin < HEADROOM_V_MIN or base_loading > HEADROOM_LOADING_MAX:
        return 0.0, {"baseline_ok": False, "baseline_v_min_pu": base_vmin, "baseline_loading_max_pct": base_loading}
    low, high, best = 0.0, max_kw, 0.0
    for _ in range(12):
        mid = (low + high) / 2.0
        trial = copy.deepcopy(net)
        pp.create_load(trial, bus=bus_idx, p_mw=mid / 1000.0, q_mvar=depot_q_mvar(mid), name=f"probe_{bus_idx}")
        if not runpp_ok(trial):
            high = mid
            continue
        vmin = float(pd.to_numeric(trial.res_bus["vm_pu"], errors="coerce").min())
        loading = max(current_max_loading(getattr(trial, "res_line", pd.DataFrame())), current_max_loading(getattr(trial, "res_trafo", pd.DataFrame())))
        if vmin >= HEADROOM_V_MIN and loading <= HEADROOM_LOADING_MAX:
            best = mid
            low = mid
        else:
            high = mid
        if high - low < 5.0:
            break
    return best, {"baseline_ok": True, "baseline_v_min_pu": base_vmin, "baseline_loading_max_pct": base_loading}


def classify_capacity(available_kva: float, depot_kva: float) -> tuple[str, float]:
    ratio = available_kva / max(depot_kva, 1.0)
    if ratio >= 1.25:
        return "ok", ratio
    if ratio >= 1.0:
        return "tight", ratio
    if ratio >= 0.85:
        return "risky", ratio
    return "exceeds", ratio


def voltage_preference(depot_kva: float, vn_kv: float) -> float:
    voltage_class = classify_voltage_class(vn_kv)
    if depot_kva <= 150.0:
        return 1.0 if voltage_class == "LV" else 0.6
    if depot_kva <= 300.0:
        return 0.95 if voltage_class == "LV" else 0.75
    if depot_kva <= 1000.0:
        return 0.8 if voltage_class == "LV" else 1.0
    return 0.25 if voltage_class == "LV" else 1.0


def place_depots_on_nodes(ukpn_context: pd.DataFrame, simbench_final: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    context = ukpn_context.merge(
        simbench_final[
            [
                "ukpn_context_id",
                "simbench_network_id",
                "similarity_score",
                "review_status",
            ]
        ].rename(columns={"review_status": "simbench_review_status"}),
        on="ukpn_context_id",
        how="left",
    )
    network_cache: dict[str, Any] = {}
    bus_cache: dict[str, pd.DataFrame] = {}
    headroom_cache: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
    candidate_rows: list[dict[str, Any]] = []

    for _, row in context.sort_values(["depot_max_capacity_kva", "depot_name"], ascending=[False, True]).iterrows():
        network_id = row["simbench_network_id"]
        if pd.isna(network_id):
            continue
        if network_id not in network_cache:
            network_cache[network_id] = build_net_for_network(str(network_id))
            bus_cache[network_id] = build_bus_features(network_cache[network_id][0])
        net, _, source_mode, _ = network_cache[network_id]
        buses = bus_cache[network_id].copy()
        if row["target_voltage_class"] == "LV":
            buses = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 1.0)].copy()
        else:
            buses = buses[(~buses["is_ext_grid_bus"]) & (buses["vn_kv"] <= 35.0)].copy()
        if buses.empty:
            buses = bus_cache[network_id][~bus_cache[network_id]["is_ext_grid_bus"]].copy()
        shortlist = buses.sort_values(["structural_fit", "node_rated_capacity_kva", "connected_load_kva"], ascending=[False, False, False]).head(max(TOP_K_BUSES * 2, 8))
        for _, bus in shortlist.iterrows():
            cache_key = (str(network_id), int(bus["bus_idx"]))
            if cache_key not in headroom_cache:
                headroom_cache[cache_key] = estimate_headroom_kw(net, int(bus["bus_idx"]), max(4000.0, float(row["depot_max_capacity_kva"]) * 1.5))
            headroom_kw, baseline = headroom_cache[cache_key]
            available_kva = headroom_kw / DEFAULT_PF
            capacity_status, ratio = classify_capacity(available_kva, float(row["depot_max_capacity_kva"]))
            headroom_pct = (available_kva - float(row["depot_max_capacity_kva"])) / max(float(row["depot_max_capacity_kva"]), 1.0) * 100.0
            headroom_score = min(max(ratio, 0.0), 1.25) / 1.25
            volt_score = voltage_preference(float(row["depot_max_capacity_kva"]), float(bus["vn_kv"]))
            placement_score = 0.55 * headroom_score + 0.25 * volt_score + 0.20 * float(bus["structural_fit"])
            confidence = 0.30 * float(row["confidence"]) + 0.35 * float(row["similarity_score"]) + 0.35 * placement_score
            review_status = "manual_review" if (capacity_status in {"risky", "exceeds"}) or (confidence < 0.72) or (not baseline.get("baseline_ok", False)) else "accepted"
            candidate_rows.append(
                {
                    "depot_name": row["depot_name"],
                    "depot_id": row["depot_id"],
                    "power_meter_site_id": row["power_meter_site_id"],
                    "ukpn_context_id": row["ukpn_context_id"],
                    "simbench_network_id": network_id,
                    "candidate_node": bus["name"],
                    "bus_idx": int(bus["bus_idx"]),
                    "node_rated_capacity_kva": float(bus["node_rated_capacity_kva"]),
                    "available_headroom_kva": available_kva,
                    "depot_max_capacity_kva": float(row["depot_max_capacity_kva"]),
                    "capacity_headroom_percent": headroom_pct,
                    "capacity_plausibility_status": capacity_status,
                    "placement_score": placement_score,
                    "rank": 0,
                    "confidence": confidence,
                    "review_status": review_status,
                    "notes": f"SimBench node candidate from {source_mode}; available headroom {available_kva:.1f} kVA vs depot demand {float(row['depot_max_capacity_kva']):.1f} kVA",
                }
            )
    candidates = pd.DataFrame(candidate_rows).sort_values(["depot_name", "placement_score", "confidence", "available_headroom_kva"], ascending=[True, False, False, False]).reset_index(drop=True)
    if not candidates.empty:
        candidates["rank"] = candidates.groupby("depot_name").cumcount() + 1
    final = candidates[candidates["rank"] == 1].copy()
    final = final.rename(columns={"candidate_node": "primary_injection_node"})
    return candidates, final


def write_phase3_reports(
    ukpn_context: pd.DataFrame,
    simbench_features: pd.DataFrame,
    simbench_final: pd.DataFrame,
    node_final: pd.DataFrame,
) -> None:
    report_1 = "\n".join(
        [
            "# UKPN to SimBench Bridge Report v2",
            "",
            "This is a representative surrogate bridge from the repaired depot-to-UKPN mapping into executable SimBench archetypes. It is not exact feeder truth.",
            "",
            "## Final UKPN -> SimBench picks",
            "",
            markdown_table(
                simbench_final[
                    [
                        "depot_name",
                        "ukpn_site_id",
                        "simbench_network_id",
                        "similarity_score",
                        "raw_top_margin",
                        "review_status",
                    ]
                ].round(3)
            ),
            "",
            "## Context summary",
            "",
            f"- UKPN contexts: `{len(ukpn_context)}`",
            f"- SimBench candidate networks considered: `{simbench_features['simbench_network_id'].nunique()}`",
        ]
    )
    write_text(REPO_ROOT / "reports" / "ukpn_to_simbench_bridge_report_v2.md", report_1)

    report_2 = "\n".join(
        [
            "# Depot to SimBench Node Report v2",
            "",
            "Each row below is the selected surrogate injection node for a depot inside the chosen SimBench network.",
            "",
            markdown_table(
                node_final[
                    [
                        "depot_name",
                        "simbench_network_id",
                        "primary_injection_node",
                        "node_rated_capacity_kva",
                        "depot_max_capacity_kva",
                        "available_headroom_kva",
                        "capacity_headroom_percent",
                        "capacity_plausibility_status",
                        "confidence",
                        "review_status",
                    ]
                ].round(3)
            ),
        ]
    )
    write_text(REPO_ROOT / "reports" / "depot_to_simbench_node_report_v2.md", report_2)

    report_3 = "\n".join(
        [
            "# Phase 3 Completion Status v2",
            "",
            "Phase 3 is now complete under the representative hybrid twin scope.",
            "",
            "## What is complete",
            "",
            "- repaired depot identity crosswalk",
            "- repaired depot -> UKPN bridge",
            "- UKPN -> SimBench surrogate archetype mapping",
            "- depot -> SimBench node placement with power-flow-based headroom checks",
            "",
            "## What remains approximate",
            "",
            "- SimBench remains a surrogate executable network, not exact UKPN feeder truth",
            "- low-margin dense urban matches remain reviewable even when physically plausible",
            "",
            "## Final counts",
            "",
            f"- final archetype rows: `{len(simbench_final)}`",
            f"- final node placement rows: `{len(node_final)}`",
            f"- node placements needing review: `{int((node_final['review_status'] == 'manual_review').sum())}`",
        ]
    )
    write_text(REPO_ROOT / "reports" / "phase3_completion_status_v2.md", report_3)


def write_phase3_notebooks() -> None:
    nb1 = nbf.v4.new_notebook()
    nb1.cells = [
        nbf.v4.new_markdown_cell("# UKPN to SimBench Bridge v2"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root/'bridge').exists() and (root.parent/'bridge').exists(): root = root.parent\n"
            "simbench_features = pd.read_csv(root/'canonical'/'simbench'/'simbench_network_features_v2.csv')\n"
            "ukpn_context = pd.read_csv(root/'bridge'/'ukpn_context_features_v2.csv')\n"
            "candidates = pd.read_csv(root/'bridge'/'ukpn_to_simbench_archetype_candidates_v2.csv')\n"
            "final = pd.read_csv(root/'bridge'/'ukpn_to_simbench_archetype_final_v2.csv')\n"
            "display(ukpn_context)\n"
            "display(simbench_features.head(20))\n"
            "display(candidates)\n"
            "display(final)"
        ),
    ]
    write_text(REPO_ROOT / "notebooks" / "06_ukpn_to_simbench_bridge_v2.ipynb", nbf.writes(nb1))

    nb2 = nbf.v4.new_notebook()
    nb2.cells = [
        nbf.v4.new_markdown_cell("# Phase 3 SimBench Visualization v2"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nroot = Path.cwd()\nif not (root/'bridge').exists() and (root.parent/'bridge').exists(): root = root.parent\n"
            "ukpn = pd.read_csv(root/'bridge'/'depot_to_ukpn_final_v2.csv')\n"
            "node = pd.read_csv(root/'bridge'/'depot_to_simbench_node_final_v2.csv')\n"
            "summary = ukpn.merge(node, on=['depot_name','depot_id','power_meter_site_id'], how='left')\n"
            "display(summary[['depot_name','chosen_ukpn_candidate','simbench_network_id','primary_injection_node','review_status_x','review_status_y']])\n"
            "coords = ukpn['candidate_geo_text'].str.split(',', expand=True)\n"
            "ukpn['ukpn_lat'] = coords[0].astype(float)\n"
            "ukpn['ukpn_lon'] = coords[1].astype(float)\n"
            "fig, ax = plt.subplots(figsize=(7,7))\n"
            "ax.scatter(ukpn['lon'], ukpn['lat'], c='tab:red', label='Depot')\n"
            "ax.scatter(ukpn['ukpn_lon'], ukpn['ukpn_lat'], c='tab:blue', label='UKPN anchor')\n"
            "for _, row in ukpn.iterrows():\n"
            "    ax.plot([row['lon'], row['ukpn_lon']], [row['lat'], row['ukpn_lat']], color='gray', alpha=0.5)\n"
            "    ax.text(row['lon'], row['lat'], row['depot_name'], fontsize=8)\n"
            "ax.legend()\n"
            "ax.set_title('Depot to UKPN anchor')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## Phase 3 Completion Status\n\n"
            "- What is now complete: the repaired bridge now reaches SimBench archetypes and explicit injection nodes.\n"
            "- What remains approximate: the selected SimBench feeder is still a surrogate archetype.\n"
            "- Why this is surrogate only: UKPN public data gives anchor context, not exact public feeder topology."
        ),
    ]
    write_text(REPO_ROOT / "notebooks" / "07_phase3_simbench_visualization_v2.ipynb", nbf.writes(nb2))


def main() -> None:
    simbench_features = build_simbench_network_features()
    ukpn_context = build_ukpn_context_features()
    simbench_candidates, simbench_final = score_ukpn_to_simbench(ukpn_context, simbench_features)
    node_candidates, node_final = place_depots_on_nodes(ukpn_context, simbench_final)

    ensure_parent(REPO_ROOT / "canonical" / "simbench" / "simbench_network_features_v2.csv")
    simbench_features.to_csv(REPO_ROOT / "canonical" / "simbench" / "simbench_network_features_v2.csv", index=False)
    simbench_features.to_parquet(REPO_ROOT / "canonical" / "simbench" / "simbench_network_features_v2.parquet", index=False)
    ukpn_context.to_csv(REPO_ROOT / "bridge" / "ukpn_context_features_v2.csv", index=False)
    simbench_candidates.to_csv(REPO_ROOT / "bridge" / "ukpn_to_simbench_archetype_candidates_v2.csv", index=False)
    simbench_final.to_csv(REPO_ROOT / "bridge" / "ukpn_to_simbench_archetype_final_v2.csv", index=False)
    node_candidates.to_csv(REPO_ROOT / "bridge" / "depot_to_simbench_node_candidates_v2.csv", index=False)
    node_final.to_csv(REPO_ROOT / "bridge" / "depot_to_simbench_node_final_v2.csv", index=False)

    write_phase3_reports(ukpn_context, simbench_features, simbench_final, node_final)
    write_phase3_notebooks()

    print(
        json.dumps(
            {
                "ukpn_context_count": int(len(ukpn_context)),
                "simbench_candidate_rows": int(len(simbench_candidates)),
                "simbench_final_rows": int(len(simbench_final)),
                "node_candidate_rows": int(len(node_candidates)),
                "node_final_rows": int(len(node_final)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
