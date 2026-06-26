"""Build thesis evidence pack for the PyLoVo/UPRN/SimBench implementation story."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.patches import FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "implementation_root" / "reports"
THESIS = ROOT / "thesis"
FIG_DIR = THESIS / "diagrams" / "compiled"
CHAPTERS = THESIS / "chapters"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def latex_escape(value: Any) -> str:
    text = str(value)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in repl.items():
        text = text.replace(old, new)
    return text


def bool_sum(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int(series.astype("boolean").fillna(False).sum())


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def copy_figure(src: Path, dst_name: str) -> str | None:
    if not src.exists():
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dst = FIG_DIR / dst_name
    shutil.copy2(src, dst)
    return f"diagrams/compiled/{dst_name}"


def label_summary(label_root: Path, label: str) -> dict[str, Any]:
    df = read_parquet(label_root / "labels.parquet")
    if df.empty:
        return {
            "label": label,
            "exists": False,
            "rows": 0,
            "areas": 0,
            "class_distribution": {},
            "production_distribution": {},
            "stress_distribution": {},
            "converged": 0,
            "gnn_valid": 0,
            "full48_production": 0,
            "peak_stress": 0,
            "production_mid_no_ev": {},
            "production_high_no_ev": {},
        }
    prod = df[df.get("production_proxy", False).fillna(False).astype(bool)] if "production_proxy" in df else pd.DataFrame()
    stress = df[df.get("stress_training", False).fillna(False).astype(bool)] if "stress_training" in df else pd.DataFrame()
    mid = df[df.get("scenario_family", "").astype(str).eq("production_base_no_ev")] if "scenario_family" in df else pd.DataFrame()
    high = df[df.get("scenario_family", "").astype(str).eq("production_base_no_ev_high_admd")] if "scenario_family" in df else pd.DataFrame()
    return {
        "label": label,
        "exists": True,
        "rows": int(len(df)),
        "areas": int(df["secondary_area_id"].nunique()) if "secondary_area_id" in df else 0,
        "class_distribution": df["primary_class"].fillna("UNKNOWN").value_counts().to_dict() if "primary_class" in df else {},
        "production_distribution": prod["primary_class"].fillna("UNKNOWN").value_counts().to_dict() if not prod.empty else {},
        "stress_distribution": stress["primary_class"].fillna("UNKNOWN").value_counts().to_dict() if not stress.empty else {},
        "converged": bool_sum(df.get("pf_converged", pd.Series(dtype=bool))),
        "gnn_valid": bool_sum(df.get("label_valid_for_gnn", pd.Series(dtype=bool))),
        "full48_production": int(len(prod[prod.get("pf_mode_used", "").astype(str).eq("full48")])) if not prod.empty and "pf_mode_used" in prod else 0,
        "peak_stress": int(len(stress[stress.get("pf_mode_used", "").astype(str).eq("peak")])) if not stress.empty and "pf_mode_used" in stress else 0,
        "production_mid_no_ev": mid["primary_class"].fillna("UNKNOWN").value_counts().to_dict() if not mid.empty else {},
        "production_high_no_ev": high["primary_class"].fillna("UNKNOWN").value_counts().to_dict() if not high.empty else {},
    }


def topology_summary(root: Path, label: str) -> dict[str, Any]:
    nodes = read_parquet(root / "electrical_nodes.parquet")
    edges = read_parquet(root / "electrical_edges.parquet")
    terms = read_parquet(root / "service_terminals.parquet")
    qa = read_parquet(root / "topology_qa.parquet")
    return {
        "label": label,
        "exists": root.exists(),
        "areas": int(qa["secondary_area_id"].nunique()) if not qa.empty and "secondary_area_id" in qa else 0,
        "nodes": int(len(nodes)),
        "edges": int(len(edges)),
        "service_terminals": int(len(terms)),
        "visual_hard": bool_sum(qa.get("visual_hard", pd.Series(dtype=bool))) if not qa.empty else 0,
        "density_hard": bool_sum(qa.get("density_hard", pd.Series(dtype=bool))) if not qa.empty else 0,
        "topology_hard": bool_sum(qa.get("topology_hard", pd.Series(dtype=bool))) if not qa.empty else 0,
        "median_p95_lateral_m": float(pd.to_numeric(qa.get("p95_service_lateral_length_m", pd.Series(dtype=float)), errors="coerce").median()) if not qa.empty else math.nan,
        "median_root_support_ratio": float(pd.to_numeric(qa.get("root_to_unique_terminal_support_ratio", pd.Series(dtype=float)), errors="coerce").median()) if not qa.empty else math.nan,
        "median_direct_root_ratio": float(pd.to_numeric(qa.get("direct_root_to_terminal_ratio", pd.Series(dtype=float)), errors="coerce").median()) if not qa.empty else math.nan,
    }


def grouped_topology_metrics(*frames: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if df.empty:
        return pd.DataFrame()
    df = df[~df["missing"].fillna(False).astype(bool)].copy()
    numeric = [
        "service_terminal_count",
        "direct_root_to_terminal_ratio",
        "root_to_unique_terminal_support_ratio",
        "terminal_depth_mean",
        "p95_service_lateral_length_m",
        "road_alignment_score",
        "chord_crossing_count",
        "outgoing_feeder_count",
    ]
    for col in numeric:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    grouped = df.groupby("version").agg(
        areas=("secondary_area_id", "nunique"),
        terminals_median=("service_terminal_count", "median"),
        terminals_total=("service_terminal_count", "sum"),
        direct_root_ratio_median=("direct_root_to_terminal_ratio", "median"),
        root_support_ratio_median=("root_to_unique_terminal_support_ratio", "median"),
        depth_mean_median=("terminal_depth_mean", "median"),
        p95_lateral_median=("p95_service_lateral_length_m", "median"),
        road_alignment_median=("road_alignment_score", "median"),
        chord_crossings_total=("chord_crossing_count", "sum"),
        visual_hard=("visual_hard", lambda s: bool_sum(s)),
        density_hard=("density_hard", lambda s: bool_sum(s)),
        topology_hard=("topology_hard", lambda s: bool_sum(s)),
    ).reset_index()
    return grouped


def draw_methodology_evolution(path: Path) -> None:
    stages = [
        ("Phase 3.9\nPyLoVo sparse", "Road/PyLoVo seed\nbut demand density too low", "#f8c471"),
        ("UPRN/building\nsidecar", "Dense terminals\nbut functionally star-like", "#ec7063"),
        ("5-area hybrid\n001", "Road-routed UPRN\n+ SimBench shapes", "#85c1e9"),
        ("Fix1", "Cable sizing,\nfeeder splitting,\nADMD calibration", "#58d68d"),
        ("20/100-area\nscaling", "QA-gated labels,\nKaggle export", "#82e0aa"),
    ]
    plt.figure(figsize=(14, 4.6))
    ax = plt.gca()
    ax.axis("off")
    for i, (title, desc, color) in enumerate(stages):
        x = i * 2.7
        ax.text(x, 0.72, title, ha="center", va="center", fontsize=12, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.55", fc=color, ec="#273746", lw=1.4))
        ax.text(x, 0.25, desc, ha="center", va="center", fontsize=9.5)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.92, 0.72), (x + 1.78, 0.72), arrowstyle="-|>",
                                         mutation_scale=16, lw=1.8, color="#273746"))
            ax.text(x + 1.35, 0.96, "gate / diagnosis", ha="center", fontsize=8, color="#566573")
    ax.set_xlim(-1, (len(stages) - 1) * 2.7 + 1)
    ax.set_ylim(0, 1.25)
    savefig(path)


def draw_failure_modes(path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    titles = ["Sparse EV/snap-point topology", "UPRN sidecar functional star", "Fix1 road-routed hybrid"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.1, 1.1)
        ax.scatter([0], [0], marker="s", s=140, c="#1f618d", label="Transformer")
    # sparse
    ax = axes[0]
    pts = [(-0.8, 0.7), (0.75, 0.55), (-0.55, -0.55)]
    for p in pts:
        ax.plot([0, p[0]], [0, p[1]], c="#7f8c8d", lw=2)
        ax.scatter([p[0]], [p[1]], c="#f5b041", s=70)
    ax.text(0, -0.95, "Too few service terminals;\nEV/demand snap points dominate density.", ha="center", fontsize=9)
    # star
    ax = axes[1]
    for ang in [0, 40, 80, 130, 190, 245, 300]:
        r = 0.82
        x = r * math.cos(math.radians(ang))
        y = r * math.sin(math.radians(ang))
        sx, sy = 0.38 * x, 0.38 * y
        ax.plot([0, sx], [0, sy], c="#cb4335", lw=1.8)
        ax.plot([sx, x], [sy, y], c="#884ea0", lw=1.6)
        ax.scatter([sx], [sy], c="#cb4335", s=42)
        ax.scatter([x], [y], c="#27ae60", s=52)
    ax.text(0, -0.95, "Density improved, but root degree\ntracks terminal count: depth = 2.", ha="center", fontsize=9)
    # hybrid
    ax = axes[2]
    trunk = [(0, 0), (-0.15, 0.15), (-0.28, 0.38), (-0.45, 0.62)]
    branch1 = [(-0.15, 0.15), (0.25, 0.24), (0.65, 0.38)]
    branch2 = [(-0.28, 0.38), (-0.75, 0.25)]
    branch3 = [(-0.12, -0.05), (0.1, -0.33), (0.45, -0.55)]
    for line in [trunk, branch1, branch2, branch3]:
        xs, ys = zip(*line)
        ax.plot(xs, ys, c="#1e8449", lw=3)
    for p in [(-0.5,0.72),(-0.7,0.12),(0.74,0.5),(0.58,-0.72),(0.2,-0.48)]:
        attach = min([q for line in [trunk, branch1, branch2, branch3] for q in line], key=lambda q: (q[0]-p[0])**2+(q[1]-p[1])**2)
        ax.plot([attach[0], p[0]], [attach[1], p[1]], c="#117a65", lw=1.2, ls="--")
        ax.scatter([p[0]], [p[1]], c="#27ae60", s=52)
    ax.text(0, -0.95, "Shared road-routed feeder/backbone;\nshort service laterals; EV kept separate.", ha="center", fontsize=9)
    savefig(path)


def draw_load_separation(path: Path) -> None:
    plt.figure(figsize=(12, 5.2))
    ax = plt.gca()
    ax.axis("off")
    boxes = [
        (0.08, 0.68, "UKPN secondary area\npolygon + transformer", "#aed6f1"),
        (0.08, 0.30, "OS UPRN + buildings\npremises evidence", "#a9dfbf"),
        (0.40, 0.68, "OS roads + PyLoVo prior\nrouting evidence", "#f9e79f"),
        (0.40, 0.30, "Canonical SimBench\nnormalized temporal shapes", "#d7bde2"),
        (0.72, 0.68, "Road-routed LV topology\nbackbone/branch/laterals", "#82e0aa"),
        (0.72, 0.30, "Scenario injections\nbase + public EV stress", "#f5b7b1"),
    ]
    for x, y, text, color in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=10.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.6", fc=color, ec="#273746", lw=1.2))
    arrows = [((0.18,0.68),(0.31,0.68)),((0.18,0.30),(0.31,0.30)),((0.50,0.68),(0.63,0.68)),((0.50,0.30),(0.63,0.30)),((0.72,0.58),(0.72,0.42))]
    for a,b in arrows:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>", mutation_scale=16, lw=1.7, color="#273746"))
    ax.text(0.40,0.08,"Rule: SimBench contributes shape only. It never supplies London topology, cable sizes, transformer ratings, or raw UK magnitudes.", ha="center", fontsize=10, color="#922b21")
    savefig(path)


def draw_terminal_hotfix(path: Path) -> None:
    plt.figure(figsize=(12, 4.8))
    ax = plt.gca()
    ax.axis("off")
    ax.text(0.15, 0.75, "Remote worker\narea LPN-S000000008356", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.45", fc="#fadbd8", ec="#922b21"), fontsize=10, fontweight="bold")
    ax.text(0.50, 0.75, "Empty/incomplete\nterminal schema", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.45", fc="#f9e79f", ec="#7d6608"), fontsize=10, fontweight="bold")
    ax.text(0.85, 0.75, "KeyError:\nterminal_weight", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.45", fc="#f5b7b1", ec="#922b21"), fontsize=10, fontweight="bold")
    ax.text(0.50, 0.28, "Hotfix: enforce service-terminal schema,\nreconstruct terminal_weight from customer/UPRN/building evidence,\nand create caveated fallback terminal for no-evidence areas.", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.55", fc="#d5f5e3", ec="#1e8449"), fontsize=10.5)
    for a,b in [((0.25,0.75),(0.38,0.75)),((0.62,0.75),(0.75,0.75)),((0.85,0.62),(0.56,0.38))]:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>", mutation_scale=16, lw=1.8, color="#273746"))
    ax.text(0.5,0.05,"The fix does not claim hidden cable truth; it keeps the area usable while carrying a caveat into QA and labels.", ha="center", fontsize=9.5)
    savefig(path)


def make_plots(metrics: dict[str, Any]) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs: dict[str, str] = {}
    draw_methodology_evolution(FIG_DIR / "fig4_06_pylovo_methodology_evolution.png")
    figs["methodology_evolution"] = "diagrams/compiled/fig4_06_pylovo_methodology_evolution.png"
    draw_failure_modes(FIG_DIR / "fig4_07_topology_failure_modes_schematic.png")
    figs["failure_modes"] = "diagrams/compiled/fig4_07_topology_failure_modes_schematic.png"
    draw_load_separation(FIG_DIR / "fig4_13_simbench_ev_load_separation.png")
    figs["load_separation"] = "diagrams/compiled/fig4_13_simbench_ev_load_separation.png"
    draw_terminal_hotfix(FIG_DIR / "fig4_14_terminal_weight_hotfix_failure.png")
    figs["terminal_hotfix"] = "diagrams/compiled/fig4_14_terminal_weight_hotfix_failure.png"

    grouped = metrics["topology_grouped"]
    if not grouped.empty:
        plot_df = grouped.set_index("version").loc[:, ["direct_root_ratio_median", "root_support_ratio_median", "p95_lateral_median", "road_alignment_median"]]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for ax, col, title in zip(axes.ravel(), plot_df.columns, ["Direct root-terminal ratio", "Root unique support ratio", "Median p95 lateral length (m)", "Road alignment score"]):
            plot_df[col].sort_values().plot(kind="barh", ax=ax, color="#2e86c1")
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.25)
        savefig(FIG_DIR / "fig4_08_topology_metrics_evolution.png")
        figs["topology_metrics"] = "diagrams/compiled/fig4_08_topology_metrics_evolution.png"

    labels = pd.DataFrame(metrics["label_summaries"])
    if not labels.empty:
        classes = sorted(set(k for d in labels["class_distribution"] for k in d.keys()))
        dist = pd.DataFrame([{c: row["class_distribution"].get(c, 0) for c in classes} | {"run": row["label"]} for _, row in labels.iterrows()]).set_index("run")
        dist.plot(kind="bar", stacked=True, figsize=(13, 5.5), color=["#58d68d", "#f7dc6f", "#ec7063", "#85929e", "#85c1e9"][: len(classes)])
        plt.title("PF label class distribution across topology/scenario generations")
        plt.ylabel("Label rows")
        plt.xticks(rotation=30, ha="right")
        plt.grid(axis="y", alpha=0.25)
        savefig(FIG_DIR / "fig4_09_pf_label_distribution_evolution.png")
        figs["pf_distribution"] = "diagrams/compiled/fig4_09_pf_label_distribution_evolution.png"

    admd_files = sorted(REPORTS.glob("pylovo_backbone_uprn_simbench_fix1*_admd_sensitivity.csv"))
    admd = pd.concat([read_csv(p).assign(source=p.stem) for p in admd_files if p.exists()], ignore_index=True) if admd_files else pd.DataFrame()
    if not admd.empty and {"admd_kw_per_customer", "primary_class"}.issubset(admd.columns):
        pivot = pd.crosstab(admd["admd_kw_per_customer"], admd["primary_class"])
        pivot.plot(kind="bar", stacked=True, figsize=(10, 5), color={"SAFE": "#58d68d", "NEAR": "#f7dc6f", "VIOLATION": "#ec7063", "INFEASIBLE": "#85929e"})
        plt.title("ADMD sensitivity: base no-EV outcome counts")
        plt.xlabel("ADMD kW/customer")
        plt.ylabel("Area-scenario count")
        plt.grid(axis="y", alpha=0.25)
        savefig(FIG_DIR / "fig4_10_admd_sensitivity_fix1.png")
        figs["admd_sensitivity"] = "diagrams/compiled/fig4_10_admd_sensitivity_fix1.png"

    cable_files = sorted(REPORTS.glob("pylovo_backbone_uprn_simbench_fix1*_cable_sizing_report.csv"))
    cable = pd.concat([read_csv(p).assign(source=p.stem) for p in cable_files if p.exists()], ignore_index=True) if cable_files else pd.DataFrame()
    feeder_files = sorted(REPORTS.glob("pylovo_backbone_uprn_simbench_fix1*_feeder_split_report.csv"))
    feeder = pd.concat([read_csv(p).assign(source=p.stem) for p in feeder_files if p.exists()], ignore_index=True) if feeder_files else pd.DataFrame()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if not cable.empty and "cable_class" in cable:
        cable["cable_class"].fillna("unknown").value_counts().head(10).sort_values().plot(kind="barh", ax=axes[0], color="#2e86c1")
    axes[0].set_title("Fix1 cable-class assignment count")
    axes[0].grid(axis="x", alpha=0.25)
    if not feeder.empty and "downstream_customers" in feeder:
        pd.to_numeric(feeder["downstream_customers"], errors="coerce").dropna().plot(kind="hist", ax=axes[1], bins=20, color="#27ae60")
    axes[1].set_title("Outgoing feeder downstream customers")
    axes[1].grid(axis="y", alpha=0.25)
    savefig(FIG_DIR / "fig4_11_cable_class_and_feeder_split.png")
    figs["cable_feeder"] = "diagrams/compiled/fig4_11_cable_class_and_feeder_split.png"

    batch_rows = []
    for p in sorted(REPORTS.glob("pylovo_backbone_uprn_simbench_fix1_sleep1000_batch*_100_verdict.json")):
        data = read_json(p)
        m = data.get("acceptance_metrics", data.get("metrics", {})) or data
        batch_rows.append({
            "batch": p.stem.replace("pylovo_backbone_uprn_simbench_fix1_sleep1000_", "").replace("_100_verdict", ""),
            "gnn_valid": m.get("gnn_valid_labels", m.get("gnn_valid_count", None)),
            "pf_converged": m.get("pf_converged", None),
            "visual_hard": m.get("visual_hard_count", m.get("visual_hard", 0)),
            "density_hard": m.get("density_hard_count", m.get("density_hard", 0)),
            "topology_hard": m.get("topology_hard_count", m.get("topology_hard", 0)),
        })
    bdf = pd.DataFrame(batch_rows)
    if not bdf.empty:
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        for col in ["gnn_valid", "pf_converged"]:
            if col in bdf:
                pd.to_numeric(bdf[col], errors="coerce").plot(ax=axes[0], marker="o", label=col)
        axes[0].legend()
        axes[0].set_title("100-area batch label viability")
        for col in ["visual_hard", "density_hard", "topology_hard"]:
            pd.to_numeric(bdf[col], errors="coerce").fillna(0).plot(ax=axes[1], marker="o", label=col)
        axes[1].legend()
        axes[1].set_title("100-area batch hard-gate counts")
        axes[1].set_xticks(range(len(bdf)))
        axes[1].set_xticklabels(bdf["batch"], rotation=30, ha="right")
        savefig(FIG_DIR / "fig4_12_batch_scaling_gate_metrics.png")
        figs["batch_scaling"] = "diagrams/compiled/fig4_12_batch_scaling_gate_metrics.png"

    copied = {
        "contact20": copy_figure(REPORTS / "pylovo_backbone_uprn_simbench_fix1_020_visual_contact_sheet.png", "fig4_15_fix1_20area_contact_sheet.png"),
        "contact100": copy_figure(REPORTS / "pylovo_backbone_uprn_simbench_fix1_sleep1000_batch001_visual_review" / "selected_topology_contact_sheet.png", "fig4_16_100area_selected_contact_sheet.png"),
        "area006001": copy_figure(REPORTS / "pylovo_backbone_uprn_simbench_fix1_020_screenshots" / "LPN-S000000006001_comparison.png", "fig4_17_area_006001_before_after.png"),
        "area006199": copy_figure(REPORTS / "pylovo_backbone_uprn_simbench_fix1_sleep1000_batch001_visual_review" / "LPN-S000000006199_old_star_new.png", "fig4_18_area_006199_density_warning.png"),
        "area006237": copy_figure(REPORTS / "pylovo_backbone_uprn_simbench_fix1_sleep1000_batch001_visual_review" / "LPN-S000000006237_old_star_new.png", "fig4_19_area_006237_stress_failure.png"),
    }
    figs.update({k: v for k, v in copied.items() if v})
    return figs


def build_metrics() -> dict[str, Any]:
    comp5 = read_csv(REPORTS / "pylovo_backbone_uprn_simbench_comparison_005.csv")
    comp5fix = read_csv(REPORTS / "pylovo_backbone_uprn_simbench_fix1_comparison_005.csv")
    comp20 = read_csv(REPORTS / "pylovo_backbone_uprn_simbench_fix1_020_comparison.csv")
    batch_comps = [read_csv(p) for p in sorted(REPORTS.glob("pylovo_backbone_uprn_simbench_fix1_sleep1000_batch*_100_comparison.csv"))]
    topology_grouped = grouped_topology_metrics(comp5, comp5fix, comp20, *batch_comps)
    label_roots = [
        (ROOT / "implementation_root" / "solver" / "snapshot=pylovo_v3_pf_labels_fix1_full_lpn", "old_full_lpn_fix1"),
        (ROOT / "implementation_root" / "solver" / "snapshot=uprn_building_pf_labels_comparison_005", "uprn_building_sidecar"),
        (ROOT / "implementation_root" / "solver" / "snapshot=pylovo_backbone_uprn_simbench_pf_labels_5area_001", "hybrid_5area_001"),
        (ROOT / "implementation_root" / "solver" / "snapshot=pylovo_backbone_uprn_simbench_pf_labels_5area_fix1", "hybrid_5area_fix1"),
        (ROOT / "implementation_root" / "solver" / "snapshot=pylovo_backbone_uprn_simbench_pf_labels_20area_fix1", "hybrid_20area_fix1"),
    ]
    label_roots += [(p, p.name.replace("snapshot=pylovo_backbone_uprn_simbench_pf_labels_", "")) for p in sorted((ROOT / "implementation_root" / "solver").glob("snapshot=pylovo_backbone_uprn_simbench_pf_labels_100area_fix1_sleep1000_batch*_offset*"))]
    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "topology_grouped": topology_grouped,
        "label_summaries": [label_summary(root, label) for root, label in label_roots],
        "topology_summaries": [
            topology_summary(ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=pylovo_backbone_uprn_simbench_5area_001", "hybrid_5area_001"),
            topology_summary(ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=pylovo_backbone_uprn_simbench_5area_fix1", "hybrid_5area_fix1"),
            topology_summary(ROOT / "implementation_root" / "topology" / "phase3_9" / "snapshot=pylovo_backbone_uprn_simbench_20area_fix1", "hybrid_20area_fix1"),
        ],
        "data_inventory": read_json(REPORTS / "pylovo_backbone_uprn_simbench_data_inventory.json"),
        "star_diagnosis": read_json(REPORTS / "uprn_building_star_topology_diagnosis_005.json"),
        "fix1_verdict_5": read_json(REPORTS / "pylovo_backbone_uprn_simbench_fix1_verdict_005.json"),
        "fix1_verdict_20": read_json(REPORTS / "pylovo_backbone_uprn_simbench_fix1_020_verdict.json"),
        "batch_manifest": read_json(REPORTS / "pylovo_backbone_uprn_simbench_fix1_sleep1000_batched_offset20_1000_batch_manifest.json"),
        "kaggle_bundle_manifest": read_json(ROOT / "distributed_kaggle_colab_bundle" / "PACKAGE_MANIFEST.json"),
    }
    return metrics


def markdown_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No rows available._"
    return df.head(max_rows).to_markdown(index=False)


def build_markdown(metrics: dict[str, Any], figs: dict[str, str]) -> str:
    grouped = metrics["topology_grouped"].copy()
    labels = pd.DataFrame(metrics["label_summaries"])
    topo = pd.DataFrame(metrics["topology_summaries"])
    lines: list[str] = []
    lines += [
        "# PyLoVo-Backbone UPRN SimBench Thesis Evidence Dossier",
        "",
        f"Generated: `{metrics['generated_at_utc']}`",
        "",
        "This dossier supersedes the earlier 5-area curator memo by adding the Fix1 electrical calibration, 20-area gate, 100-area batch evidence, Kaggle/Colab distributed packaging, and the remote terminal-weight hotfix. It is written as thesis evidence: it does not merely say that a script ran; it records what failed, how the failure was measured, what algorithmic change followed, and which quality gates now protect downstream GNN use.",
        "",
        "## Executive Thesis Claim",
        "",
        "The strongest research contribution is not a claim that hidden UKPN LV cable truth was recovered. The contribution is a QA-gated representative LV digital-twin generator that fuses UKPN secondary-area anchors, OS UPRN/building premises evidence, OS/PyLoVo road-routed topology priors, normalized SimBench temporal shapes, explicit UK ADMD calibration, separated public-EV stress injections, and solver labels with leakage gates. This is defensible because each evidence source has a constrained role and because failed representations were blocked rather than silently promoted.",
        "",
        "## Thesis USP in One Sentence",
        "",
        "The project turns fragmented public electricity, road, premises, EV, and benchmark-load evidence into many representative London LV circuits with explicit uncertainty flags, electrical stress labels, visual topology audits, and GNN-safe label gates, making it useful for researchers who need an open, reproducible, caveated LV dataset for EV demand-response and surrogate power-flow experiments.",
        "",
        "## Methodology Evolution",
        "",
        f"![Methodology evolution]({figs.get('methodology_evolution')})",
        "",
        "The implementation developed through failures. The sparse PyLoVo service-enriched topology was not dense enough for UPRN/customer realism. The UPRN/building sidecar corrected density but introduced a functional star pattern. The first hybrid corrected the visual/evidence structure but exposed electrical calibration weakness. Fix1 then added downstream-load cable sizing, outgoing feeder balancing, ADMD sensitivity, and full48 production PF. The 20-area and 100-area batches demonstrated that the corrected architecture could scale without reverting to either earlier failure mode.",
        "",
        "## Failure Mode Visual Summary",
        "",
        f"![Failure modes]({figs.get('failure_modes')})",
        "",
        "The three topology classes should be read electrically. The sparse graph can understate branch loading because too few service terminals exist. The functional star graph can overstate radial transformer-to-terminal impedance and load concentration because every terminal effectively receives a private support path. The Fix1 hybrid creates shared road-routed trunk and branch segments, then attaches evidence-derived service terminals through short laterals. This is closer to an LV planning representation even though it remains representative rather than cable-record truth.",
        "",
        "## Evidence Roles and Load Separation",
        "",
        f"![Evidence and load separation]({figs.get('load_separation')})",
        "",
        "The SimBench correction is central. SimBench is used as a normalized temporal shape library only. It is not used as London topology, cable size, transformer capacity, coordinate truth, or raw load magnitude. UKPN and OS evidence define the spatial/electrical scaffold; UK ADMD defines base kW; public EV sessions are added as separate controllable/stress injections.",
        "",
        "## Quantitative Topology Comparison",
        "",
        markdown_table(grouped.round(3) if not grouped.empty else grouped, 40),
        "",
        "Interpretation: the important topology improvement is not merely a larger terminal count. The improvement is the combination of denser service-terminal placement, near-zero direct-root terminal attachment, lower root-unique-support ratio, road alignment, short service laterals, and explicit hard-gate counts. The sidecar had useful density evidence but was rejected because root degree tracked terminal count. Fix1 preserves density while making the topology hierarchical.",
        "",
        f"![Topology metrics]({figs.get('topology_metrics')})",
        "",
        "## PF Label and GNN-Gate Evolution",
        "",
        markdown_table(labels[["label", "exists", "rows", "areas", "converged", "gnn_valid", "class_distribution", "production_distribution", "stress_distribution"]], 20),
        "",
        f"![PF distribution]({figs.get('pf_distribution')})",
        "",
        "The earlier UPRN sidecar generated many violations even before EV stress because it used an aggressive base-load proxy and weak/star-like electrical structure. Fix1 changes the interpretation of violations: production-mid no-EV is expected to be SAFE or NEAR for most areas; production-high is explicitly sensitivity; stress families are expected to populate NEAR/VIOLATION/INFEASIBLE regions without being mixed into production_proxy labels.",
        "",
        "## Fix1 Electrical Calibration",
        "",
        f"![ADMD sensitivity]({figs.get('admd_sensitivity')})",
        "",
        f"![Cable and feeder calibration]({figs.get('cable_feeder')})",
        "",
        "Fix1 introduced two power-system corrections. First, downstream-load-based cable sizing prevents a shared backbone from retaining service-lateral-like impedance and ampacity. Each edge is assigned a representative LV cable class from estimated downstream kVA and current with a planning margin. Second, multi-feeder root splitting reduces artificial concentration through one long radial trunk. This does not invent hidden UKPN cable records; it creates a more plausible representative radial LV tree and records the representative nature through caveat flags.",
        "",
        "## Scaling Evidence",
        "",
        f"![Batch scaling]({figs.get('batch_scaling')})",
        "",
        "The first five complete 100-area batches produced 5,000 labels over 500 areas with high convergence and high GNN-valid rates. Density-hard cases remained rare and were treated as reviewable density warnings, not topology-star failures. Visual-hard and topology-hard counts remained the more serious stop conditions. Kaggle/Colab packaging was then separated from the core project so distributed execution can run the same pipeline without contaminating local outputs.",
        "",
        "## Topology Visual Evidence",
        "",
        f"![20-area Fix1 contact sheet]({figs.get('contact20')})",
        "",
        f"![100-area selected contact sheet]({figs.get('contact100')})",
        "",
        f"![Area 006001 before/after]({figs.get('area006001')})",
        "",
        f"![Area 006199 density warning]({figs.get('area006199')})",
        "",
        f"![Area 006237 stress failure]({figs.get('area006237')})",
        "",
        "The images are thesis-critical because they show why graph metrics alone were not enough. Some failures are visible as direct rays, long chords, unsupported laterals, missing evidence clouds, or road misalignment. Conversely, successful Fix1 areas show a transformer, a road-routed shared feeder/backbone, short laterals, evidence clusters, and separate EV attachments.",
        "",
        "## Remote Failure and Hotfix Evidence",
        "",
        f"![Terminal-weight hotfix]({figs.get('terminal_hotfix')})",
        "",
        "During Kaggle worker execution, `LPN-S000000008356` exposed a schema edge case: a no/low-evidence area produced a terminal dataframe without `terminal_weight`. The repair enforces the service-terminal schema, reconstructs `terminal_weight` from UPRN/building/customer proxies if missing, and creates a caveated fallback terminal when no premises evidence exists. This is exactly the kind of failure a thesis should show: the model did not hide uncertainty; it converted a crash into a QA-visible evidence limitation.",
        "",
        "## Algorithm Catalogue",
        "",
        "- **Secondary-area selection:** UKPN secondary-area polygons are the unit of independent LV circuit generation. Areas are not electrically connected unless a future MV/HV model is added.",
        "- **Evidence loading:** UPRNs are primary customer/premises evidence; buildings are fallback or density smoothing; EV stations are excluded from base premises clustering.",
        "- **Service-terminal clustering:** premises evidence is clustered to aggregated LV service terminals with target 15-35 customers per terminal, split/merge controls, customer_count_proxy, uprn_count_proxy, building_count_proxy, cluster radius, road snap distance, and terminal_weight.",
        "- **Road graph:** OS roads clipped to the polygon plus buffer form the civil routing graph. The transformer and service terminal attachments are snapped to the road graph.",
        "- **Backbone construction:** a union of shortest road paths from the transformer road node to service-terminal attachment nodes forms a shared feeder/backbone tree. Degree-2 chains are simplified while preserving junctions.",
        "- **Service laterals:** service terminals attach to the nearest feeder/branch node by short service_lateral edges. Long shared route segments cannot be typed as service_lateral.",
        "- **Anti-star gates:** direct_root_to_terminal_ratio, percentage terminals at depth 1, root_to_unique_terminal_support_ratio, terminal depth, chord crossings, and road alignment are measured per area.",
        "- **Cable sizing:** Fix1 estimates downstream kVA/current and assigns representative service, branch, backbone, and extra-large backbone classes with caveat flags.",
        "- **Feeder splitting:** Fix1 creates 2-5 outgoing feeder groups when terminal/customer count would otherwise over-concentrate load through one root trunk.",
        "- **Base demand:** production_mid uses 0.60 kW/customer; production_low 0.45; production_high 0.75 is sensitivity; 1.0 and 1.5 kW/customer are stress/extreme modes.",
        "- **Temporal profiles:** canonical SimBench LoadProfile parquet supplies normalized P/Q temporal shapes, resampled to the solver timestep.",
        "- **EV separation:** public EV loads are scenario-specific extra injections and are never baked into base premises demand.",
        "- **PF labels:** pandapower labels record voltage, line, transformer tiers, stress_score, margins, critical elements, PF mode, convergence, and GNN-valid gating fields.",
        "- **Distributed execution:** batch-size and area-offset isolate non-overlapping workers; per-batch checkpoint zips and optional Hugging Face upload protect remote runs.",
        "",
        "## Why This Dataset Can Be Useful to Researchers",
        "",
        "A researcher can use this digital twin because it is open in method, explicit in uncertainty, and rich enough for stress-learning tasks. It provides topology graphs, edge parameters, service-terminal base loads, normalized temporal demand profiles, public EV stress injections, PF labels, and QA flags. It is not sold as operational UKPN cable truth. That caveat is an advantage for research because it makes the dataset honest: one can filter to GNN-valid labels, train on stress diversity, examine failure modes, and reproduce the pipeline decisions.",
        "",
        "## Residual Risks",
        "",
        "- Exact LV cable routes and protection settings remain unavailable.",
        "- Secondary areas are independent LV circuits; a whole-London connected graph would require MV/HV feeder modelling or a super-graph abstraction for ML batching.",
        "- Public EV station counts depend on the London-filtered canonical dataset, not the full European station source.",
        "- No manual DNO validation has yet confirmed every representative feeder layout.",
        "- Remote packaging is operationally useful but must be audited after merge for duplicate or missing area windows.",
        "",
        "## Final Evidence Verdict",
        "",
        "The implementation story now supports the thesis claim that the project matured from sparse or visually misleading topology generation into a QA-gated representative LV digital-twin generator. The final approach is substantially better than the old sparse full-LPN and UPRN-star sidecar because it combines premises density, road-routed hierarchy, calibrated electrical strength, separated EV stress, normalized temporal profiles, and use-specific label gates.",
    ]
    return "\n".join(lines) + "\n"


def latex_table(df: pd.DataFrame, cols: list[str], caption: str, label: str, max_rows: int = 12) -> str:
    if df.empty:
        return ""
    rows = df.loc[:, cols].head(max_rows)
    spec = "p{0.22\\linewidth}" + "p{0.12\\linewidth}" * (len(cols) - 1)
    out = [f"\\begin{{longtable}}{{{spec}}}", f"\\caption{{{latex_escape(caption)}}}\\label{{{label}}}\\\\", "\\toprule"]
    out.append(" & ".join(latex_escape(c) for c in cols) + r"\\")
    out.append("\\midrule\n\\endfirsthead\n\\toprule")
    out.append(" & ".join(latex_escape(c) for c in cols) + r"\\")
    out.append("\\midrule\n\\endhead")
    for _, row in rows.iterrows():
        out.append(" & ".join(latex_escape(row[c]) for c in cols) + r"\\")
    out.append("\\bottomrule\n\\end{longtable}")
    return "\n".join(out)


def build_latex(metrics: dict[str, Any], figs: dict[str, str]) -> str:
    grouped = metrics["topology_grouped"].copy()
    labels = pd.DataFrame(metrics["label_summaries"])
    if not grouped.empty:
        grouped = grouped.round(3)
    lines = [
        r"\chapter{PyLoVo-Backbone UPRN SimBench Case Study}",
        r"\label{ch:pylovo-backbone-uprn-simbench}",
        "",
        "This chapter section updates the implementation record with the latest topology and data-generation work. It documents the transition from sparse PyLoVo-derived topology, through the dense but functionally star-shaped UPRN/building sidecar, to the road-routed UPRN/building and SimBench-normalized Fix1 pipeline. The important thesis point is that the project did not simply choose the best-looking output. It created measurable failure criteria, used those criteria to reject previous generations, then carried the surviving assumptions into a QA-gated implementation.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['methodology_evolution']}}}",
        r"\caption{Implementation evolution from sparse topology to QA-gated Fix1 scaling.}",
        r"\label{fig:pylovo-methodology-evolution}",
        r"\end{figure}",
        "",
        r"\section{Failure-Driven Methodology}",
        "The first failure was sparsity. The old full-LPN PyLoVo service-enriched topology contained road-derived structure, but it under-represented premises density and could not serve as a rich London LV demand graph. The second failure was structural: the UPRN/building sidecar corrected premises density but made every service terminal shallow, with a feeder-support pattern that behaved like a transformer star. The third failure was electrical: the first road-routed hybrid fixed the visual and topological failure, but production base cases still violated because representative cable strength, feeder splitting, and ADMD calibration were not yet aligned. Fix1 addressed this by adding downstream-load cable sizing, root feeder balancing, explicit ADMD modes, and full48 production PF.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['failure_modes']}}}",
        r"\caption{Schematic comparison of sparse, functional-star, and Fix1 road-routed topology failure modes.}",
        r"\label{fig:pylovo-failure-modes}",
        r"\end{figure}",
        "",
        r"\section{Evidence and Load Separation}",
        "The final architecture keeps source roles separate. UKPN secondary-area containers define circuit polygons and transformer anchors. OS UPRN and building data provide customer-placement evidence. OS roads and PyLoVo output provide civil routing priors. Canonical SimBench profiles provide normalized time-shape evidence only; they do not provide London topology, cable parameters, transformer ratings, coordinates, or raw load magnitudes. Public EV charging demand is attached as a separate controllable/stress injection layer.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['load_separation']}}}",
        r"\caption{Evidence roles in the final topology and scenario generator.}",
        r"\label{fig:pylovo-evidence-load-separation}",
        r"\end{figure}",
        "",
        r"\section{Quantitative Topology Evidence}",
        latex_table(grouped, ["version", "areas", "terminals_median", "direct_root_ratio_median", "root_support_ratio_median", "p95_lateral_median", "road_alignment_median", "topology_hard"], "Topology QA summary across compared generations.", "tab:pylovo-topology-qa-summary", 20),
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['topology_metrics']}}}",
        r"\caption{Topology metric evolution across compared generations.}",
        r"\label{fig:pylovo-topology-metrics}",
        r"\end{figure}",
        "",
        r"\section{Electrical Calibration and PF Labels}",
        "Fix1 altered the electrical interpretation of the model. Cable parameters are assigned by edge role and downstream loading instead of leaving shared backbones with service-lateral strength. Multi-feeder splitting reduces artificial concentration through a single root branch. Base demand is calibrated transparently using production-low, production-mid, and production-high ADMD modes, where production-mid is the default production proxy and production-high is sensitivity. Public EV and stress scenarios remain separate from base premises demand.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.95\textwidth]{{{figs['admd_sensitivity']}}}",
        r"\caption{ADMD sensitivity outcomes for Fix1 base no-EV cases.}",
        r"\label{fig:pylovo-admd-sensitivity}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['cable_feeder']}}}",
        r"\caption{Fix1 cable-class assignment and outgoing-feeder downstream customer distribution.}",
        r"\label{fig:pylovo-cable-feeder}",
        r"\end{figure}",
        "",
        latex_table(labels[["label", "rows", "areas", "converged", "gnn_valid", "class_distribution"]], ["label", "rows", "areas", "converged", "gnn_valid", "class_distribution"], "PF label output summary for major generations.", "tab:pylovo-label-summary", 12),
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['pf_distribution']}}}",
        r"\caption{PF class distribution across major label generations.}",
        r"\label{fig:pylovo-pf-distribution}",
        r"\end{figure}",
        "",
        r"\section{Visual Evidence}",
        "Visual QA is part of the research method. It was used to reject star-like topology and long lateral artifacts, and it remains useful for explaining why a graph-theoretic metric matters physically.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs.get('contact20','')}}}",
        r"\caption{Twenty-area Fix1 visual contact sheet.}",
        r"\label{fig:pylovo-contact20}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs.get('contact100','')}}}",
        r"\caption{Selected 100-area batch visual review examples.}",
        r"\label{fig:pylovo-contact100}",
        r"\end{figure}",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs.get('area006001','')}}}",
        r"\caption{Area LPN-S000000006001 before/after topology comparison.}",
        r"\label{fig:pylovo-area006001}",
        r"\end{figure}",
        "",
        r"\section{Scaling and Remote Execution}",
        "The 20-area gate returned a ready-to-scale verdict for the corrected Fix1 pipeline. Subsequent 100-area batches produced high convergence and high GNN-valid rates while preserving the separation between production proxy and stress training labels. Because notebook environments can terminate, the distributed Kaggle/Colab bundle was kept separate from the main project and given batch checkpoints plus optional Hugging Face upload.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.98\textwidth]{{{figs['batch_scaling']}}}",
        r"\caption{100-area batch scaling gate metrics.}",
        r"\label{fig:pylovo-batch-scaling}",
        r"\end{figure}",
        "",
        r"\section{Remote Edge-Case Repair}",
        "A Kaggle worker exposed a low-evidence edge case in which service terminals lacked a terminal-weight column. The repair is included in the thesis evidence because it demonstrates the project style: the pipeline was not loosened to hide the issue. Instead, the schema was enforced, missing terminal weights were reconstructed from evidence, and genuinely no-evidence areas received a caveated fallback service terminal.",
        "",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=0.95\textwidth]{{{figs['terminal_hotfix']}}}",
        r"\caption{Remote terminal-weight failure and schema hotfix.}",
        r"\label{fig:pylovo-terminal-hotfix}",
        r"\end{figure}",
        "",
        r"\section{Research Usefulness}",
        "The final artifact can be used by researchers because it is reproducible, caveated, and rich enough for EV demand-response and GNN surrogate power-flow studies. It provides graph structure, service-terminal demand, temporal profiles, EV stress injections, power-flow labels, stress scores, and explicit flags controlling whether a label is valid for GNN training. Its limitation is also its integrity: it is a representative public-evidence digital twin, not a claim of recovered UKPN hidden cable truth.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    metrics = build_metrics()
    figs = make_plots(metrics)
    serializable = dict(metrics)
    serializable["topology_grouped"] = metrics["topology_grouped"].to_dict(orient="records")
    serializable["figures"] = figs
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "pylovo_backbone_uprn_simbench_thesis_evidence_dossier.json").write_text(
        json.dumps(serializable, indent=2, default=str), encoding="utf-8"
    )
    (REPORTS / "pylovo_backbone_uprn_simbench_thesis_evidence_dossier.md").write_text(
        build_markdown(metrics, figs), encoding="utf-8"
    )
    CHAPTERS.mkdir(parents=True, exist_ok=True)
    (CHAPTERS / "Chapter4A_PyLoVo_Backbone_UPRN_SimBench_Case_Study.tex").write_text(
        build_latex(metrics, figs), encoding="utf-8"
    )
    print(json.dumps({"figures": figs, "dossier": str(REPORTS / "pylovo_backbone_uprn_simbench_thesis_evidence_dossier.md")}, indent=2))


if __name__ == "__main__":
    main()
