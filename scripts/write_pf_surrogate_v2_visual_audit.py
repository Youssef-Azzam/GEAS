"""Create PF-surrogate v2 post-run visual contact sheets."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def plot_contact_sheet(topology_root: Path, labels: pd.DataFrame, area_ids: list[str], output_path: Path, title: str) -> None:
    nodes = gpd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = gpd.read_parquet(topology_root / "electrical_edges.parquet")
    area_ids = [area_id for area_id in area_ids if area_id in set(nodes["secondary_area_id"].astype(str))]
    if not area_ids:
        area_ids = sorted(nodes["secondary_area_id"].astype(str).unique().tolist())[:4]
    cols = min(2, max(len(area_ids), 1))
    rows = max((len(area_ids) + cols - 1) // cols, 1)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, area_id in zip(axes.flat, area_ids):
        area_edges = edges[edges["secondary_area_id"].astype(str).eq(area_id)]
        area_nodes = nodes[nodes["secondary_area_id"].astype(str).eq(area_id)]
        if not area_edges.empty:
            area_edges.plot(ax=ax, color="#607d8b", linewidth=0.8)
        if not area_nodes.empty:
            node_type = area_nodes.get("node_type", pd.Series("", index=area_nodes.index)).astype(str)
            area_nodes[node_type.eq("transformer")].plot(ax=ax, color="#d32f2f", markersize=35)
            area_nodes[node_type.ne("transformer")].plot(ax=ax, color="#1976d2", markersize=8)
        label_subset = labels[labels["secondary_area_id"].astype(str).eq(area_id)]
        cls = label_subset.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict()
        ax.set_title(f"{area_id.split(':')[-1]}\n{cls}", fontsize=8)
        ax.axis("equal")
        ax.axis("off")
    fig.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def sample_areas(labels: pd.DataFrame) -> dict[str, list[str]]:
    labels = labels.copy()
    labels["secondary_area_id"] = labels["secondary_area_id"].astype(str)
    out: dict[str, list[str]] = {}
    out["random"] = sorted(labels["secondary_area_id"].dropna().unique().tolist())[:4]
    if "max_line_loading_percent" in labels.columns:
        out["high_loading"] = labels.sort_values("max_line_loading_percent", ascending=False)["secondary_area_id"].drop_duplicates().head(4).tolist()
    else:
        out["high_loading"] = out["random"]
    if "v_min_pu" in labels.columns:
        out["low_voltage"] = labels.sort_values("v_min_pu", ascending=True)["secondary_area_id"].drop_duplicates().head(4).tolist()
    else:
        out["low_voltage"] = out["random"]
    near = labels[labels.get("primary_class", pd.Series("", index=labels.index)).astype(str).eq("NEAR")]
    out["boundary_near"] = near["secondary_area_id"].drop_duplicates().head(4).tolist() if not near.empty else out["low_voltage"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-root", required=True)
    parser.add_argument("--label-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    topology_root = Path(args.topology_root)
    label_root = Path(args.label_root)
    output_root = Path(args.output_root)
    labels = pd.read_parquet(label_root / "labels.parquet")
    samples = sample_areas(labels)
    files = {
        "contact_sheet_random_sample.png": ("random", "Random Area Sample"),
        "contact_sheet_high_loading_sample.png": ("high_loading", "High Loading Sample"),
        "contact_sheet_low_voltage_sample.png": ("low_voltage", "Low Voltage Sample"),
        "contact_sheet_boundary_near_sample.png": ("boundary_near", "Boundary NEAR Sample"),
    }
    outputs: dict[str, str] = {}
    for filename, (key, title) in files.items():
        path = output_root / filename
        plot_contact_sheet(topology_root, labels, samples[key], path, title)
        outputs[filename] = str(path)
    report = {
        "artifact": "pf_surrogate_v2_visual_qa_report",
        "generated_at_utc": now_utc(),
        "topology_root": str(topology_root),
        "label_root": str(label_root),
        "visual_review_status": "contact_sheets_created",
        "outputs": outputs,
        "sampled_areas": samples,
    }
    write_json(output_root / "visual_qa_report.json", report)
    (output_root / "visual_qa_report.md").write_text(
        "\n".join(
            [
                "# PF Surrogate v2 Visual QA Report",
                "",
                f"Generated: `{report['generated_at_utc']}`",
                "",
                f"- Status: `{report['visual_review_status']}`",
                *[f"- `{name}`: `{path}`" for name, path in outputs.items()],
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
