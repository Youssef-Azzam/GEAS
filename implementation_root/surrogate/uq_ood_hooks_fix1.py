"""UQ/OOD placeholder hooks for the Fix1 GNN smoke run.

No ensemble or serious uncertainty model is trained here.  The hook only writes
calibration residuals and simple OOD summary features so later conformal/OOD
work has a stable file contract.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import math

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
IMPLEMENTATION_ROOT = SCRIPT_DIR.parent
DATASET_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "datasets" / "pylovo_v3_020_pf_fix1"
RUN_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "runs" / "pylovo_v3_020_pf_fix1_gnn_smoke"


def main() -> None:
    summary = run_uq_ood_hooks(DATASET_ROOT, RUN_ROOT)
    print(json.dumps(summary, indent=2))


def run_uq_ood_hooks(dataset_root: Path = DATASET_ROOT, run_root: Path = RUN_ROOT) -> dict[str, Any]:
    predictions_path = run_root / "predictions.parquet"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions are required before UQ/OOD hooks: {predictions_path}")

    predictions = pd.read_parquet(predictions_path)
    nodes = pd.read_parquet(dataset_root / "nodes.parquet")
    edges = pd.read_parquet(dataset_root / "edges.parquet")
    labels = pd.read_parquet(dataset_root / "labels.parquet")
    splits = pd.read_parquet(dataset_root / "splits.parquet")

    calibration_predictions = predictions[predictions["split"].astype(str).eq("calibration")].copy()
    calibration_predictions["residual_sigma"] = calibration_predictions["sigma_true"] - calibration_predictions["sigma_pred"]
    absolute_residuals = calibration_predictions["residual_sigma"].abs().dropna()
    qhat_90 = float(np.quantile(absolute_residuals, 0.90)) if not absolute_residuals.empty else None
    qhat_95 = float(np.quantile(absolute_residuals, 0.95)) if not absolute_residuals.empty else None
    calibration_predictions["calibration_split_used"] = True
    calibration_predictions["qhat_90"] = qhat_90
    calibration_predictions["qhat_95"] = qhat_95
    calibration_residuals = calibration_predictions[
        [
            "graph_id",
            "secondary_area_id",
            "primary_class_true",
            "sigma_true",
            "sigma_pred",
            "residual_sigma",
            "calibration_split_used",
            "qhat_90",
            "qhat_95",
        ]
    ].copy()

    node_summary = nodes.groupby("graph_id").agg(
        node_count=("node_id", "count"),
        total_ev_kw=("ev_p_kw", "sum"),
        max_ev_kw_single_bus=("ev_p_kw", "max"),
        active_ev_bus_count=("ev_p_kw", lambda values: int((pd.to_numeric(values, errors="coerce").fillna(0) > 0).sum())),
    )
    edge_summary = edges.groupby("graph_id").agg(edge_count=("edge_id", "count"))
    label_summary = labels.set_index("graph_id")[["primary_class", "sigma_max"]]
    split_summary = splits.set_index("graph_id")[["split", "secondary_area_id"]]
    ood_summary = node_summary.join(edge_summary).join(label_summary).join(split_summary).reset_index()
    ood_summary["topology_size"] = ood_summary["node_count"] + ood_summary["edge_count"]
    ood_summary = ood_summary[
        [
            "graph_id",
            "secondary_area_id",
            "split",
            "node_count",
            "edge_count",
            "total_ev_kw",
            "max_ev_kw_single_bus",
            "active_ev_bus_count",
            "topology_size",
            "primary_class",
            "sigma_max",
        ]
    ]

    run_root.mkdir(parents=True, exist_ok=True)
    calibration_residuals.to_parquet(run_root / "calibration_residuals.parquet", index=False)
    ood_summary.to_parquet(run_root / "ood_summary.parquet", index=False)
    summary = {
        "artifact": "pylovo_v3_020_pf_fix1_uq_ood_hooks",
        "generated_at_utc": now_utc(),
        "scope": "placeholder_hooks_only_no_ensemble_training",
        "calibration_split_used": True,
        "calibration_residual_count": int(len(calibration_residuals)),
        "ood_summary_count": int(len(ood_summary)),
        "qhat_90": qhat_90,
        "qhat_95": qhat_95,
        "outputs": {
            "calibration_residuals": str(run_root / "calibration_residuals.parquet"),
            "ood_summary": str(run_root / "ood_summary.parquet"),
        },
    }
    (run_root / "uq_ood_summary.json").write_text(json.dumps(clean(summary), indent=2), encoding="utf-8")
    return clean(summary)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


if __name__ == "__main__":
    main()
