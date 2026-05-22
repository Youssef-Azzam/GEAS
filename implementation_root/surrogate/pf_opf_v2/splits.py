from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def split_for_area(area_id: str, seed: int = 20260513) -> str:
    key = f"{seed}:{area_id}".encode("utf-8")
    value = int(hashlib.sha256(key).hexdigest()[:12], 16) / float(16**12)
    if value < 0.70:
        return "train"
    if value < 0.80:
        return "validation"
    if value < 0.90:
        return "calibration"
    return "test"


def assign_area_splits(labels: pd.DataFrame, seed: int, run_root: Path) -> pd.DataFrame:
    areas = sorted(labels["secondary_area_id"].dropna().astype(str).unique().tolist())
    split_df = pd.DataFrame({"secondary_area_id": areas})
    split_df["split"] = split_df["secondary_area_id"].map(lambda area: split_for_area(area, seed))
    split_df["split_seed"] = seed
    run_root.mkdir(parents=True, exist_ok=True)
    split_df.to_parquet(run_root / "splits.parquet", index=False)
    manifest: dict[str, Any] = {
        "split_seed": seed,
        "policy": "area-held-out deterministic sha256 secondary_area_id",
        "counts": split_df["split"].value_counts().to_dict(),
        "area_count": int(len(split_df)),
    }
    (run_root / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return split_df


def attach_splits(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    return df.merge(splits[["secondary_area_id", "split"]], on="secondary_area_id", how="left")
