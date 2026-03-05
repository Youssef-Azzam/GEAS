from __future__ import annotations

from pathlib import Path

import pandas as pd


def markdown_table(frame: pd.DataFrame, max_rows: int = 50) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows)
    try:
        return view.to_markdown(index=False)
    except Exception:
        return view.to_csv(index=False)


def render_source_registry_report(registry: pd.DataFrame) -> str:
    missing = registry[(registry["required_for_v3"]) & (~registry["exists"])]
    missing_text = (
        "No required paths are missing in this workspace scan."
        if missing.empty
        else "The following required paths are missing and must be populated before V3 production use:"
    )
    lines = [
        "# Scenario Factory V3 Source Registry",
        "",
        "This report separates active v2 inputs from required v3 calibration and benchmark sources.",
        "Road-constrained routing sources are proxies; do not claim hidden UKPN LV cable truth.",
        "",
        "## Summary",
        "",
        f"- Sources: {len(registry)}",
        f"- Required for v3: {int(registry['required_for_v3'].sum()) if 'required_for_v3' in registry else 0}",
        f"- Missing required: {len(missing)}",
        "",
        "## Missing Required Sources",
        "",
        missing_text,
        "",
        markdown_table(missing),
        "",
        "## Full Registry",
        "",
        markdown_table(registry, max_rows=200),
    ]
    return "\n".join(lines)


def write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
