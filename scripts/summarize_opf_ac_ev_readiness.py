"""Summarize OPF AC-EV canary readiness for Kaggle worker launch."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def summarize_readiness(output_root: Path, *, min_valid_rate: float = 0.50) -> dict[str, Any]:
    output_root = Path(output_root)
    report = load_json(output_root / "opf_ac_report.json")
    if not report:
        raise FileNotFoundError(f"Missing opf_ac_report.json under {output_root}")
    validation = load_json(output_root / "opf_ac_validation_report.json")
    validation_pass = bool(report.get("validation_pass", validation.get("pass", False)))
    row_count = int(report.get("row_count") or 0)
    valid_count = int(report.get("valid_for_regression_count") or 0)
    valid_rate = float(valid_count / row_count) if row_count else 0.0
    status_distribution = dict(report.get("status_distribution") or {})
    no_crashes = int(report.get("failure_count_this_run") or 0) == 0
    no_controllable_ev_count = int(status_distribution.get("no_controllable_ev") or 0)
    pass_gate = bool(
        no_crashes
        and row_count > 0
        and valid_rate >= float(min_valid_rate)
        and no_controllable_ev_count == 0
        and validation_pass
    )

    runtime = float(report.get("runtime_seconds") or 0.0)
    p95_runtime_seconds = None
    solver_path = output_root / "opf_ac_solver_status.parquet"
    if solver_path.exists():
        status = pd.read_parquet(solver_path)
        if "runtime_seconds" in status.columns and not status.empty:
            runtime_values = pd.to_numeric(status["runtime_seconds"], errors="coerce").dropna()
            p95_runtime_seconds = float(runtime_values.quantile(0.95))
            if runtime <= 0:
                runtime = float(runtime_values.sum())
    runtime_per_row = runtime / row_count if row_count else 0.0

    if p95_runtime_seconds is None:
        scenarios_per_worker = 10
    elif p95_runtime_seconds <= 90:
        scenarios_per_worker = 40
    elif p95_runtime_seconds <= 180:
        scenarios_per_worker = 20
    else:
        scenarios_per_worker = 10

    decision = {
        "artifact": "opf_ac_ev_kaggle_readiness_decision",
        "generated_at_utc": now_utc(),
        "output_root": str(output_root),
        "min_valid_rate": float(min_valid_rate),
        "kaggle_ready": pass_gate,
        "row_count": row_count,
        "valid_for_regression_count": valid_count,
        "valid_rate": valid_rate,
        "failure_count_this_run": int(report.get("failure_count_this_run") or 0),
        "validation_pass": validation_pass,
        "status_distribution": status_distribution,
        "post_class_distribution": dict(report.get("post_class_distribution") or {}),
        "runtime_seconds": runtime,
        "runtime_seconds_per_row": runtime_per_row,
        "p95_runtime_seconds": p95_runtime_seconds,
        "recommended_scenarios_per_worker": scenarios_per_worker,
        "recommended_batch_size_scenarios": 5,
        "decision_reason": "",
    }
    if pass_gate:
        decision["decision_reason"] = "passes staged Kaggle gate: valid rate, validation, crash, and no-controllable-EV checks pass"
    else:
        blockers = []
        if valid_rate < float(min_valid_rate):
            blockers.append(f"valid_rate={valid_rate:.3f} below {float(min_valid_rate):.3f}")
        if not no_crashes:
            blockers.append("failure_count_this_run > 0")
        if no_controllable_ev_count:
            blockers.append("no_controllable_ev rows present")
        if not validation_pass:
            blockers.append("contract validation failed")
        decision["decision_reason"] = "; ".join(blockers) if blockers else "gate failed"
    return decision


def write_reports(decision: dict[str, Any], report_root: Path) -> None:
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "opf_ac_ev_kaggle_readiness_report.json").write_text(
        json.dumps(decision, indent=2, default=str),
        encoding="utf-8",
    )
    md = [
        "# OPF AC-EV Kaggle Readiness Report",
        "",
        f"- Generated: `{decision['generated_at_utc']}`",
        f"- Kaggle ready: `{decision['kaggle_ready']}`",
        f"- Valid labels: `{decision['valid_for_regression_count']}/{decision['row_count']}`",
        f"- Valid rate: `{decision['valid_rate']:.3f}`",
        f"- Runtime seconds per row: `{decision['runtime_seconds_per_row']:.2f}`",
        f"- P95 runtime seconds: `{decision['p95_runtime_seconds']}`",
        f"- Recommended scenarios/worker: `{decision['recommended_scenarios_per_worker']}`",
        f"- Reason: {decision['decision_reason']}",
        "",
        "## Status Distribution",
        "",
    ]
    for key, value in sorted(decision["status_distribution"].items()):
        md.append(f"- `{key}`: `{value}`")
    (report_root / "opf_ac_ev_kaggle_readiness_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, default=None)
    parser.add_argument("--min-valid-rate", type=float, default=0.50)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    decision = summarize_readiness(args.output_root, min_valid_rate=args.min_valid_rate)
    write_reports(decision, args.report_root or args.output_root)
    print(json.dumps(decision, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
