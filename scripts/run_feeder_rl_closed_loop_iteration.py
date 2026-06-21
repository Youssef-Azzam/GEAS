"""Run one offline DigitalTwin -> EV-side feeder RL closed-loop iteration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EV_ROOT = ROOT / "EV-side" / "ev-smart-charging-MARL" / "ev-smart-charging-MARL"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeder-rl-data-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--target-candidate-rows", type=int, default=100_000)
    parser.add_argument("--scenario-count", type=int, default=4)
    parser.add_argument("--duration-hours", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=10_000)
    parser.add_argument("--min-truth-level", default="area_pf")
    parser.add_argument("--run-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.feeder_rl_data_dir.resolve()
    commands: list[list[str]] = []
    commands.append(
        [
            str(_root_python()),
            str(ROOT / "scripts" / "index_pf_opf_campaign_artifacts.py"),
            "--output-dir",
            str(data_dir),
        ]
    )
    commands.append(
        [
            str(_root_python()),
            str(ROOT / "scripts" / "export_feeder_candidate_replay_from_pf_opf.py"),
            "--feeder-rl-data-dir",
            str(data_dir),
            "--target-candidate-rows",
            str(args.target_candidate_rows),
            "--fallback-area-reuse",
            "true",
        ]
    )
    train_command = [
        str(_ev_python()),
        str(EV_ROOT / "scripts" / "rl_training" / "train_maskable_ppo_feeder_station_selector.py"),
        "--feeder-rl-data-dir",
        str(data_dir),
        "--grid-advisory-mode",
        "recorded",
        "--grid-evaluation-mode",
        "replay",
        "--scenario-count",
        str(args.scenario_count),
        "--duration-hours",
        str(args.duration_hours),
        "--total-timesteps",
        str(args.total_timesteps),
        "--min-truth-level",
        str(args.min_truth_level),
        "--exclude-adapter-proxy",
        "--require-replay-covered-area",
    ]
    if not args.run_training:
        train_command.append("--dry-run")
    commands.append(train_command)

    report: dict[str, Any] = {"commands": [], "status": "started"}
    for command in commands:
        completed = _run(command, cwd=ROOT)
        report["commands"].append({"command": command, "returncode": completed.returncode})
        if completed.returncode != 0:
            report["status"] = "failed"
            _write_report(data_dir, report)
            return int(completed.returncode)

    if not args.skip_evaluation:
        for policy in ("random", "weighted"):
            eval_command = [
                str(_ev_python()),
                str(EV_ROOT / "scripts" / "rl_training" / "evaluate_maskable_ppo_feeder_station_selector.py"),
                "--feeder-rl-data-dir",
                str(data_dir),
                "--policy",
                policy,
                "--grid-advisory-mode",
                "recorded",
                "--grid-evaluation-mode",
                "replay",
                "--min-truth-level",
                str(args.min_truth_level),
                "--exclude-adapter-proxy",
                "--require-replay-covered-area",
                "--output-json",
                str(EV_ROOT / "outputs" / "rl_feeder" / f"evaluation_{policy}_closed_loop.json"),
                "--output-csv",
                str(EV_ROOT / "outputs" / "rl_feeder" / "evaluation_closed_loop_runs.csv"),
            ]
            completed = _run(eval_command, cwd=EV_ROOT)
            report["commands"].append({"command": eval_command, "returncode": completed.returncode})
            if completed.returncode != 0:
                report["status"] = "failed"
                _write_report(data_dir, report)
                return int(completed.returncode)

    replay_path = data_dir / "feeder_grid_advisory_replay.parquet"
    replay = pd.read_parquet(replay_path) if replay_path.exists() else pd.DataFrame()
    report.update(
        {
            "status": "ok",
            "candidate_replay_rows": int(len(replay)),
            "physical_truth_level_counts": {}
            if replay.empty or "physical_truth_level" not in replay
            else replay["physical_truth_level"].value_counts().to_dict(),
        }
    )
    _write_report(data_dir, report)
    print(json.dumps(report, indent=2))
    return 0


def _run(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess:
    print("running:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd)


def _root_python() -> Path:
    candidate = ROOT / ".venv" / "Scripts" / "python.exe"
    return candidate if candidate.exists() else Path(sys.executable)


def _ev_python() -> Path:
    candidate = EV_ROOT / ".venv" / "Scripts" / "python.exe"
    return candidate if candidate.exists() else _root_python()


def _write_report(data_dir: Path, report: dict[str, Any]) -> None:
    path = data_dir / "closed_loop_iteration_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
