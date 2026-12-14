"""Run or validate the EV2Gym feeder benchmark adapter.

This script keeps EV2Gym in its intended role: a charging-session benchmark
after feeder station selection, not the DigitalTwin source of voltage/loading
truth. By default it performs a dependency/config smoke check and writes a
benchmark report; it does not require EV2Gym to be installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EV2GYM_ROOT = ROOT / "EV-side" / "EV2Gym-main"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeder-rl-data-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--ev2gym-root", type=Path, default=DEFAULT_EV2GYM_ROOT)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--run-episode", action="store_true")
    parser.add_argument(
        "--fail-missing-ev2gym",
        action="store_true",
        help="Fail instead of writing a dependency-missing report when EV2Gym is unavailable.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config_path or args.feeder_rl_data_dir / "ev2gym_config" / "feeder_ev2gym.yaml"
    topology_path = config_path.parent / "charging_topology_ev2gym.json"
    mapping_path = config_path.parent / "charging_topology_manifest.json"

    config = _read_yaml_or_json(config_path)
    topology = _read_json(topology_path)
    mapping = _read_json(mapping_path)
    station_count = len(mapping.get("charging_stations", []))
    topology_station_count = sum(len(item.get("charging_stations", {})) for item in topology.values())
    report: dict[str, Any] = {
        "benchmark": "ev2gym_feeder_adapter",
        "truth_label": "ev2gym_benchmark_not_digitaltwin_grid_truth",
        "config_path": str(config_path.resolve()),
        "ev2gym_root": str(args.ev2gym_root.resolve()),
        "station_count": station_count,
        "topology_station_count": topology_station_count,
        "config_station_count": int(config.get("number_of_charging_stations", 0) or 0),
        "simulate_grid": bool(config.get("simulate_grid", False)),
        "status": "config_validated",
        "episode_ran": False,
        "dependency_available": False,
        "notes": [],
    }

    if station_count != topology_station_count:
        raise RuntimeError("EV2Gym manifest/topology station counts do not match.")
    if report["config_station_count"] and report["config_station_count"] != station_count:
        raise RuntimeError("EV2Gym config station count does not match the topology manifest.")

    dependency_status = _check_ev2gym_dependency(args.ev2gym_root)
    report.update(dependency_status)
    if args.run_episode:
        if not dependency_status["dependency_available"]:
            report["status"] = "dependency_missing"
            report["notes"].append("EV2Gym package was not importable; no episode executed.")
            if args.fail_missing_ev2gym:
                _write_report(report, args.output_json)
                raise RuntimeError("EV2Gym is not importable from the configured ev2gym root.")
        else:
            report["status"] = "episode_smoke_placeholder"
            report["episode_ran"] = False
            report["notes"].append(
                "EV2Gym import is available. The local adapter is validated; bind project-specific EV2Gym runner API here for full episodes."
            )

    _write_report(report, args.output_json or args.feeder_rl_data_dir / "ev2gym_config" / "ev2gym_benchmark_report.json")
    print(json.dumps(report, indent=2))
    return 0


def _check_ev2gym_dependency(ev2gym_root: Path) -> dict[str, Any]:
    if ev2gym_root.exists() and str(ev2gym_root) not in sys.path:
        sys.path.insert(0, str(ev2gym_root))
    candidates = ("ev2gym", "EV2Gym", "ev2gym_env")
    for module_name in candidates:
        try:
            __import__(module_name)
        except Exception:
            continue
        return {
            "dependency_available": True,
            "dependency_module": module_name,
            "notes": [f"Imported {module_name} from EV2Gym environment."],
        }
    return {
        "dependency_available": False,
        "dependency_module": None,
        "notes": ["EV2Gym module was not importable in this Python environment."],
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _read_yaml_or_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text) or {}
    except Exception:
        return json.loads(text)


def _write_report(report: dict[str, Any], output_path: Path | None) -> None:
    if output_path is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
