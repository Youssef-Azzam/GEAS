"""Generate EV2Gym benchmark config files from the feeder RL action catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeder-rl-data-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--area-id", default=None)
    parser.add_argument("--simulation-length", type=int, default=96)
    parser.add_argument("--timescale-minutes", type=int, default=15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.feeder_rl_data_dir.resolve()
    action_catalog = _read_frame(data_dir / "feeder_ev_action_catalog")
    if args.area_id:
        action_catalog = action_catalog[action_catalog["secondary_area_id"].astype(str) == str(args.area_id)].copy()
    if action_catalog.empty:
        raise RuntimeError("No feeder actions available for EV2Gym export.")

    output_dir = (args.output_dir or (data_dir / "ev2gym_config")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    topology, mapping = _build_topology(action_catalog)
    config = _build_config(action_catalog, topology_path="charging_topology_ev2gym.json", args=args)
    (output_dir / "charging_topology_ev2gym.json").write_text(json.dumps(topology, indent=2), encoding="utf-8")
    (output_dir / "charging_topology_manifest.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    (output_dir / "feeder_ev2gym.yaml").write_text(_dump_yaml(config), encoding="utf-8")
    (output_dir / "README.md").write_text(_readme(len(action_catalog)), encoding="utf-8")

    print("exported_ev2gym_config")
    print(f"output_dir: {output_dir}")
    print(f"station_count: {len(action_catalog)}")
    print(f"area_count: {action_catalog['secondary_area_id'].nunique()}")
    print("truth_label: EV2Gym benchmark/session simulator, not DigitalTwin grid truth")
    return 0


def _build_topology(action_catalog: pd.DataFrame) -> tuple[dict, dict]:
    topology: dict[str, dict] = {}
    mapping = {
        "schema": "digitaltwin_feeder_ev2gym_adapter_v1",
        "truth_label": "benchmark_not_grid_truth",
        "charging_stations": [],
    }
    charger_id = 0
    for transformer_index, (area_id, group) in enumerate(action_catalog.groupby("secondary_area_id")):
        transformer_key = f"transformer_{transformer_index + 1}"
        topology[transformer_key] = {
            "id": transformer_index + 1,
            "max_power": round(max(float(group["charger_kw"].sum()) * 0.85, 22.0), 3),
            "charging_stations": {},
        }
        for _row_index, row in group.reset_index(drop=True).iterrows():
            charger_kw = float(row.get("charger_kw", 22.0))
            connector_type = str(row.get("connector_type", "ac")).lower()
            phases = 3
            voltage = 400
            max_current = max(int(round(charger_kw * 1000.0 / (voltage * (phases**0.5)))), 1)
            charger_key = f"charger_{charger_id + 1}"
            topology[transformer_key]["charging_stations"][charger_key] = {
                "id": charger_id,
                "min_charge_current": 0,
                "max_charge_current": max_current,
                "min_discharge_current": 0,
                "max_discharge_current": 0,
                "voltage": voltage,
                "n_ports": 1,
                "charger_type": "DC" if connector_type in {"dc", "rapid", "ultra_rapid"} else "AC",
                "phases": phases,
            }
            mapping["charging_stations"].append(
                {
                    "ev2gym_transformer_key": transformer_key,
                    "ev2gym_charger_key": charger_key,
                    "ev2gym_charger_id": charger_id,
                    "station_id": str(row["station_id"]),
                    "secondary_area_id": str(area_id),
                    "demand_point_id": str(row["demand_point_id"]),
                    "node_id": str(row["node_id"]),
                    "max_power_kw": charger_kw,
                    "connector_type": connector_type,
                }
            )
            charger_id += 1
    return topology, mapping


def _build_config(action_catalog: pd.DataFrame, *, topology_path: str, args: argparse.Namespace) -> dict:
    max_power = max(float(action_catalog["charger_kw"].max()), 7.0)
    return {
        "project": "digitaltwin_feeder_rl_ev2gym_benchmark",
        "simulation_length": int(args.simulation_length),
        "timescale": int(args.timescale_minutes),
        "number_of_charging_stations": int(len(action_catalog)),
        "number_of_ports_per_cs": 1,
        "charging_network_topology": topology_path,
        "simulate_grid": False,
        "transformer": {"max_power": round(max_power * len(action_catalog) * 0.75, 3)},
        "chargers": [{"max_power": round(max_power, 3), "min_power": 0.0, "efficiency": 1.0}],
        "benchmark_scope": "EV2Gym validates charging-session/control experiments after station selection",
        "authoritative_grid_truth": "DigitalTwin advisory replay/surrogate/AC-PF/OPF",
    }


def _read_frame(stem_or_path: Path) -> pd.DataFrame:
    if stem_or_path.suffix:
        parquet_path = stem_or_path.with_suffix(".parquet")
        csv_path = stem_or_path.with_suffix(".csv")
    else:
        parquet_path = stem_or_path.with_suffix(".parquet")
        csv_path = stem_or_path.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Missing action catalog: {parquet_path} or {csv_path}")


def _dump_yaml(value: dict) -> str:
    try:
        import yaml

        return yaml.safe_dump(value, sort_keys=False)
    except Exception:
        return json.dumps(value, indent=2)


def _readme(station_count: int) -> str:
    return (
        "# EV2Gym Feeder Benchmark Export\n\n"
        f"This adapter contains {station_count} DigitalTwin public-EV feeder actions.\n\n"
        "`charging_topology_ev2gym.json` is the EV2Gym-native transformer/charger topology. "
        "`charging_topology_manifest.json` preserves the mapping back to DigitalTwin `station_id`, `demand_point_id`, and `node_id`.\n\n"
        "Use it for EV2Gym charging-session, G2V/V2G, heuristic, or MPC benchmark experiments after the RL station selector chooses a node. "
        "Do not use EV2Gym voltage/loading results as the final physical grid truth; DigitalTwin advisory/PF/OPF remains authoritative.\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
