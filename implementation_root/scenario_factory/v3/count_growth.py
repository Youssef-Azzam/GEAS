from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CountGrowthSpec:
    area_id: str
    scenario_family: str
    target_tier: str
    session_count: int
    active_station_count: int
    seed: int
    continuation_lambda: float = 1.0

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def generate_count_ladder(
    min_sessions: int,
    max_sessions: int,
    steps: int,
) -> list[int]:
    if min_sessions < 0 or max_sessions < 0:
        raise ValueError("session counts cannot be negative")
    if max_sessions < min_sessions:
        raise ValueError("max_sessions cannot be less than min_sessions")
    if steps <= 1:
        return [int(max_sessions)]
    values = np.linspace(min_sessions, max_sessions, steps)
    return sorted(set(int(round(value)) for value in values))


def generate_count_growth_specs(
    area_id: str,
    target_tier: str,
    session_counts: list[int],
    seed: int,
    scenario_family: str = "count_growth",
    max_active_stations: int | None = None,
) -> list[CountGrowthSpec]:
    specs: list[CountGrowthSpec] = []
    for idx, session_count in enumerate(session_counts):
        active_stations = min(session_count, max_active_stations or max(1, session_count))
        specs.append(
            CountGrowthSpec(
                area_id=area_id,
                scenario_family=scenario_family,
                target_tier=target_tier,
                session_count=int(session_count),
                active_station_count=int(max(1, active_stations)),
                seed=seed + idx,
            )
        )
    return specs
