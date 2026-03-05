from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScenarioKnobs:
    adoption_level: float
    session_count_factor: float
    public_private_mix: float
    evening_bias: float
    depot_mix: float
    charger_power_factor: float

    def to_record(self) -> dict[str, float]:
        return asdict(self)


def latin_hypercube_unit(n: int, dimensions: int, seed: int = 0) -> np.ndarray:
    if n <= 0 or dimensions <= 0:
        return np.empty((0, max(dimensions, 0)))
    rng = np.random.default_rng(seed)
    cut = np.linspace(0.0, 1.0, n + 1)
    values = np.zeros((n, dimensions), dtype=float)
    for dim in range(dimensions):
        values[:, dim] = rng.uniform(cut[:-1], cut[1:])
        rng.shuffle(values[:, dim])
    return values


def sobol_or_lhs_unit(n: int, dimensions: int, seed: int = 0) -> np.ndarray:
    try:
        from scipy.stats import qmc

        sampler = qmc.Sobol(d=dimensions, scramble=True, seed=seed)
        m = int(np.ceil(np.log2(max(n, 1))))
        return sampler.random_base2(m=m)[:n]
    except Exception:
        return latin_hypercube_unit(n=n, dimensions=dimensions, seed=seed)


def knobs_from_unit(samples: np.ndarray) -> list[ScenarioKnobs]:
    knobs: list[ScenarioKnobs] = []
    for row in samples:
        padded = np.pad(row[:6], (0, max(0, 6 - len(row))), constant_values=0.5)
        knobs.append(
            ScenarioKnobs(
                adoption_level=float(padded[0]),
                session_count_factor=float(padded[1]),
                public_private_mix=float(padded[2]),
                evening_bias=float(padded[3]),
                depot_mix=float(padded[4]),
                charger_power_factor=float(padded[5]),
            )
        )
    return knobs


def stratified_monte_carlo(
    strata: dict[str, tuple[float, float]],
    n_per_stratum: int,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str | int]] = []
    for stratum_name, (low, high) in strata.items():
        if high < low:
            raise ValueError(f"Stratum {stratum_name} has high < low")
        for sample_idx in range(n_per_stratum):
            rows.append(
                {
                    "stratum": stratum_name,
                    "sample_index": sample_idx,
                    "u": float(rng.uniform(low, high)),
                }
            )
    return pd.DataFrame(rows)


def weighted_choice(
    values: list[str],
    weights: list[float],
    rng: np.random.Generator,
) -> str:
    if not values:
        raise ValueError("values cannot be empty")
    probs = np.array(weights, dtype=float)
    if probs.size != len(values):
        raise ValueError("weights length must match values length")
    if probs.sum() <= 0:
        probs = np.ones(len(values), dtype=float)
    probs = probs / probs.sum()
    return str(rng.choice(values, p=probs))


def build_knob_table(
    n: int,
    seed: int,
    method: str = "sobol",
    transform: Callable[[np.ndarray], list[ScenarioKnobs]] = knobs_from_unit,
) -> pd.DataFrame:
    samples = sobol_or_lhs_unit(n, 6, seed) if method == "sobol" else latin_hypercube_unit(n, 6, seed)
    return pd.DataFrame([knob.to_record() for knob in transform(samples)])
