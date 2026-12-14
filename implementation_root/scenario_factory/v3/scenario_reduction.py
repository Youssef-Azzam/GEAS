from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ScenarioReductionResult:
    selected_indices: tuple[int, ...]
    weights: tuple[float, ...]
    method: str
    mean_distance_to_selected: float

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def greedy_farthest_reduction(features: np.ndarray, k: int, seed: int = 0) -> ScenarioReductionResult:
    """Deterministic diversity-preserving reduction for candidate scenarios."""

    if features.ndim != 2:
        raise ValueError("features must be 2-D")
    n = len(features)
    if n == 0:
        return ScenarioReductionResult(tuple(), tuple(), "greedy_farthest", 0.0)
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, n)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, n))
    selected = [first]
    distances = np.linalg.norm(features - features[first], axis=1)
    while len(selected) < k:
        next_idx = int(np.argmax(distances))
        selected.append(next_idx)
        next_distances = np.linalg.norm(features - features[next_idx], axis=1)
        distances = np.minimum(distances, next_distances)
    nearest = assign_to_selected(features, selected)
    counts = np.bincount(nearest, minlength=k).astype(float)
    weights = counts / counts.sum()
    return ScenarioReductionResult(
        selected_indices=tuple(selected),
        weights=tuple(float(x) for x in weights),
        method="greedy_farthest",
        mean_distance_to_selected=float(distances.mean()),
    )


def assign_to_selected(features: np.ndarray, selected_indices: list[int]) -> np.ndarray:
    selected_features = features[selected_indices]
    distances = np.linalg.norm(features[:, None, :] - selected_features[None, :, :], axis=2)
    return np.argmin(distances, axis=1)
