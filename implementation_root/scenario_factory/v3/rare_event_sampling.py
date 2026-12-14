from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class RareEventIteration:
    iteration: int
    threshold: float
    elite_fraction: float
    old_mean: tuple[float, ...]
    new_mean: tuple[float, ...]
    old_std: tuple[float, ...]
    new_std: tuple[float, ...]

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def cross_entropy_gaussian_update(
    samples: np.ndarray,
    scores: np.ndarray,
    old_mean: np.ndarray,
    old_std: np.ndarray,
    elite_fraction: float = 0.10,
    min_std: float = 1e-3,
    iteration: int = 0,
) -> RareEventIteration:
    """One cross-entropy style update for rare-event sampling.

    This is a controlled diagnostic sampler.  It must not be used to relabel
    production scenarios as realistic.
    """

    if samples.ndim != 2:
        raise ValueError("samples must be a 2-D array")
    if len(scores) != len(samples):
        raise ValueError("scores length must match samples")
    if not 0 < elite_fraction <= 1:
        raise ValueError("elite_fraction must be in (0, 1]")
    elite_count = max(1, int(np.ceil(len(samples) * elite_fraction)))
    order = np.argsort(scores)[::-1]
    elite = samples[order[:elite_count]]
    threshold = float(scores[order[elite_count - 1]])
    new_mean = elite.mean(axis=0)
    new_std = np.maximum(elite.std(axis=0), min_std)
    return RareEventIteration(
        iteration=iteration,
        threshold=threshold,
        elite_fraction=elite_fraction,
        old_mean=tuple(float(x) for x in old_mean),
        new_mean=tuple(float(x) for x in new_mean),
        old_std=tuple(float(x) for x in old_std),
        new_std=tuple(float(x) for x in new_std),
    )


def sample_gaussian_box(
    mean: np.ndarray,
    std: np.ndarray,
    n: int,
    rng: np.random.Generator,
    low: float = 0.0,
    high: float = 1.0,
) -> np.ndarray:
    samples = rng.normal(loc=mean, scale=std, size=(n, len(mean)))
    return np.clip(samples, low, high)
