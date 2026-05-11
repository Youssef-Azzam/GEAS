from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable


@dataclass(frozen=True)
class BoundarySearchResult:
    target_tier: str
    selected_count: int | None
    selected_score: float | None
    evaluated_counts: tuple[int, ...]
    evaluated_scores: tuple[float, ...]
    status: str

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def bisection_count_search(
    low_count: int,
    high_count: int,
    target_score: float,
    evaluator: Callable[[int], float],
    target_tier: str,
    tolerance: float = 0.05,
    max_iterations: int = 8,
) -> BoundarySearchResult:
    """Search discrete session count toward a physical target score.

    The evaluator should run a cheap PF proxy or small PF call and return a
    monotonic-ish severity score.  This replaces the unbounded alpha ramp.
    """

    if low_count < 0 or high_count < low_count:
        raise ValueError("Invalid count bounds")
    left = int(low_count)
    right = int(high_count)
    evaluated_counts: list[int] = []
    evaluated_scores: list[float] = []
    best_count: int | None = None
    best_score: float | None = None
    best_distance = float("inf")

    for _ in range(max_iterations):
        mid = (left + right) // 2
        score = float(evaluator(mid))
        evaluated_counts.append(mid)
        evaluated_scores.append(score)
        distance = abs(score - target_score)
        if distance < best_distance:
            best_count = mid
            best_score = score
            best_distance = distance
        if distance <= tolerance:
            return BoundarySearchResult(target_tier, best_count, best_score, tuple(evaluated_counts), tuple(evaluated_scores), "hit")
        if score < target_score:
            left = mid + 1
        else:
            right = mid - 1
        if left > right:
            break

    status = "closest" if best_count is not None else "not_evaluated"
    return BoundarySearchResult(target_tier, best_count, best_score, tuple(evaluated_counts), tuple(evaluated_scores), status)
