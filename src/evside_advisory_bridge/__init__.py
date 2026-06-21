"""EV-side station recommendation bridge for the Final Twin dashboard."""

from .contracts import RecommendationRequest, RecommendationResponse

__all__ = ["RecommendationRequest", "RecommendationResponse", "RecommendationService"]


def __getattr__(name: str):
    if name == "RecommendationService":
        from .service import RecommendationService

        return RecommendationService
    raise AttributeError(name)
