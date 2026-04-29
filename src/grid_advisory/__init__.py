"""Local grid advisory API used by the EV-side RL integration."""

from .contracts import (
    BatchGridAdvisoryRequest,
    BatchGridAdvisoryResponse,
    ConstraintEnvelopeRequest,
    ConstraintEnvelopeResponse,
    GridAdvisoryResponse,
    GridSchedulePoint,
    GridScheduleProposal,
)
from .service import GridAdvisoryService


def create_app(*args, **kwargs):
    from .api import create_app as _create_app

    return _create_app(*args, **kwargs)


def create_runtime_app(*args, **kwargs):
    from implementation_root.advisory_service.app import create_app as _create_runtime_app

    return _create_runtime_app(*args, **kwargs)


try:
    from implementation_root.advisory_service import AdvisoryResponse, AdvisoryService, ProposalRequest
except Exception:  # pragma: no cover - compatibility package may be absent in old installs
    AdvisoryResponse = None
    AdvisoryService = None
    ProposalRequest = None


__all__ = [
    "AdvisoryResponse",
    "AdvisoryService",
    "BatchGridAdvisoryRequest",
    "BatchGridAdvisoryResponse",
    "ConstraintEnvelopeRequest",
    "ConstraintEnvelopeResponse",
    "GridAdvisoryResponse",
    "GridAdvisoryService",
    "GridSchedulePoint",
    "GridScheduleProposal",
    "ProposalRequest",
    "create_app",
    "create_runtime_app",
]
