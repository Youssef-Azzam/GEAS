"""Runtime Grid EV advisory service."""

from .schemas import AdvisoryResponse, ProposalRequest, Verdict
from .service import AdvisoryService


def create_app(*args, **kwargs):
    """Import FastAPI only in API processes, not in the solver worker."""
    from .app import create_app as _create_app

    return _create_app(*args, **kwargs)


__all__ = ["AdvisoryResponse", "AdvisoryService", "ProposalRequest", "Verdict", "create_app"]
