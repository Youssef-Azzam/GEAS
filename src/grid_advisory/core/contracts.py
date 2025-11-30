from pydantic import BaseModel
from datetime import datetime
from typing import List

class TimeHorizon(BaseModel):
    start: datetime
    end: datetime
    timestep_minutes: int

class EVProfile(BaseModel):
    bus_ids: List[str]
    P_EV: List[List[float]]

class ProposalMeta(BaseModel):
    proposal_id: str
    feeder_id: str
    aggregator_id: str
    submitted_at: datetime

class EvaluateProposalRequest(BaseModel):
    horizon: TimeHorizon
    ev_profile: EVProfile
    meta: ProposalMeta

class EvaluateProposalResponse(BaseModel):
    proposal_id: str
    verdict: str  # "OK" | "CAUTIOUS" | "REJECT"
    stress_score: float
