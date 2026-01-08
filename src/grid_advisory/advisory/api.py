from fastapi import FastAPI
from grid_advisory.core.contracts import EvaluateProposalRequest, EvaluateProposalResponse

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/evaluateProposal", response_model=EvaluateProposalResponse)
def evaluate_proposal(payload: EvaluateProposalRequest):
    # Phase 0: fake implementation
    return EvaluateProposalResponse(
        proposal_id=payload.meta.proposal_id,
        verdict="OK",
        stress_score=0.1,
    )
