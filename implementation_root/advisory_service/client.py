from __future__ import annotations

from typing import Any

import requests

from .schemas import AdvisoryResponse, ProposalRequest


class AdvisoryClient:
    def __init__(self, base_url: str, api_key: str | None = None, transport: Any | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport

    def evaluate(self, proposal: ProposalRequest) -> AdvisoryResponse:
        headers = {"x-api-key": self.api_key} if self.api_key else None
        payload = proposal.model_dump(mode="json")
        if self.transport is not None:
            response = self.transport.post("/v1/proposals/evaluate", json=payload, headers=headers)
        else:
            response = requests.post(f"{self.base_url}/v1/proposals/evaluate", json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        return AdvisoryResponse.model_validate(response.json())
