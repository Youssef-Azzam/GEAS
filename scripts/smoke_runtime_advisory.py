from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.demo_fixtures import demo_proposal


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a runtime advisory smoke evaluation.")
    parser.add_argument("--base-url", default=None, help="Optional running advisory API base URL, e.g. http://127.0.0.1:8088")
    parser.add_argument("--kind", default="safe", choices=["safe", "cautious", "reject", "ood"])
    args = parser.parse_args()

    proposal = demo_proposal(args.kind)
    if args.base_url:
        response = requests.post(
            f"{args.base_url.rstrip('/')}/v1/proposals/evaluate",
            json=proposal.model_dump(mode="json"),
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    else:
        service = create_app().state.advisory_service
        payload = service.evaluate(proposal).model_dump(mode="json")
    print(json.dumps({key: payload[key] for key in ("proposal_id", "audit_id", "verdict", "model_status")}, indent=2))


if __name__ == "__main__":
    main()
