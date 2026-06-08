from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.service import AdvisoryService


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed a runtime advisory SQLite/Postgres database with demo evaluations.")
    parser.add_argument("--database-url", required=True, help="SQLAlchemy database URL, e.g. sqlite:///outputs/advisory/advisory.sqlite3")
    args = parser.parse_args()

    service = AdvisoryService(settings=AdvisorySettings(database_url=args.database_url))
    for kind in ("safe", "cautious", "reject", "ood"):
        response = service.evaluate(demo_proposal(kind))
        print(f"{kind}: proposal_id={response.proposal_id} verdict={response.verdict} audit_id={response.audit_id}")
    print(f"tables={','.join(sorted(service.persistence.table_names())) if service.persistence else 'none'}")


if __name__ == "__main__":
    main()
