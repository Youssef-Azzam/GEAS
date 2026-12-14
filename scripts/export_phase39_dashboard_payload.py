from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualization.phase39_dashboard_payload import export_phase39_public_ev_dashboard_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export strict Phase 3.9 / Phase 4 dashboard payload.")
    parser.add_argument("--implementation-root", default="implementation_root")
    parser.add_argument("--phase4-snapshot-id", default="phase4_phase39_public_ev_pilot_001")
    parser.add_argument("--phase3-9-snapshot-id", default="phase39_3_public_ev_moderate_010")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None
    result = export_phase39_public_ev_dashboard_payload(
        implementation_root=Path(args.implementation_root),
        phase4_snapshot_id=args.phase4_snapshot_id,
        phase3_9_snapshot_id=args.phase3_9_snapshot_id,
        output_dir=output_dir,
    )
    audit = result["audit"]
    metadata = result["metadata"]
    print(f"Dashboard verdict: {audit['verdict']}")
    print(f"Payload: {metadata['paths']['payload_json']}")
    print(f"Audit: {metadata['paths']['dashboard_scope_audit_json']}")


if __name__ == "__main__":
    main()
