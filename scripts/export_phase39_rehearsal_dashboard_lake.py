from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualization.phase39_rehearsal_dashboard_lake import build_phase39_rehearsal_dashboard_lake


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lazy Phase 3.9/Phase 4 rehearsal dashboard lake.")
    parser.add_argument("--implementation-root", default="implementation_root")
    parser.add_argument("--phase3-9-snapshot-id", default="phase39_rehearsal_1000_topology_001")
    parser.add_argument("--phase4-snapshot-id", default="phase4_rehearsal_1000_001")
    parser.add_argument("--selection-file", default="implementation_root/topology/phase3_9/rehearsal_1000_canonical_selection.parquet")
    parser.add_argument("--alternatives-file", default="implementation_root/topology/phase3_9/rehearsal_1000_candidate_alternatives.parquet")
    parser.add_argument("--output-dir", default="implementation_root/dashboard/phase39_rehearsal_1000")
    parser.add_argument("--dashboard-public-dir", default="dashboard/public/data/phase39_rehearsal_1000")
    parser.add_argument("--timestep-chunk-size", type=int, default=12)
    args = parser.parse_args()

    result = build_phase39_rehearsal_dashboard_lake(
        implementation_root=Path(args.implementation_root),
        phase3_9_snapshot_id=args.phase3_9_snapshot_id,
        phase4_snapshot_id=args.phase4_snapshot_id,
        selection_file=Path(args.selection_file),
        alternatives_file=Path(args.alternatives_file),
        output_dir=Path(args.output_dir),
        dashboard_public_dir=Path(args.dashboard_public_dir) if args.dashboard_public_dir else None,
        timestep_chunk_size=args.timestep_chunk_size,
    )
    print(json.dumps({
        "verdict": result["audit"]["verdict"],
        "output_dir": args.output_dir,
        "dashboard_public_dir": args.dashboard_public_dir,
        "area_count": result["audit"]["area_count"],
        "scenario_count": result["audit"]["scenario_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
