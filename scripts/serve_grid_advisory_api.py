"""Serve the local DigitalTwin grid advisory API."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from grid_advisory.api import create_app


app = create_app(
    replay_dir=os.getenv("GRID_ADVISORY_REPLAY_DIR"),
    engine_label_dir=os.getenv("GRID_ADVISORY_ENGINE_LABEL_DIR"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--replay-dir", type=Path, default=None)
    parser.add_argument(
        "--engine-label-dir",
        type=Path,
        default=None,
        help="Optional directory containing precomputed PF/OPF/surrogate label tables for ac_pf/opf/hybrid modes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import uvicorn

    target_app = (
        app
        if args.replay_dir is None and args.engine_label_dir is None
        else create_app(replay_dir=args.replay_dir, engine_label_dir=args.engine_label_dir)
    )
    uvicorn.run(target_app, host=args.host, port=args.port, reload=bool(args.reload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
