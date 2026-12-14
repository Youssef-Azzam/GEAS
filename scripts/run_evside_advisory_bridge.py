from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evside_advisory_bridge.api import app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the EV-side advisory bridge API.")
    parser.add_argument("--host", default=os.getenv("EVSIDE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("EVSIDE_PORT", "8090")))
    args = parser.parse_args()
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=False,
    )
