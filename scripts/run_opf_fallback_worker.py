from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from redis import Redis
from rq import Queue, Worker


def main() -> None:
    redis_url = os.getenv("ADVISORY_REDIS_URL", "redis://redis:6379/0")
    connection = Redis.from_url(redis_url)
    queue = Queue("opf-fallback", connection=connection)
    worker = Worker([queue], connection=connection, name=os.getenv("OPF_WORKER_NAME", "opf-fallback-worker-1"))
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()
