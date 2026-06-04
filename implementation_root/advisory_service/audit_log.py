from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from .schemas import AuditRecord


class AuditLogger:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._records: dict[str, AuditRecord] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, payload: dict[str, Any]) -> AuditRecord:
        record = AuditRecord.model_validate({"audit_id": f"audit-{uuid.uuid4().hex[:16]}", **payload})
        self._records[record.audit_id] = record
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")
        return record

    def get(self, audit_id: str) -> AuditRecord | None:
        return self._records.get(audit_id)

    def records(self) -> list[AuditRecord]:
        return list(self._records.values())


def hash_payload(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
