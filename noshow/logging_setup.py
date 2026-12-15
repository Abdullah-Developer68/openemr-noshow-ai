"""Structured JSON-lines event log for every AI decision."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

FORBIDDEN_KEYS = {"fname", "lname", "name", "phone", "phone_cell", "complaint", "api_key"}


class EventLog:
    def __init__(self, path: str | None) -> None:
        self.path = Path(path) if path else None
        self.events: list[dict] = []
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: object) -> dict:
        leaked = FORBIDDEN_KEYS & fields.keys()
        if leaked:
            raise ValueError(f"refusing to log sensitive fields: {sorted(leaked)}")
        record = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "event": event}
        record.update(fields)
        with self._lock:
            self.events.append(record)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")
        return record
