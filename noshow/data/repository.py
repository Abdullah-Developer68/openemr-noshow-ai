"""Data access for the simulated OpenEMR database (SQLite)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, date, datetime
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Repository:
    def __init__(self, db_path: str = ":memory:") -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA.read_text())
        self._lock = threading.RLock()

    # ---------- reads ----------
    def _one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def patient(self, pid: int) -> sqlite3.Row | None:
        return self._one("SELECT * FROM patient_data WHERE pid = ?", (pid,))

    def user(self, user_id: int) -> sqlite3.Row | None:
        return self._one("SELECT * FROM users WHERE id = ?", (user_id,))

    def slot_taken(self, provider_id: int, day: date, start: str) -> bool:
        row = self._one(
            "SELECT COUNT(*) FROM openemr_postcalendar_events WHERE pc_aid = ? "
            "AND pc_eventDate = ? AND pc_startTime = ? AND pc_apptstatus != 'Cancelled'",
            (provider_id, day.isoformat(), start),
        )
        return row[0] > 0

    def overbooks_in_session(self, provider_id: int, day: date) -> int:
        row = self._one(
            "SELECT COUNT(*) FROM openemr_postcalendar_events WHERE pc_aid = ? "
            "AND pc_eventDate = ? AND is_overbook_slot = 1",
            (provider_id, day.isoformat()),
        )
        return row[0]

    def attendance_history(self, pid: int, before: date) -> tuple[int, int]:
        """(appointments with a known outcome before `before`, of which no-shows)."""
        row = self._one(
            "SELECT COUNT(*), COALESCE(SUM(f.actual_outcome = 'No-Show'), 0) "
            "FROM openemr_postcalendar_events e JOIN ai_patient_feedback f USING (pc_eid) "
            "WHERE e.pc_pid = ? AND e.pc_eventDate < ? AND f.actual_outcome != 'Cancelled'",
            (pid, before.isoformat()),
        )
        return int(row[0]), int(row[1])

    def prediction(self, prediction_id: int) -> sqlite3.Row | None:
        return self._one(
            "SELECT * FROM ai_appointment_predictions WHERE prediction_id = ?", (prediction_id,)
        )

    def pending_reviews(self) -> list[sqlite3.Row]:
        return self._all(
            "SELECT p.*, e.pc_pid, e.pc_eventDate, e.pc_startTime "
            "FROM ai_appointment_predictions p JOIN openemr_postcalendar_events e USING (pc_eid) "
            "WHERE p.status = 'PENDING_REVIEW' ORDER BY p.prediction_id"
        )

    # ---------- writes ----------
    def add_patient(self, **cols: object) -> None:
        names = ", ".join(cols)
        marks = ", ".join("?" for _ in cols)
        with self._lock, self.conn:
            self.conn.execute(
                f"INSERT INTO patient_data ({names}) VALUES ({marks})", tuple(cols.values())
            )

    def add_user(self, user_id: int, username: str, role: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO users (id, username, role) VALUES (?, ?, ?)", (user_id, username, role)
            )

    def insert_appointment(
        self,
        pid: int,
        provider_id: int,
        day: date,
        start: str,
        title: str,
        sms_reminder: bool,
        overbook: bool = False,
        status: str = "Scheduled",
    ) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO openemr_postcalendar_events (pc_pid, pc_aid, pc_eventDate, "
                "pc_startTime, pc_title, pc_apptstatus, pc_time, sms_reminder, is_overbook_slot) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    provider_id,
                    day.isoformat(),
                    start,
                    title,
                    status,
                    _now(),
                    int(sms_reminder),
                    int(overbook),
                ),
            )
            return int(cur.lastrowid)

    def insert_prediction(self, pc_eid: int, **cols: object) -> int:
        cols = {"pc_eid": pc_eid, "created_at": _now(), **cols}
        names = ", ".join(cols)
        marks = ", ".join("?" for _ in cols)
        with self._lock, self.conn:
            cur = self.conn.execute(
                f"INSERT INTO ai_appointment_predictions ({names}) VALUES ({marks})",
                tuple(cols.values()),
            )
            return int(cur.lastrowid)

    def update_prediction(self, prediction_id: int, **cols: object) -> None:
        sets = ", ".join(f"{k} = ?" for k in cols)
        with self._lock, self.conn:
            self.conn.execute(
                f"UPDATE ai_appointment_predictions SET {sets} WHERE prediction_id = ?",
                (*cols.values(), prediction_id),
            )

    def add_audit(self, prediction_id: int, action: str, **cols: object) -> int:
        cols = {
            "prediction_id": prediction_id,
            "review_action": action,
            "execution_timestamp": _now(),
            **cols,
        }
        names = ", ".join(cols)
        marks = ", ".join("?" for _ in cols)
        with self._lock, self.conn:
            cur = self.conn.execute(
                f"INSERT INTO ai_model_audit_logs ({names}) VALUES ({marks})", tuple(cols.values())
            )
            return int(cur.lastrowid)

    def add_feedback(self, pc_eid: int, outcome: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO ai_patient_feedback (pc_eid, actual_outcome) VALUES (?, ?)",
                (pc_eid, outcome),
            )

    def table_snapshot(self, table: str) -> list[tuple]:
        return [tuple(r) for r in self._all(f"SELECT * FROM {table} ORDER BY 1")]
