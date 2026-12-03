"""Persistent memory backed by SQLite.

Three tables:
* ``memories``  - long-term facts the user asked Jarvis to remember
* ``reminders`` - scheduled reminders (survive restarts)
* ``turns``     - a log of every exchange, for history and analytics
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jarvis.memory.retrieval import BM25

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message TEXT NOT NULL,
    due_at TEXT NOT NULL,
    delivered INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    brain TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    tags: str
    created_at: str


@dataclass(frozen=True)
class Reminder:
    id: int
    message: str
    due_at: datetime


class MemoryStore:
    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._db:
            return self._db.execute(sql, params)

    def remember(self, text: str, tags: str = "") -> int:
        cur = self._exec(
            "INSERT INTO memories (text, tags, created_at) VALUES (?, ?, ?)",
            (text.strip(), tags.strip(), datetime.now().isoformat(timespec="seconds")),
        )
        return int(cur.lastrowid)

    def all_memories(self) -> list[Memory]:
        rows = self._exec("SELECT id, text, tags, created_at FROM memories ORDER BY id").fetchall()
        return [Memory(*r) for r in rows]

    def recall(self, query: str, k: int = 5) -> list[Memory]:
        memories = self.all_memories()
        if not memories:
            return []
        index = BM25([f"{m.text} {m.tags}" for m in memories])
        return [memories[i] for i, _ in index.top_k(query, k)]

    def forget(self, memory_id: int) -> bool:
        return self._exec("DELETE FROM memories WHERE id = ?", (memory_id,)).rowcount > 0

    def add_reminder(self, message: str, due_at: datetime) -> int:
        cur = self._exec(
            "INSERT INTO reminders (message, due_at) VALUES (?, ?)",
            (message, due_at.isoformat(timespec="seconds")),
        )
        return int(cur.lastrowid)

    def pending_reminders(self) -> list[Reminder]:
        rows = self._exec(
            "SELECT id, message, due_at FROM reminders WHERE delivered = 0 ORDER BY due_at"
        ).fetchall()
        return [Reminder(i, m, datetime.fromisoformat(d)) for i, m, d in rows]

    def mark_delivered(self, reminder_id: int) -> None:
        self._exec("UPDATE reminders SET delivered = 1 WHERE id = ?", (reminder_id,))

    def log_turn(self, role: str, text: str, brain: str) -> None:
        self._exec(
            "INSERT INTO turns (role, text, brain, created_at) VALUES (?, ?, ?, ?)",
            (role, text, brain, datetime.now().isoformat(timespec="seconds")),
        )

    def stats(self) -> dict[str, int]:
        q = lambda sql: self._exec(sql).fetchone()[0]  # noqa: E731
        return {
            "memories": q("SELECT COUNT(*) FROM memories"),
            "pending_reminders": q("SELECT COUNT(*) FROM reminders WHERE delivered = 0"),
            "turns": q("SELECT COUNT(*) FROM turns"),
        }
