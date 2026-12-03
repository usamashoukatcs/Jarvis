"""Background thread that fires due reminders."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime

from jarvis.memory import MemoryStore


class ReminderScheduler:
    def __init__(
        self,
        store: MemoryStore,
        notify: Callable[[str], None],
        interval: float = 1.0,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.store, self.notify, self.interval, self.clock = store, notify, interval, clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self) -> int:
        """Deliver every reminder that is due. Returns how many fired."""
        fired = 0
        now = self.clock()
        for reminder in self.store.pending_reminders():
            if reminder.due_at > now:
                break
            self.notify(f"Reminder: {reminder.message}")
            self.store.mark_delivered(reminder.id)
            fired += 1
        return fired

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="jarvis-reminders", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception as exc:
                self.notify(f"[scheduler error] {exc}")
