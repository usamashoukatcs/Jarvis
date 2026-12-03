"""Wires configuration, memory, tools, scheduler and a brain into one assistant."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Literal

from jarvis.brains import ClaudeBrain, HybridBrain, OfflineBrain, Reply
from jarvis.brains.base import ToolObserver
from jarvis.config import Config
from jarvis.memory import MemoryStore
from jarvis.scheduler import ReminderScheduler
from jarvis.tools import ToolContext, default_registry

log = logging.getLogger(__name__)

Mode = Literal["auto", "claude", "offline"]


def claude_available() -> tuple[bool, str]:
    try:
        import anthropic
    except ImportError:
        return False, "the 'anthropic' package is not installed"
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        try:
            anthropic.Anthropic()
        except Exception:
            return False, "no ANTHROPIC_API_KEY set"
    return True, ""


class Assistant:
    def __init__(
        self,
        config: Config | None = None,
        mode: Mode = "auto",
        confirm: Callable[[str], bool] | None = None,
        notify: Callable[[str], None] = print,
        observer: ToolObserver | None = None,
        client=None,
    ) -> None:
        self.config = config or Config.load()
        self.memory = MemoryStore(self.config.db_path)
        self.scheduler = ReminderScheduler(self.memory, notify)
        self.registry = default_registry()
        self.ctx = ToolContext(
            config=self.config,
            memory=self.memory,
            scheduler=self.scheduler,
            confirm=confirm or (lambda _p: False),
            notify=notify,
        )
        offline = OfflineBrain(self.registry, self.ctx, observer=observer)
        self.status_note = ""
        if mode == "offline":
            self.brain = offline
        else:
            ok, why = (True, "") if client is not None else claude_available()
            if not ok and mode == "claude":
                raise RuntimeError(f"Claude mode requested but {why}.")
            if ok:
                online = ClaudeBrain(self.registry, self.ctx, client=client, observer=observer)
                self.brain = online if mode == "claude" else HybridBrain(online, offline)
            else:
                self.brain = offline
                self.status_note = f"Running offline ({why})."

    def start(self) -> None:
        self.scheduler.start()

    def close(self) -> None:
        self.scheduler.stop()
        self.memory.close()

    def ask(self, text: str) -> Reply:
        text = text.strip()
        if not text:
            return Reply("", self.brain.name)
        self.memory.log_turn("user", text, self.brain.name)
        reply = self.brain.respond(text)
        self.memory.log_turn("assistant", reply.text, reply.brain)
        return reply

    def __enter__(self) -> Assistant:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
