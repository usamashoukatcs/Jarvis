from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolTrace:
    name: str
    args: dict
    result: str
    ok: bool


@dataclass
class Reply:
    text: str
    brain: str
    tools: list[ToolTrace] = field(default_factory=list)
    should_exit: bool = False


ToolObserver = Callable[[ToolTrace], None]


class Brain(Protocol):
    name: str

    def respond(self, text: str) -> Reply: ...

    def reset(self) -> None: ...
