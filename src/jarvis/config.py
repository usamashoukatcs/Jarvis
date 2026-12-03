"""Configuration: defaults < TOML file < environment variables."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

DEFAULT_HOME = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis"))


@dataclass
class Config:
    user_name: str = "there"
    model: str = "claude-opus-5-5"
    effort: str = "low"
    max_tokens: int = 16000
    max_tool_rounds: int = 8
    data_dir: Path = field(default_factory=lambda: DEFAULT_HOME)
    voice_enabled: bool = False
    speech_rate: int = 175
    require_confirmation: bool = True
    web_host: str = "127.0.0.1"
    web_port: int = 8765

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        cfg = cls()
        path = path or Path(os.environ.get("JARVIS_CONFIG", DEFAULT_HOME / "config.toml"))
        if path.exists():
            with path.open("rb") as fh:
                cfg._apply(tomllib.load(fh))
        env = {
            f.name: os.environ[f"JARVIS_{f.name.upper()}"]
            for f in fields(cls)
            if f"JARVIS_{f.name.upper()}" in os.environ
        }
        cfg._apply(env)
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        return cfg

    def _apply(self, values: dict) -> None:
        types = {f.name: f.type for f in fields(self)}
        for key, raw in values.items():
            if key not in types:
                continue
            current = getattr(self, key)
            if isinstance(current, bool):
                value = raw if isinstance(raw, bool) else str(raw).lower() in {"1", "true", "yes"}
            elif isinstance(current, int):
                value = int(raw)
            elif isinstance(current, Path):
                value = Path(raw).expanduser()
            else:
                value = str(raw)
            setattr(self, key, value)
