"""Hybrid brain: Claude first, offline brain whenever the API is unavailable."""

from __future__ import annotations

import logging

from jarvis.brains.base import Reply
from jarvis.brains.claude import ClaudeBrain
from jarvis.brains.offline import OfflineBrain

log = logging.getLogger(__name__)


def _api_errors() -> tuple[type[BaseException], ...]:
    try:
        import anthropic
    except ImportError:
        return ()
    return (anthropic.APIConnectionError, anthropic.APIStatusError)


class HybridBrain:
    name = "hybrid"

    def __init__(self, online: ClaudeBrain, offline: OfflineBrain) -> None:
        self.online, self.offline = online, offline
        self._errors = _api_errors()

    def reset(self) -> None:
        self.online.reset()
        self.offline.reset()

    def respond(self, text: str) -> Reply:
        pred = self.offline.classifier.predict(text)
        if pred.intent == "goodbye" and pred.confidence > 0.8 and len(text.split()) <= 4:
            return self.offline.respond(text)
        try:
            return self.online.respond(text)
        except self._errors as exc:
            reason = _describe(exc)
            log.info("Claude unavailable (%s); using offline brain", reason)
            reply = self.offline.respond(text)
            reply.text = f"[offline: {reason}] {reply.text}"
            return reply


def _describe(exc: BaseException) -> str:
    import anthropic

    if isinstance(exc, anthropic.AuthenticationError):
        return "API key rejected"
    if isinstance(exc, anthropic.RateLimitError):
        return "rate limited"
    if isinstance(exc, anthropic.APIConnectionError):
        return "no connection"
    if isinstance(exc, anthropic.APIStatusError):
        return f"API error {exc.status_code}"
    return type(exc).__name__
