"""Offline brain: intent classifier + slot filling + tool dispatch. Needs no network."""

from __future__ import annotations

import random
import re
import shutil

from jarvis.brains.base import Reply, ToolObserver, ToolTrace
from jarvis.nlu import NaiveBayesClassifier, extract, train_default
from jarvis.nlu.slots import APP_ALIASES, KNOWN_SITES
from jarvis.tools import ToolContext, ToolError, ToolRegistry
from jarvis.tools.registry import DECLINED

CONFIDENCE_THRESHOLD = 0.45

_SMALL_TALK = {
    "greeting": [
        "Hello{name}. How can I help?", "At your service{name}.", "Hi{name}, I'm listening.",
    ],
    "goodbye": ["Goodbye{name}.", "Shutting down. See you soon{name}."],
    "thanks": ["Anytime{name}.", "Happy to help{name}.", "You're welcome{name}."],
}  # fmt: skip

_ASK_FOR = {
    "get_weather": "Which city should I check the weather for?",
    "convert_units": "Tell me the value and units, e.g. 'convert 10 km to mi'.",
    "set_reminder": "When should I remind you? e.g. 'in 10 minutes' or 'at 5pm'.",
    "open_website": "Which website should I open?",
    "open_application": "Which application should I open?",
    "search_files": "What part of the file name should I search for?",
}


def _disambiguate_open(intent: str, text: str) -> str:
    """'open X' is ambiguous between a website and an app; the target decides."""
    if intent not in {"open_website", "open_application"}:
        return intent
    target = re.sub(r"^(open|launch|start|run|go to|visit|browse to)\s+(the\s+)?", "",
                    text.lower().strip()).removesuffix(" app")  # fmt: skip
    if "." in target or target in KNOWN_SITES or target.endswith(" website"):
        return "open_website"
    if target in APP_ALIASES or shutil.which(target):
        return "open_application"
    return intent


class OfflineBrain:
    name = "offline"

    def __init__(
        self,
        registry: ToolRegistry,
        ctx: ToolContext,
        classifier: NaiveBayesClassifier | None = None,
        observer: ToolObserver | None = None,
    ) -> None:
        self.registry, self.ctx = registry, ctx
        self.classifier = classifier or train_default()
        self.observer = observer

    def reset(self) -> None:
        pass

    def respond(self, text: str) -> Reply:
        pred = self.classifier.predict(text)
        intent = pred.intent
        name = getattr(self.ctx.config, "user_name", "")
        suffix = f", {name}" if name and name != "there" else ""

        if pred.confidence < CONFIDENCE_THRESHOLD:
            guesses = ", ".join(i for i, _ in pred.ranking[:2])
            return Reply(
                f"I'm not sure what you mean (best guesses: {guesses}). "
                "Try 'help' to see what I can do offline, or set ANTHROPIC_API_KEY "
                "for full conversation.",
                self.name,
            )
        if intent in _SMALL_TALK:
            msg = random.choice(_SMALL_TALK[intent]).format(name=suffix)
            return Reply(msg, self.name, should_exit=intent == "goodbye")
        if intent == "help":
            names = ", ".join(spec.name for spec in self.registry)
            return Reply(f"I can use these skills: {names}.", self.name)

        intent = _disambiguate_open(intent, text)
        args = extract(intent, text)
        if intent not in self.registry:
            return Reply(f"I understood '{intent}' but have no skill for it.", self.name)
        spec = self.registry.get(intent)
        missing = [r for r in spec.parameters["required"] if r not in args]
        if missing:
            return Reply(_ASK_FOR.get(intent, f"I need: {', '.join(missing)}."), self.name)

        try:
            result = self.registry.call(intent, args, self.ctx)
            trace = ToolTrace(intent, args, result, ok=True)
            if result == DECLINED:
                result = "Okay, I won't do that."
        except ToolError as exc:
            result = f"Sorry, that didn't work: {exc}"
            trace = ToolTrace(intent, args, str(exc), ok=False)
        if self.observer:
            self.observer(trace)
        return Reply(result, self.name, tools=[trace])
