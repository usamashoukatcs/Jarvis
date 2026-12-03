"""Rule-based slot filling: turn an utterance + intent into tool arguments."""

from __future__ import annotations

import re

KNOWN_SITES = {
    "youtube": "youtube.com", "google": "google.com", "github": "github.com",
    "wikipedia": "wikipedia.org", "gmail": "mail.google.com", "reddit": "reddit.com",
    "linkedin": "linkedin.com", "stackoverflow": "stackoverflow.com",
    "stack overflow": "stackoverflow.com", "coursera": "coursera.org", "bbc": "bbc.com",
    "twitter": "x.com", "chatgpt": "chatgpt.com", "claude": "claude.ai",
}  # fmt: skip

APP_ALIASES = {
    "vs code": "code", "vscode": "code", "calculator": "gnome-calculator",
    "terminal": "gnome-terminal", "file manager": "nautilus", "files": "nautilus",
    "text editor": "gedit", "settings": "gnome-control-center", "chrome": "google-chrome",
}  # fmt: skip

_UNIT = (
    r"(km|mi|miles?|kg|lbs?|pounds?|c|f|k|celsius|fahrenheit|kelvin"
    r"|gb|mb|kb|tb|m|cm|mm|ft|feet|in|inches|yd|g|oz)"
)
_UNIT_NORMAL = {
    "miles": "mi", "mile": "mi", "lbs": "lb", "pounds": "lb", "pound": "lb",
    "celsius": "c", "fahrenheit": "f", "kelvin": "k", "feet": "ft", "inches": "in",
}  # fmt: skip

_WORD_OPS = [
    (r"\bto the power of\b", "**"), (r"\bsquare root of\s+([\d.]+)", r"sqrt(\1)"),
    (r"\b(times|multiplied by|x)\b", "*"), (r"\b(plus|and)\b", "+"), (r"\bminus\b", "-"),
    (r"\bdivided by\b", "/"), (r"\bpercent of\b", "/100*"), (r"%\s*of\b", "/100*"),
]  # fmt: skip


def _after(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.I)
    return m.group(1).strip(" ?.!") if m and m.group(1).strip(" ?.!") else None


def extract(intent: str, text: str) -> dict:
    t = text.strip()
    low = t.lower()
    if intent == "calculate":
        expr = re.sub(
            r"^(what('s| is)|calculate|compute|solve|evaluate|how much is|math|add|multiply)\s*",
            "",
            low,
        ).strip(" ?")
        m = re.match(r"([\d.]+)\s+by\s+([\d.]+)$", expr)
        if m and low.startswith("multiply"):
            expr = f"{m.group(1)}*{m.group(2)}"
        for pat, rep in _WORD_OPS:
            expr = re.sub(pat, rep, expr)
        return {"expression": expr}
    if intent == "convert_units":
        m = re.search(rf"([\d.]+)\s*{_UNIT}\s+(?:to|in|into)\s+{_UNIT}\b", low)
        if not m:
            m2 = re.search(rf"how many {_UNIT}\s+(?:is|in)\s+([\d.]+)\s*{_UNIT}", low)
            if not m2:
                return {}
            dst, value, src = m2.groups()
        else:
            value, src, dst = m.groups()
        norm = lambda u: _UNIT_NORMAL.get(u, u)  # noqa: E731
        return {"value": float(value), "from_unit": norm(src), "to_unit": norm(dst)}
    if intent == "get_weather":
        city = _after(r"\b(?:in|for|at)\s+([a-z .'-]+?)(?:\s+(?:today|tomorrow|now))?\??$", low)
        return {"city": city} if city else {}
    if intent == "wikipedia_summary":
        topic = _after(
            r"^(?:who (?:is|was)|what (?:is|are|was)|tell me about|explain|information about|"
            r"search wikipedia for|wikipedia|who invented)\s+(.+)$", t,
        )  # fmt: skip
        return {"topic": topic or t}
    if intent == "remember":
        fact = _after(
            r"^(?:please\s+)?(?:remember(?: that)?|note(?: that)?|don't forget(?: that)?|"
            r"save(?: that)?|keep in mind(?: that)?|memorize(?: that)?|store this)\s+(.+)$", t,
        )  # fmt: skip
        return {"fact": fact or t}
    if intent == "recall":
        return {"query": t}
    if intent == "set_reminder":
        when = _after(r"\b((?:in|at|tomorrow)\b.*?)(?:\s+to\s+.*)?$", low)
        if when and when.startswith("tomorrow") and " to " in when:
            when = when.split(" to ")[0]
        message = _after(r"\bto\s+(.+?)(?:\s+(?:in|at|tomorrow)\b.*)?$", low)
        if not message:
            message = "timer finished" if "timer" in low or "alarm" in low else "reminder"
        return {"message": message, "when": when} if when else {"message": message}
    if intent == "open_website":
        target = _after(
            r"^(?:open|go to|launch|visit|browse to|take me to)\s+(?:the website\s+)?(.+)$", low
        )
        if not target:
            return {}
        return {"url": KNOWN_SITES.get(target, target if "." in target else f"{target}.com")}
    if intent == "open_application":
        target = _after(r"^(?:open|launch|start|run)\s+(?:the\s+)?(.+?)(?:\s+app)?$", low)
        if not target:
            return {}
        return {"name": APP_ALIASES.get(target, target.replace(" ", "-"))}
    if intent == "search_files":
        name = _after(r"(?:named|called|for|my)\s+(?:files?\s+(?:named|for)\s+)?([\w.\-]+)", low)
        return {"name_contains": name} if name else {}
    return {}
