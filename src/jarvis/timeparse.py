"""Parse natural time expressions like 'in 10 minutes' or 'tomorrow at 9am'."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

_UNITS = {
    "s": "seconds", "sec": "seconds", "secs": "seconds", "second": "seconds",
    "seconds": "seconds",
    "m": "minutes", "min": "minutes", "mins": "minutes", "minute": "minutes",
    "minutes": "minutes",
    "h": "hours", "hr": "hours", "hrs": "hours", "hour": "hours", "hours": "hours",
    "d": "days", "day": "days", "days": "days",
}  # fmt: skip
_WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10,
    "fifteen": 15, "twenty": 20, "thirty": 30, "half an": 0.5, "half a": 0.5,
}  # fmt: skip

_RELATIVE = re.compile(
    r"\bin\s+(\d+(?:\.\d+)?|half an|half a|an?|one|two|three|four|five|ten|fifteen|twenty|thirty)"
    r"\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b"
)
_CLOCK = re.compile(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b")


def parse_when(text: str, now: datetime | None = None) -> datetime | None:
    """Return the absolute datetime described by ``text``, or None if not understood."""
    now = now or datetime.now()
    t = text.lower().strip()

    if m := _RELATIVE.search(t):
        raw, unit = m.group(1), _UNITS[m.group(2)]
        amount = float(raw) if raw[0].isdigit() else _WORD_NUMBERS[raw]
        return now + timedelta(**{unit: amount})

    try:
        return datetime.fromisoformat(text.strip())
    except ValueError:
        pass

    day_offset = 1 if "tomorrow" in t else 0
    clock = None
    for m in _CLOCK.finditer(t):
        if m.group(3) or m.group(2) or m.group(0).startswith("at"):
            clock = m
            break
    if clock is None:
        if day_offset:
            return now.replace(hour=9, minute=0, second=0, microsecond=0) + timedelta(days=1)
        return None

    hour, minute = int(clock.group(1)), int(clock.group(2) or 0)
    if clock.group(3) == "pm" and hour < 12:
        hour += 12
    if clock.group(3) == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    when = now.replace(hour=hour, minute=minute, second=0, microsecond=0) + timedelta(
        days=day_offset
    )
    if when <= now and not day_offset:
        when += timedelta(days=1)
    return when
