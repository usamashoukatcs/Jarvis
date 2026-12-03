from datetime import datetime

import pytest

from jarvis.timeparse import parse_when

NOW = datetime(2026, 3, 10, 14, 30)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in 10 minutes", datetime(2026, 3, 10, 14, 40)),
        ("in an hour", datetime(2026, 3, 10, 15, 30)),
        ("in half an hour", datetime(2026, 3, 10, 15, 0)),
        ("in 2 days", datetime(2026, 3, 12, 14, 30)),
        ("at 5pm", datetime(2026, 3, 10, 17, 0)),
        ("at 17:45", datetime(2026, 3, 10, 17, 45)),
        ("at 9am", datetime(2026, 3, 11, 9, 0)),
        ("tomorrow at 8:15am", datetime(2026, 3, 11, 8, 15)),
        ("tomorrow", datetime(2026, 3, 11, 9, 0)),
        ("12am", datetime(2026, 3, 11, 0, 0)),
        ("2026-04-01T10:00", datetime(2026, 4, 1, 10, 0)),
    ],
)
def test_parse_when(text, expected):
    assert parse_when(text, NOW) == expected


@pytest.mark.parametrize("text", ["whenever", "at 25:00", "soon", "7"])
def test_unparseable(text):
    assert parse_when(text, NOW) is None
