import math

import pytest

from jarvis.tools.calculator import CalcError, evaluate, format_number


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2+3*4", 14),
        ("(2+3)*4", 20),
        ("2^10", 1024),
        ("-3 + 5", 2),
        ("sqrt(81)", 9),
        ("10 % 3", 1),
        ("log10(1000)", 3),
        ("pi", math.pi),
        ("max(3, 9, 4)", 9),
    ],
)
def test_evaluates(expr, expected):
    assert evaluate(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "(1).__class__",
        "[x for x in range(3)]",
        "lambda: 1",
        "9**9**9",
        "factorial(100000)",
        "1/0",
        "2 +",
    ],
)
def test_rejects_unsafe_or_invalid(expr):
    with pytest.raises(CalcError):
        evaluate(expr)


def test_format_number():
    assert format_number(4.0) == "4"
    assert format_number(1 / 3) == "0.3333333333"
