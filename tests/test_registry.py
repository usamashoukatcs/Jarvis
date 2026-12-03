from typing import Literal

import pytest

from jarvis.tools.registry import DECLINED, Risk, ToolContext, ToolError, ToolRegistry, build_spec


def sample(ctx: ToolContext, city: str, days: int = 1, unit: Literal["c", "f"] = "c") -> str:
    """Forecast weather.

    Args:
        city: City name.
        days: How many days
            ahead to forecast.
        unit: Temperature unit.
    """
    return f"{city}:{days}:{unit}"


def test_schema_from_type_hints_and_docstring():
    spec = build_spec(sample)
    props = spec.parameters["properties"]
    assert spec.description == "Forecast weather."
    assert spec.wants_ctx and "ctx" not in props
    assert props["city"] == {"type": "string", "description": "City name."}
    assert props["days"]["type"] == "integer" and props["days"]["default"] == 1
    assert props["days"]["description"] == "How many days ahead to forecast."
    assert props["unit"]["enum"] == ["c", "f"]
    assert spec.parameters["required"] == ["city"]


def test_call_validates_and_coerces(ctx):
    reg = ToolRegistry()
    reg.register(build_spec(sample))
    assert reg.call("sample", {"city": "Oslo", "days": "3"}, ctx) == "Oslo:3:c"
    with pytest.raises(ToolError, match="Missing"):
        reg.call("sample", {}, ctx)
    with pytest.raises(ToolError, match="Unknown"):
        reg.call("sample", {"city": "x", "bogus": 1}, ctx)
    with pytest.raises(ToolError, match="one of"):
        reg.call("sample", {"city": "x", "unit": "k"}, ctx)
    with pytest.raises(ToolError, match="integer"):
        reg.call("sample", {"city": "x", "days": "many"}, ctx)


def test_risky_tool_requires_confirmation(ctx):
    calls = []
    reg = ToolRegistry()

    @reg.tool(risk=Risk.CONFIRM)
    def launch(name: str) -> str:
        """Launch something.

        Args:
            name: What to launch.
        """
        calls.append(name)
        return "launched"

    assert reg.call("launch", {"name": "rocket"}, ctx) == DECLINED
    assert calls == []
    ctx.confirm = lambda _p: True
    assert reg.call("launch", {"name": "rocket"}, ctx) == "launched"


def test_tool_exceptions_become_tool_errors(ctx):
    reg = ToolRegistry()

    @reg.tool()
    def broken() -> str:
        """Always fails."""
        raise RuntimeError("boom")

    with pytest.raises(ToolError, match="RuntimeError: boom"):
        reg.call("broken", {}, ctx)


def test_missing_docstring_rejected():
    def nodoc(x: int) -> str:
        return ""

    with pytest.raises(ValueError):
        build_spec(nodoc)


def test_default_registry_is_sorted_and_serialisable(registry):
    tools = registry.anthropic_tools()
    names = [t["name"] for t in tools]
    assert names == sorted(names)
    assert {"calculate", "remember", "recall", "set_reminder", "get_weather"} <= set(names)
    for t in tools:
        assert t["input_schema"]["type"] == "object"
