"""Tool registry.

A *tool* is a plain Python function decorated with ``@tool``. The registry
derives a JSON Schema for its arguments from the type hints and the
Google-style docstring, so the same function can be offered to an LLM
(which picks tools itself) or dispatched by the offline intent classifier.

A parameter named ``ctx`` is never exposed to the model; the registry
injects the running :class:`ToolContext` there instead.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, get_args, get_origin

DECLINED = "The user declined this action."


class Risk(StrEnum):
    SAFE = "safe"
    CONFIRM = "confirm"


class ToolError(Exception):
    """Raised by a tool for an expected failure; the message is shown to the model."""


@dataclass
class ToolSpec:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict[str, Any]
    risk: Risk = Risk.SAFE
    wants_ctx: bool = False

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


@dataclass
class ToolContext:
    """Everything a tool may need at runtime. Built once per assistant."""

    config: Any
    memory: Any = None
    scheduler: Any = None
    confirm: Callable[[str], bool] = lambda _prompt: False
    notify: Callable[[str], None] = print
    extras: dict[str, Any] = field(default_factory=dict)


_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_for(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    if origin is Literal:
        values = list(get_args(annotation))
        return {"type": _PY_TO_JSON[type(values[0])], "enum": values}
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        if len(inner) == 1:
            return _schema_for(inner[0])
        return {"anyOf": [_schema_for(a) for a in inner]}
    if origin in (list, tuple, set):
        args = get_args(annotation)
        return {"type": "array", "items": _schema_for(args[0]) if args else {}}
    if origin is dict or annotation is dict:
        return {"type": "object"}
    if annotation in _PY_TO_JSON:
        return {"type": _PY_TO_JSON[annotation]}
    raise TypeError(f"Unsupported tool parameter type: {annotation!r}")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {arg: description})."""
    doc = inspect.cleandoc(doc or "")
    summary, _, rest = doc.partition("\nArgs:")
    arg_docs: dict[str, str] = {}
    current = None
    for line in rest.splitlines():
        match = re.match(r"\s{2,}(\w+)(?:\s*\([^)]*\))?:\s*(.*)", line)
        if match:
            current = match.group(1)
            arg_docs[current] = match.group(2).strip()
        elif current and line.strip():
            if re.match(r"\S", line):
                current = None
            else:
                arg_docs[current] += " " + line.strip()
    return " ".join(summary.split()), arg_docs


def build_spec(
    func: Callable[..., Any], name: str | None = None, risk: Risk = Risk.SAFE
) -> ToolSpec:
    hints = typing.get_type_hints(func)
    summary, arg_docs = _parse_docstring(func.__doc__ or "")
    if not summary:
        raise ValueError(f"Tool {func.__name__} needs a docstring; the model relies on it.")
    properties: dict[str, Any] = {}
    required: list[str] = []
    wants_ctx = False
    for pname, param in inspect.signature(func).parameters.items():
        if pname == "ctx":
            wants_ctx = True
            continue
        if pname not in hints:
            raise TypeError(f"{func.__name__}.{pname} needs a type hint")
        prop = _schema_for(hints[pname])
        if pname in arg_docs:
            prop["description"] = arg_docs[pname]
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            prop["default"] = param.default
        properties[pname] = prop
    schema = {"type": "object", "properties": properties, "required": required}
    return ToolSpec(name or func.__name__, summary, func, schema, risk, wants_ctx)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def tool(self, name: str | None = None, risk: Risk = Risk.SAFE):
        def decorator(func):
            self.register(build_spec(func, name, risk))
            return func

        return decorator

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(sorted(self._tools.values(), key=lambda s: s.name))

    def get(self, name: str) -> ToolSpec:
        return self._tools[name]

    def anthropic_tools(self) -> list[dict[str, Any]]:
        return [spec.to_anthropic() for spec in self]

    def validate(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        """Check args against the schema and fill defaults. Raises ToolError."""
        if not isinstance(args, dict):
            raise ToolError("Arguments must be a JSON object.")
        props = spec.parameters["properties"]
        unknown = set(args) - set(props)
        if unknown:
            raise ToolError(f"Unknown argument(s): {', '.join(sorted(unknown))}")
        missing = [r for r in spec.parameters["required"] if r not in args]
        if missing:
            raise ToolError(f"Missing required argument(s): {', '.join(missing)}")
        clean = {}
        for key, prop in props.items():
            if key not in args:
                clean[key] = prop.get("default")
                continue
            clean[key] = _coerce(key, args[key], prop)
        return clean

    def call(self, name: str, args: dict[str, Any], ctx: ToolContext) -> str:
        """Run a tool and always return text. Errors raise ToolError."""
        if name not in self._tools:
            raise ToolError(f"No tool named {name!r}.")
        spec = self._tools[name]
        clean = self.validate(spec, args)
        if spec.risk is Risk.CONFIRM and getattr(ctx.config, "require_confirmation", True):
            pretty = ", ".join(f"{k}={v!r}" for k, v in clean.items())
            if not ctx.confirm(f"Allow Jarvis to run {name}({pretty})?"):
                return DECLINED
        if spec.wants_ctx:
            clean["ctx"] = ctx
        try:
            result = spec.func(**clean)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        return result if isinstance(result, str) else str(result)


def _coerce(key: str, value: Any, prop: dict[str, Any]) -> Any:
    kind = prop.get("type")
    try:
        if kind == "integer" and not isinstance(value, bool):
            value = int(value)
        elif kind == "number" and not isinstance(value, bool):
            value = float(value)
        elif kind == "boolean" and isinstance(value, str):
            value = value.strip().lower() in {"true", "yes", "1"}
        elif kind == "string" and not isinstance(value, str):
            value = str(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"Argument {key!r} should be {kind}, got {value!r}") from exc
    if "enum" in prop and value not in prop["enum"]:
        raise ToolError(f"Argument {key!r} must be one of {prop['enum']}")
    return value
