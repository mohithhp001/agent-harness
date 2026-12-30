"""Tools: plain Python functions with a schema derived from their signature."""

from __future__ import annotations

import inspect
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
RISKS = ("read", "write", "execute")


class ToolError(Exception):
    """Raise from a tool to send the model a message it can act on."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: str
    run: Callable[..., Any]

    def spec(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


def _json_type(annotation: Any) -> str:
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        annotation = next(a for a in typing.get_args(annotation) if a is not type(None))
    base = typing.get_origin(annotation) or annotation
    if base not in JSON_TYPES:
        raise TypeError(f"Unsupported parameter type: {annotation!r}")
    return JSON_TYPES[base]


def tool(risk: str = "read", name: str | None = None) -> Callable[[Callable[..., Any]], Tool]:
    """Turn a typed function into a Tool. Its docstring is what the model reads."""
    if risk not in RISKS:
        raise ValueError(f"risk must be one of {RISKS}")

    def wrap(fn: Callable[..., Any]) -> Tool:
        hints = typing.get_type_hints(fn)
        params = inspect.signature(fn).parameters
        return Tool(name or fn.__name__, inspect.getdoc(fn) or fn.__name__, {
            "type": "object",
            "properties": {p: {"type": _json_type(hints[p])} for p in params},
            "required": [p for p, v in params.items() if v.default is inspect.Parameter.empty],
            "additionalProperties": False,
        }, risk, fn)

    return wrap


class Toolbox:
    def __init__(self, tools: list[Tool], max_output: int = 8000):
        self.tools = {t.name: t for t in tools}
        if len(self.tools) != len(tools):
            raise ValueError("Tool names must be unique")
        self.max_output = max_output

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self.tools.values()]

    def problem(self, name: str, args: Any) -> str | None:
        """Check a call against the schema before it reaches the policy or the function."""
        if name not in self.tools:
            return f"There is no tool called {name!r}. Available: {', '.join(self.tools)}."
        if not isinstance(args, dict):
            return "Arguments must be a JSON object."
        schema = self.tools[name].parameters
        if missing := [p for p in schema["required"] if p not in args]:
            return f"Missing arguments: {', '.join(missing)}."
        for key, value in args.items():
            if key not in schema["properties"]:
                return f"Unknown argument {key!r}."
            want = schema["properties"][key]["type"]
            kind = next(t for t, j in JSON_TYPES.items() if j == want)
            ok = isinstance(value, (int, float) if kind is float else kind) and (kind is bool or not isinstance(value, bool))
            if not ok:
                return f"Argument {key!r} must be a JSON {want}."
        return None

    def run(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        try:
            out = str(self.tools[name].run(**args))
        except ToolError as e:
            return False, str(e)
        except Exception as e:  # a tool bug must not end the run
            return False, f"{type(e).__name__}: {e}"
        if len(out) > self.max_output:
            half = self.max_output // 2
            out = f"{out[:half]}\n[{len(out) - self.max_output} characters left out]\n{out[-half:]}"
        return True, out
