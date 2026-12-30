"""Policy: code, not the model, decides what an agent may do."""

from __future__ import annotations

import posixpath
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any

from .tools import Tool


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""


Approver = Callable[[Tool, dict[str, Any]], bool]


@dataclass
class Policy:
    """Rules run in order: deny, allow, then the default for the tool's risk level.

    A rule is "tool" or "tool:pattern". The pattern is matched against every string argument,
    so "write_file:*.env" covers any attempt to write an env file.
    """

    deny: list[str] = field(default_factory=list)
    allow: list[str] = field(default_factory=list)
    ask: tuple[str, ...] = ("write", "execute")
    approver: Approver | None = None

    @staticmethod
    def _match(rule: str, tool: Tool, args: dict[str, Any], strict: bool) -> bool:
        name, _, pattern = rule.partition(":")
        if not fnmatchcase(tool.name, name):
            return False
        for value in (v for v in args.values() if isinstance(v, str)):
            tidy = posixpath.normpath(value)  # so ./.git/x and a/../.git/x are both .git/x
            if fnmatchcase(tidy, pattern) if strict else fnmatchcase(tidy.lower(), pattern.lower()):
                return True
        return not pattern

    def decide(self, tool: Tool, args: dict[str, Any]) -> Decision:
        for rule in self.deny:
            if self._match(rule, tool, args, strict=False):
                return Decision(False, f"Blocked by the rule {rule!r}. Find another way or stop.")
        if any(self._match(rule, tool, args, strict=True) for rule in self.allow):
            return Decision(True, "allowed by rule")
        if tool.risk not in self.ask:
            return Decision(True, f"{tool.risk} tools are allowed")
        if self.approver and self.approver(tool, args):
            return Decision(True, "approved by a person")
        return Decision(False, "This needs approval and was not approved.")
