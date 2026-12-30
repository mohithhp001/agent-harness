"""Journal: an append-only record of a run. It is both the audit trail and the resume point."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class Journal:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        if self.path and self.path.exists():
            self.events = list(self._read(self.path))

    @staticmethod
    def _read(path: Path) -> Iterator[dict[str, Any]]:
        lines = path.read_text(encoding="utf-8").splitlines()
        for n, line in enumerate(lines):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if n == len(lines) - 1:  # the process died part-way through its last write
                    path.write_text("".join(f"{x}\n" for x in lines[:n]), encoding="utf-8")
                    return
                raise

    def add(self, kind: str, **data: Any) -> None:
        event = {"t": round(time.time(), 3), "kind": kind, **data}
        self.events.append(event)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def messages(self) -> list[dict[str, Any]]:
        """Rebuild the conversation, closing any tool call that never got a result."""
        out: list[dict[str, Any]] = []
        waiting: list[str] = []

        def close() -> None:
            for call in waiting:
                out.append({"role": "tool", "tool_call_id": call, "content":
                            "ERROR: The run stopped before this finished. It may or may not have happened. Check first."})
            waiting.clear()

        for e in self.events:
            if e["kind"] != "message":
                continue
            m = e["message"]
            if m["role"] == "tool":
                waiting.remove(m["tool_call_id"])
            else:
                close()
            out.append(m)
            waiting.extend(c["id"] for c in m.get("tool_calls", []))
        close()
        return out

    def total(self, field: str) -> int:
        return sum(e.get(field, 0) for e in self.events)
