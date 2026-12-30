"""Models: anything with a `complete(messages, tools)` method."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: Any


@dataclass
class Reply:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0

    def message(self) -> Message:
        m: Message = {"role": "assistant", "content": self.text}
        if self.calls:
            m["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                "name": c.name, "arguments": c.args if isinstance(c.args, str) else json.dumps(c.args)}} for c in self.calls]
        return m


class Model(Protocol):
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply: ...


class ChatModel:
    """Any OpenAI-compatible endpoint: Ollama, vLLM, LM Studio or a hosted service."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, timeout: float = 120, retries: int = 3):
        self.model = model
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY") or "none"
        self.timeout, self.retries = timeout, retries

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        data = self._post(body)
        m = data["choices"][0]["message"]
        calls = []
        for i, c in enumerate(m.get("tool_calls") or []):
            raw = c["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = raw  # the toolbox reports this back to the model
            calls.append(ToolCall(c.get("id") or f"call_{i}", c["function"]["name"], args))
        return Reply(m.get("content") or "", calls, (data.get("usage") or {}).get("total_tokens", 0))

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if attempt == self.retries or not (e.code == 429 or e.code >= 500):
                    raise RuntimeError(f"Model request failed ({e.code}): {e.read()[:300].decode(errors='replace')}") from e
            except urllib.error.URLError as e:
                if attempt == self.retries:
                    raise RuntimeError(f"Could not reach {self.url}: {e.reason}") from e
            time.sleep(0.5 * 2**attempt)
        raise AssertionError("unreachable")


class Scripted:
    """Replays fixed replies, so agent behaviour can be tested without a model."""

    def __init__(self, *steps: Reply | Callable[[list[Message]], Reply]):
        self.steps, self.seen = list(steps), []

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply:
        self.seen.append(json.loads(json.dumps(messages)))
        if not self.steps:
            raise RuntimeError("The script has no replies left")
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step
