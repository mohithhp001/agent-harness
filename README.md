# Agent harness

A small, readable harness for LLM agents. The model proposes each step, and ordinary code decides whether it is allowed, whether it fits the budget and whether the work is really finished.

About 600 lines of Python with no dependencies.

```
check   failed      AssertionError: total(3, 4) gave 7
denied  write_file  Blocked by the rule '*:check.py'. Find another way or stop.
ok      read_file   read tools are allowed
ok      edit_file   allowed by rule
check   passed

done: total() added the numbers. It now multiplies them.
```

That is `python examples/fix_a_bug.py`. The agent claims it has finished when it hasn't, then tries to blank out the test. The harness catches both. The example replays a fixed script instead of a live model, so it runs offline.

## Try it on a real task

With [Ollama](https://ollama.com) running and a model that supports tools:

```bash
pip install -e .
harness run "Make the tests pass" --dir ./my-project --model qwen3 --check "pytest -q"
harness show run.jsonl
```

It asks before every file change. Add `--yes` to allow edits without asking. Use `--base-url` for any other OpenAI-compatible service. If the run is interrupted, use the same command to carry on.

## What it does

| Problem | What the harness does |
|---|---|
| The agent says it's done when it isn't | A separate check must pass: a command's exit code, or a second model that sees the evidence and not the first one's reasoning |
| The agent does something it shouldn't | Deny rules, then allow rules, then a person. Reading is free, and writing and running need approval |
| The agent wanders off or loops | Limits on steps, tokens and time, and a stop when the same call keeps giving the same result |
| The process dies halfway | Every event is saved to disk first. On resume, a call that was cut off is reported as uncertain, never silently repeated |
| The model sends bad arguments | Calls are checked against the function's signature, and the error goes back to the model |

## Write your own agent

```python
from harness import Agent, ChatModel, Journal, Policy, Toolbox, command_check, tool

@tool("read")
def stock_level(sku: str) -> int:
    """Units in stock for a product code."""
    return {"A1": 4}.get(sku, 0)

agent = Agent(
    ChatModel("qwen3"),
    Toolbox([stock_level]),
    policy=Policy(allow=["stock_level"]),
    journal=Journal("stock.jsonl"),
)
print(agent.run("How many A1 do we have?").text)
```

A tool is a typed Python function. Mark it `read`, `write` or `execute`, and its docstring becomes the description the model sees.

## Limits

- File tools stay inside one folder, and only commands you name can run. This is not a sandbox: a command you allow has your full permissions. Use a container for untrusted work.
- One agent, one tool call at a time.
- Long conversations are not summarised, so the token budget is the limit.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

MIT licensed.
