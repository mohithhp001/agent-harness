from __future__ import annotations

import argparse
import json
import shlex
import sys

from . import Agent, Budget, ChatModel, Journal, Policy, Toolbox, command_check, workspace_tools


def confirm(tool, args) -> bool:
    print(f"\n{tool.name} wants to run with:\n{json.dumps(args, indent=2)[:1500]}")
    return input("Allow? [y/N] ").strip().lower() == "y"


def show(path: str) -> int:
    for e in Journal(path).events:
        if e["kind"] == "tool":
            print(f"  {e['outcome']:8}{e['name']}  {e['detail']}")
        elif e["kind"] == "check":
            print(f"  check   {'passed' if e['ok'] else 'failed'}")
        elif e["kind"] in ("start", "end"):
            print(f"{e['kind']}: {e.get('task') or e['status']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harness", description="Run an LLM agent inside one folder.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a task, or resume it if the journal already exists")
    r.add_argument("task")
    r.add_argument("--dir", default=".", help="the only folder the agent can touch")
    r.add_argument("--model", default="qwen3")
    r.add_argument("--base-url", help="OpenAI-compatible endpoint (default: local Ollama)")
    r.add_argument("--check", help='command that must pass before the work counts as done, such as "pytest -q"')
    r.add_argument("--journal", default="run.jsonl")
    r.add_argument("--steps", type=int, default=30)
    r.add_argument("--yes", action="store_true", help="allow file edits without asking")
    s = sub.add_parser("show", help="summarise a journal")
    s.add_argument("journal")
    args = p.parse_args(argv)
    if args.cmd == "show":
        return show(args.journal)

    check = shlex.split(args.check) if args.check else None
    agent = Agent(
        ChatModel(args.model, args.base_url),
        Toolbox(workspace_tools(args.dir, {"check": check} if check else None)),
        Policy(deny=["*:*.env", "*:.git/*"], allow=["run_command"] + (["write_file", "edit_file"] if args.yes else []),
               approver=confirm if sys.stdin.isatty() else None),
        Budget(steps=args.steps),
        command_check(check, args.dir) if check else None,
        Journal(args.journal),
    )
    result = agent.run(args.task)
    print(f"\n{result.status} after {result.steps} steps and {result.tokens} tokens\n{result.text}")
    return 0 if result.ok else 1
