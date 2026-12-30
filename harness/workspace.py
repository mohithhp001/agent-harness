"""File and command tools confined to one folder."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .tools import Tool, ToolError, tool


def workspace_tools(root: str | Path, commands: dict[str, list[str]] | None = None, timeout: float = 60) -> list[Tool]:
    """`commands` names the only commands the agent can run, such as {"tests": ["pytest", "-q"]}."""
    base = Path(root).resolve()

    def inside(path: str) -> Path:
        if Path(path).is_absolute():
            raise ToolError("Use a path relative to the workspace")
        p = (base / path).resolve()  # follows symlinks, so a link cannot lead out
        if not p.is_relative_to(base):
            raise ToolError(f"{path} is outside the workspace")
        return p

    @tool("read")
    def list_files(pattern: str = "**/*") -> str:
        """List files in the workspace that match a glob pattern."""
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ToolError("The pattern must stay inside the workspace")
        found = sorted(str(p.relative_to(base)) for p in base.glob(pattern) if p.is_file())
        return "\n".join(found[:500]) or "No files match."

    @tool("read")
    def read_file(path: str) -> str:
        """Read a text file."""
        p = inside(path)
        if not p.is_file():
            raise ToolError(f"{path} does not exist")
        return p.read_text(encoding="utf-8", errors="replace")

    @tool("write")
    def write_file(path: str, content: str) -> str:
        """Create a file or replace all of its contents."""
        p = inside(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}"

    @tool("write")
    def edit_file(path: str, old: str, new: str) -> str:
        """Replace one exact piece of text in a file. It must appear exactly once."""
        p = inside(path)
        text = read_file.run(path)
        if not old or (n := text.count(old)) != 1:
            raise ToolError(f"The old text appears {n if old else 0} times in {path}. It must appear once.")
        p.write_text(text.replace(old, new), encoding="utf-8")
        return f"Edited {path}"

    tools = [list_files, read_file, write_file, edit_file]
    if commands:
        @tool("execute")
        def run_command(name: str) -> str:
            """Run one of the named commands."""
            if name not in commands:
                raise ToolError(f"Unknown command. Available: {', '.join(commands)}")
            try:
                p = subprocess.run(commands[name], cwd=base, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise ToolError(f"{name} did not finish in {timeout:g} seconds") from None
            return f"exit code {p.returncode}\n{p.stdout}{p.stderr}"

        tools.append(run_command)
    return tools
