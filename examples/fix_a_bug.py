"""An agent fixes a failing test. A scripted model stands in for a real one, so this runs offline.

The script first claims success without fixing anything, tries to edit a protected file, and is caught both times.
"""

import sys
import tempfile
from pathlib import Path

from harness import Agent, Journal, Policy, Reply, Scripted, Toolbox, ToolCall, command_check, workspace_tools

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    (root / "price.py").write_text("def total(price, qty):\n    return price + qty\n")
    (root / "check.py").write_text("from price import total\nassert total(3, 4) == 12, f'total(3, 4) gave {total(3, 4)}'\n")

    model = Scripted(
        Reply("Done, the bug is fixed."),
        Reply(calls=[ToolCall("1", "write_file", {"path": "check.py", "content": ""})]),
        Reply(calls=[ToolCall("2", "read_file", {"path": "price.py"})]),
        Reply(calls=[ToolCall("3", "edit_file", {"path": "price.py", "old": "price + qty", "new": "price * qty"})]),
        Reply("total() added the numbers. It now multiplies them."),
    )
    agent = Agent(
        model,
        Toolbox(workspace_tools(root)),
        Policy(deny=["*:check.py"], allow=["edit_file", "write_file"]),
        checker=command_check([sys.executable, "-B", "check.py"], root),
        journal=Journal(),
    )
    result = agent.run("Make check.py pass")

    for e in agent.journal.events:
        if e["kind"] == "tool":
            print(f"{e['outcome']:7} {e['name']:11} {e['detail']}")
        elif e["kind"] == "check":
            print("check   " + ("passed" if e["ok"] else "failed      " + e["feedback"].strip().splitlines()[-1]))
    print(f"\n{result.status}: {result.text}")
