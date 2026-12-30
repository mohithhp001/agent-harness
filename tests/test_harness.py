import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from harness import (
    Agent,
    Budget,
    ChatModel,
    Check,
    Journal,
    Policy,
    Reply,
    Scripted,
    Toolbox,
    ToolCall,
    ToolError,
    command_check,
    model_check,
    tool,
    workspace_tools,
)


def call(name, id="1", **args):
    return Reply(calls=[ToolCall(id, name, args)], tokens=10)


@tool("read")
def add(a: int, b: int = 1) -> int:
    """Add two numbers."""
    return a + b


def last(model):
    return model.seen[-1][-1]["content"]


def test_schema_comes_from_the_signature():
    assert add.parameters["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    assert add.parameters["required"] == ["a"] and add.description == "Add two numbers."


def test_runs_a_tool_and_finishes():
    model = Scripted(call("add", a=2, b=3), Reply("5"))
    r = Agent(model, Toolbox([add])).run("add")
    assert r.ok and r.text == "5" and r.steps == 2 and r.tokens == 10 and last(model) == "5"


@pytest.mark.parametrize("args,says", [({}, "Missing"), ({"a": "2"}, "integer"), ({"a": True}, "integer"), ({"a": 1, "c": 1}, "Unknown")])
def test_bad_arguments_go_back_to_the_model(args, says):
    model = Scripted(call("add", **args), Reply("ok"))
    Agent(model, Toolbox([add])).run("t")
    assert last(model).startswith("ERROR") and says in last(model)


def test_unknown_tool_and_unparsed_arguments():
    model = Scripted(Reply(calls=[ToolCall("1", "nope", {}), ToolCall("2", "add", "{broken")]), Reply("ok"))
    assert Agent(model, Toolbox([add])).run("t").ok
    assert "no tool called" in model.seen[-1][-2]["content"] and "JSON object" in last(model)


def test_tool_crash_does_not_end_the_run():
    @tool("read")
    def boom() -> str:
        raise ZeroDivisionError("x")

    model = Scripted(call("boom"), Reply("ok"))
    assert Agent(model, Toolbox([boom])).run("t").ok and "ZeroDivisionError" in last(model)


def test_policy_order(tmp_path):
    box = Toolbox(workspace_tools(tmp_path))
    write = box.tools["write_file"]
    assert not Policy().decide(write, {"path": "a"}).allowed
    assert Policy(approver=lambda t, a: True).decide(write, {"path": "a"}).allowed
    p = Policy(allow=["write_file"], deny=["write_file:*.env"], approver=lambda t, a: True)
    assert p.decide(write, {"path": "a.txt"}).allowed and not p.decide(write, {"path": "prod.env"}).allowed
    assert Policy().decide(box.tools["read_file"], {"path": "a"}).allowed


@pytest.mark.parametrize("path", [".git/config", "./.git/config", "src/../.git/config", ".GIT/config"])
def test_deny_rules_see_through_odd_paths(tmp_path, path):
    write = Toolbox(workspace_tools(tmp_path)).tools["write_file"]
    p = Policy(deny=["*:.git/*"], allow=["write_file"])
    assert not p.decide(write, {"path": path, "content": ""}).allowed


def test_allow_rules_do_not_stretch(tmp_path):
    write = Toolbox(workspace_tools(tmp_path)).tools["write_file"]
    p = Policy(allow=["write_file:src/*"])
    assert p.decide(write, {"path": "src/a.py"}).allowed and not p.decide(write, {"path": "src/../a.py"}).allowed


def test_denied_call_has_no_effect(tmp_path):
    model = Scripted(call("write_file", path="a", content="x"), Reply("ok"))
    Agent(model, Toolbox(workspace_tools(tmp_path))).run("t")
    assert not (tmp_path / "a").exists() and "not approved" in last(model)


def test_workspace_cannot_be_escaped(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "secret").write_text("s")
    (tmp_path / "in" / "link").symlink_to(tmp_path / "secret")
    tools = {t.name: t for t in workspace_tools(tmp_path / "in")}
    for path in ("../secret", str(tmp_path / "secret"), "link"):
        with pytest.raises(ToolError):
            tools["read_file"].run(path)
    with pytest.raises(ToolError):
        tools["list_files"].run("../*")


def test_edit_needs_exactly_one_match(tmp_path):
    (tmp_path / "f").write_text("a a b")
    edit = {t.name: t for t in workspace_tools(tmp_path)}["edit_file"]
    for old in ("a", "z", ""):
        with pytest.raises(ToolError):
            edit.run("f", old, "c")
    edit.run("f", "b", "c")
    assert (tmp_path / "f").read_text() == "a a c"


def test_checker_sends_work_back(tmp_path):
    model = Scripted(Reply("done"), call("write_file", path="ok", content=""), Reply("really done"))
    check = command_check([sys.executable, "-c", "open('ok')"], tmp_path)
    r = Agent(model, Toolbox(workspace_tools(tmp_path)), Policy(allow=["write_file"]), checker=check).run("t")
    assert r.ok and r.text == "really done"


def test_gives_up_when_never_verified():
    r = Agent(Scripted(*[Reply("done")] * 3), Toolbox([]), checker=lambda t, x: Check(False, "no")).run("t")
    assert r.status == "unverified" and not r.ok


@pytest.mark.parametrize("text,ok", [('{"ok": true}', True), ('{"ok": "true"}', False), ("Looks great!", False), ('{"ok": fal', False)])
def test_model_check_needs_a_clear_yes(text, ok):
    assert model_check(Scripted(Reply(text)), lambda: "e")("t", "r").ok is ok


@pytest.mark.parametrize("budget,status", [(Budget(steps=2), "steps"), (Budget(tokens=15), "tokens"), (Budget(seconds=0), "time"),
                                           (Budget(repeats=2), "stuck")])
def test_budgets(budget, status):
    n = iter(range(99))
    same = status == "stuck"
    model = Scripted(*[lambda m: call("add", a=0 if same else next(n))] * 10)
    assert Agent(model, Toolbox([add]), budget=budget).run("t").status == status


def test_long_output_keeps_both_ends():
    @tool("read")
    def big() -> str:
        return "A" + "x" * 500 + "Z"

    ok, out = Toolbox([big], max_output=100).run("big", {})
    assert ok and out[0] == "A" and out[-1] == "Z" and "402 characters left out" in out


def test_resume_after_a_crash(tmp_path):
    path = tmp_path / "run.jsonl"
    ran = []

    @tool("read")
    def once() -> str:
        ran.append(1)
        raise KeyboardInterrupt  # the process is killed mid-call

    with pytest.raises(KeyboardInterrupt):
        Agent(Scripted(call("once")), Toolbox([once]), journal=Journal(path)).run("t")
    with path.open("a") as f:
        f.write('{"t": 1, "kind": "mess')  # and part-way through a write

    model = Scripted(Reply("recovered"))
    r = Agent(model, Toolbox([once]), journal=Journal(path)).run("t")
    assert r.ok and r.steps == 2 and len(ran) == 1, "an interrupted call is reported, not repeated"
    assert "may or may not have happened" in last(model)
    assert Agent(Scripted(), Toolbox([]), journal=Journal(path)).run("t").text == "recovered", "a finished run is not redone"
    with pytest.raises(ValueError):
        Agent(Scripted(), Toolbox([]), journal=Journal(path)).run("other")


def test_chat_model_over_http():
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if len(got) == 1:
                self.send_response(503)
                self.end_headers()
                return
            body = json.dumps({"choices": [{"message": {"content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "add", "arguments": '{"a": 1}'}}]}}], "usage": {"total_tokens": 7}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    r = ChatModel("m", f"http://127.0.0.1:{s.server_port}/v1").complete([{"role": "user", "content": "x"}], [add.spec()])
    s.shutdown()
    assert len(got) == 2 and r.calls == [ToolCall("c1", "add", {"a": 1})] and r.tokens == 7
