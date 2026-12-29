"""Real SDK client against a fake HTTP server: request shape, streaming, history replay."""

import argparse
import json

import anthropic
import httpx2

from btagent import agent
from btagent.tools import Toolbox
from btagent.trials import TrialLog
from evals.run import load_tasks, run_one

from .test_agent import submission


def sse(block: dict, deltas: list[dict], stop: str) -> bytes:
    usage = {"input_tokens": 100, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
        "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage,
    }  # fmt: skip
    events = [{"type": "message_start", "message": message}]
    events += [{"type": "content_block_start", "index": 0, "content_block": block}]
    events += [{"type": "content_block_delta", "index": 0, "delta": d} for d in deltas]
    events += [
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 50}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def tool_call(name, arguments):
    block = {"type": "tool_use", "id": "toolu_1", "name": name, "input": {}}
    return sse(block, [{"type": "input_json_delta", "partial_json": json.dumps(arguments)}], "tool_use")


def fake_client(replies):
    seen, replies = [], iter(replies)

    def handler(request):
        seen.append((request, json.loads(request.content)))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=next(replies))

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return anthropic.Anthropic(api_key="test", http_client=http), seen


def test_agent_over_http(tmp_path, dataset):
    dataset.save(tmp_path / "w")
    toolbox = Toolbox(tmp_path / "w", dataset, TrialLog(":memory:"), "test")
    client, seen = fake_client([tool_call("read_file", {"path": "meta.json"}), tool_call(*submission())])
    outcome = agent.run("go", toolbox, agent.Trace(tmp_path / "t.jsonl"), client)
    assert outcome.status == "submitted"
    request, body = seen[1]
    assert request.headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert body["fallbacks"] == "default" and body["cache_control"] == {"type": "ephemeral"}
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][1]["content"][0]["input"] == {"path": "meta.json"}
    assert "synthetic" in body["messages"][2]["content"][0]["content"]
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert kinds == ["start", "response", "tool", "response", "tool", "end"]


def test_baseline_builds_and_is_graded(tmp_path, dataset):
    task = load_tasks("build_sma")[0]
    code = (task["dir"] / "reference.py").read_text()
    client, seen = fake_client([tool_call("submit_report", submission()[1] | {"strategy_code": code})])
    args = argparse.Namespace(baseline=True, model=agent.DEFAULT_MODEL, effort="medium", max_cost=0.5)
    row = run_one(task, 0, tmp_path, dataset, client, args)
    assert row["passed"], row
    assert [t["name"] for t in seen[0][1]["tools"]] == ["submit_report"]


def test_audit_workspace_never_contains_the_answers(tmp_path, dataset):
    task = load_tasks("bug_leakage")[0]
    client, _ = fake_client([tool_call(*submission())])
    args = argparse.Namespace(baseline=False, model=agent.DEFAULT_MODEL, effort="medium", max_cost=0.5)
    row = run_one(task, 0, tmp_path, dataset, client, args)
    files = {p.name for p in (tmp_path / "bug_leakage_01-0" / "workspace").iterdir()}
    assert files == {"prices.csv", "meta.json", "strategy.py"}
    assert not row["passed"]
