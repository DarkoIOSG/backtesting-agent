"""The loop and tools, driven by a scripted model instead of the API."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from btagent import agent, report
from btagent.tools import TOOLS, Toolbox, ToolError
from btagent.trials import TrialLog

from .test_backtest import LEAKY, TREND


class Block(SimpleNamespace):
    pass


class ScriptedClient:
    """Replays turns. A turn is a list of (tool, input) calls, or a stop reason."""

    def __init__(self, turns, tokens=1000):
        self.turns, self.tokens, self.requests = list(turns), tokens, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    @contextmanager
    def stream(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        turn = self.turns.pop(0)
        calls = turn if isinstance(turn, list) else []
        content = [Block(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(calls)]
        usage = SimpleNamespace(
            input_tokens=self.tokens, output_tokens=self.tokens,
            cache_creation_input_tokens=0, cache_read_input_tokens=None,
        )  # fmt: skip
        message = SimpleNamespace(
            content=content, model="claude-opus-5-6", usage=usage,
            stop_reason="tool_use" if calls else turn, model_dump=lambda mode: {},
        )  # fmt: skip
        yield SimpleNamespace(get_final_message=lambda: message)


def submission(**changes):
    base = {"verdict": "valid", "summary": "ok", "bugs": [], "assumptions": [], "questions": [], "trial_id": None}
    return ("submit_report", base | changes)


@pytest.fixture
def toolbox(tmp_path, dataset):
    dataset.save(tmp_path / "workspace")
    return Toolbox(tmp_path / "workspace", dataset, TrialLog(":memory:"), "test")


def drive(toolbox, turns, tmp_path, tokens=1000, **limits):
    client = ScriptedClient(turns, tokens)
    outcome = agent.run("go", toolbox, agent.Trace(tmp_path / "t.jsonl"), client, limits=agent.Limits(**limits))
    return outcome, client


def test_build_run_and_report(toolbox, tmp_path):
    turns = [
        [("write_file", {"path": "s.py", "content": TREND})],
        [("run_backtest", {"path": "s.py", "note": "trend"})],
        [submission(trial_id=1)],
    ]
    outcome, client = drive(toolbox, turns, tmp_path)
    assert (outcome.status, outcome.turns) == ("submitted", 3)
    assert outcome.cost_usd == pytest.approx(3 * (1000 * 4 + 1000 * 20) / 1e6)
    # History is append-only.
    for earlier, later in zip(client.requests, client.requests[1:]):
        assert later["messages"][: len(earlier["messages"])] == earlier["messages"]
    result = json.loads(client.requests[2]["messages"][-1]["content"][0]["content"])
    assert result["trial_id"] == 1 and result["lookahead_check"]["passed"]
    text = report.render("go", toolbox, outcome, None, 0)
    assert f"{result['metrics']['sharpe']:.2f}" in text and "passed (6 cuts)" in text


def test_bad_calls_are_returned_not_raised(toolbox, tmp_path):
    turns = [
        [("read_file", {"path": "../../etc/passwd"}), ("nope", {}), ("write_file", {"path": "x"})],
        [submission()],
    ]
    _, client = drive(toolbox, turns, tmp_path)
    results = client.requests[1]["messages"][-1]["content"]
    assert [r["is_error"] for r in results] == [True] * 3


def test_limits_and_stops(toolbox, tmp_path):
    look = [("read_file", {"path": "meta.json"})]
    assert drive(toolbox, [look] * 9, tmp_path, max_turns=2)[0].status == "max_turns"
    outcome, _ = drive(toolbox, [look] * 9, tmp_path, tokens=30_000, max_cost_usd=1)
    assert (outcome.status, outcome.turns) == ("budget", 2)
    assert drive(toolbox, ["end_turn", "end_turn"], tmp_path)[0].status == "no_report"
    assert drive(toolbox, ["refusal"], tmp_path)[0].status == "stopped:refusal"


def test_guards_on_the_report(toolbox):
    (toolbox.workspace / "s.py").write_text(LEAKY["one-bar peek"])
    toolbox.call("run_backtest", {"path": "s.py", "note": "peek"})
    for changes, message in (
        ({"trial_id": 1}, "look-ahead"),
        ({"trial_id": 99}, "not run in this session"),
        ({"verdict": "invalid"}, "at least one bug"),
        ({"verdict": "needs_clarification"}, "at least one question"),
    ):
        with pytest.raises(ToolError, match=message):
            toolbox.call(*submission(**changes))
    assert toolbox.report is None


def test_symlink_planted_by_sandboxed_code_is_not_followed(toolbox):
    toolbox.call("run_python", {"code": "import os; os.symlink('/etc/hosts', 'innocent.txt')"})
    for name, args in (("read_file", {}), ("write_file", {"content": "x"})):
        with pytest.raises(ToolError, match="outside"):
            toolbox.call(name, {"path": "innocent.txt", **args})


def test_repeating_a_backtest_is_not_a_new_trial(toolbox):
    (toolbox.workspace / "s.py").write_text(TREND)
    for _ in range(2):
        toolbox.call("run_backtest", {"path": "s.py", "note": "same"})
    assert len(toolbox.log.sharpes("synthetic")) == 1


def test_every_tool_has_a_handler():
    assert all(hasattr(Toolbox, f"_{name}") for name in TOOLS)
