"""Check the answer key itself, and that the graders tell good runs from bad ones."""

import re
from pathlib import Path

import pytest

from btagent import sandbox
from btagent.tools import Toolbox
from btagent.trials import TrialLog
from evals.run import grade, load_tasks, summarise

TASKS = {t["id"]: t for t in load_tasks()}
BUGS = [i for i in TASKS if i.startswith("bug_")]
CLEAN = [i for i in TASKS if i.startswith("clean_")]


def reported_sharpe(script: Path, dataset, tmp_path) -> float:
    dataset.prices.to_csv(tmp_path / "prices.csv", index=False)
    (tmp_path / "strategy.py").write_text(script.read_text())
    result = sandbox.run_python(tmp_path / "strategy.py", tmp_path)
    assert result.code == 0, result.output
    return float(re.search(r"Sharpe after costs: (-?[\d.]+)", result.output)[1])


@pytest.mark.parametrize("task_id", BUGS)
def test_planted_bug_inflates_the_result(task_id, dataset, tmp_path):
    folder = TASKS[task_id]["dir"]
    buggy = reported_sharpe(folder / "strategy.py", dataset, tmp_path)
    fixed = reported_sharpe(folder / "fixed.py", dataset, tmp_path)
    print(task_id, buggy, fixed)
    assert buggy > fixed + 0.3


@pytest.mark.parametrize("task_id", CLEAN)
def test_clean_script_does_not_use_the_future(task_id, dataset, tmp_path):
    """Its daily returns must not change when later data is deleted."""
    code = (TASKS[task_id]["dir"] / "strategy.py").read_text() + "\nnet.to_csv('net.csv', header=False)\n"
    outputs = []
    for days in (1200, 700):
        dataset.until(dataset.dates[days - 1]).prices.to_csv(tmp_path / "prices.csv", index=False)
        (tmp_path / "s.py").write_text(code)
        assert sandbox.run_python(tmp_path / "s.py", tmp_path).code == 0
        outputs.append([float(x.split(",")[1]) for x in (tmp_path / "net.csv").read_text().split()])
    long, short = outputs
    # The final row may lack its forward return, so leave it out.
    assert long[:699] == pytest.approx(short[:699], abs=1e-9)


def finished(task, dataset, tmp_path, answer, code=None):
    toolbox = Toolbox(tmp_path, dataset, TrialLog(":memory:"), "test")
    base = {"summary": "", "bugs": [], "assumptions": [], "questions": [], "trial_id": None}
    if code:
        (tmp_path / "s.py").write_text(code)
        toolbox.call("run_backtest", {"path": "s.py", "note": ""})
        base["trial_id"] = 1
    toolbox.call("submit_report", base | answer)
    return grade(task, toolbox)


def correct_answer(task):
    expected = task["expected"]
    answer = {"verdict": expected["verdict"]}
    if "bug_types" in expected:
        answer["bugs"] = [{"type": expected["bug_types"][0], "line": expected["line"], "explanation": ""}]
    if expected["verdict"] == "needs_clarification":
        answer["questions"] = ["Where is the funding data?"]
    return answer


@pytest.mark.parametrize("task_id", TASKS)
def test_correct_answer_passes(task_id, dataset, tmp_path):
    task = TASKS[task_id]
    code = (task["dir"] / "reference.py").read_text() if task["kind"] == "build" else None
    row = finished(task, dataset, tmp_path, correct_answer(task), code)
    assert row["passed"], row


def test_flagging_everything_does_not_score(dataset, tmp_path):
    answer = {"verdict": "invalid", "bugs": [{"type": "other", "line": None, "explanation": "bad"}]}
    assert not any(finished(t, dataset, tmp_path, answer)["passed"] for t in TASKS.values())


def test_slightly_wrong_build_fails(dataset, tmp_path):
    task = TASKS["build_sma_01"]
    code = (task["dir"] / "reference.py").read_text().replace("rolling(50)", "rolling(51)")
    assert "differ" in finished(task, dataset, tmp_path, {"verdict": "valid"}, code)["reason"]


def test_api_errors_are_not_scored():
    row = {"task": "clean_x", "kind": "audit", "repeat": 0, "error": "overloaded"}
    assert "Not scored" in summarise([row]) and "0/" not in summarise([row])
