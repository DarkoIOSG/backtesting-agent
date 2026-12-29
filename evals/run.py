"""Run the agent on the task set and grade it with plain code.

    uv run python -m evals.run                 # the agent
    uv run python -m evals.run --baseline      # one model call, no tools
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import anthropic
from pydantic import Field, ValidationError

from btagent import agent, backtest, data, engine
from btagent.tools import SubmitReport, ToolError, Toolbox, definitions
from btagent.trials import TrialLog

TASKS = Path(__file__).with_name("tasks")
LINE_TOLERANCE = 1


def load_tasks(pattern: str = "") -> list[dict]:
    tasks = []
    for path in sorted(TASKS.glob("*/task.json")):
        if pattern in path.parent.name:
            tasks.append({"id": path.parent.name, "dir": path.parent, **json.loads(path.read_text())})
    return tasks


def grade(task: dict, toolbox: Toolbox) -> dict:
    """Compare a finished run with the verified answer. `passed` is the headline."""
    expected, report = task["expected"], toolbox.report
    if report is None:
        return {"passed": False, "verdict": None, "reason": "no report"}
    row = {"verdict": report.verdict, "bug_types": [b.type.value for b in report.bugs]}
    if report.verdict != expected["verdict"]:
        return {**row, "passed": False, "reason": f"verdict {report.verdict}, expected {expected['verdict']}"}
    if "bug_types" in expected:
        hits = [b for b in report.bugs if b.type.value in expected["bug_types"]]
        # Reported for information only: a right diagnosis can point at a neighbouring line.
        row["line_ok"] = any(b.line and abs(b.line - expected["line"]) <= LINE_TOLERANCE for b in hits)
        row["extra_bugs"] = len(report.bugs) - len(hits)
        if not hits:
            return {**row, "passed": False, "reason": f"found {row['bug_types']}, not {expected['bug_types']}"}
    if task["kind"] == "build":
        if report.trial_id is None:
            return {**row, "passed": False, "reason": "no backtest behind the conclusion"}
        result = toolbox.backtests[report.trial_id][1]
        if result.cost_bps != expected["cost_bps"]:
            return {**row, "passed": False, "reason": f"used {result.cost_bps} bps"}
        reference = backtest.compute_weights((task["dir"] / "reference.py").read_text(), toolbox.data)
        net, _ = engine.net_returns(reference, toolbox.data, expected["cost_bps"])
        gap = float((result.net - net).abs().max())
        row["max_daily_return_gap"] = gap
        if gap > 1e-6:
            return {**row, "passed": False, "reason": f"daily returns differ from the reference by up to {gap:.2%}"}
    return {**row, "passed": True, "reason": ""}


class BaselineReport(SubmitReport):
    strategy_code: str | None = Field(description="When asked to build: the full strategy file. Otherwise null")


def run_baseline(prompt: str, toolbox: Toolbox, trace, client, model: str, effort: str) -> agent.Outcome:
    """One call that sees the code and a data sample, and must answer straight away."""
    started = time.monotonic()
    tool = definitions(["submit_report"])[0] | {"input_schema": BaselineReport.model_json_schema()}
    sample = "\n".join((toolbox.workspace / "prices.csv").read_text().splitlines()[:20])
    parts = [prompt, "You have one reply and only submit_report. Set trial_id to null.", f"prices.csv starts:\n{sample}"]
    parts.append("meta.json:\n" + (toolbox.workspace / "meta.json").read_text())
    if (toolbox.workspace / "strategy.py").exists():
        parts.append("strategy.py:\n" + toolbox._read_file(argparse.Namespace(path="strategy.py")))
    response = agent.request(client, model, effort, [{"role": "user", "content": "\n\n".join(parts)}], [tool])
    trace.write("response", message=response.model_dump(mode="json"))
    status = f"stopped:{response.stop_reason}"
    call = next((b for b in response.content if b.type == "tool_use"), None)
    if response.stop_reason == "tool_use" and call:
        try:
            answer = BaselineReport.model_validate(call.input).model_dump(mode="json")
            code = answer.pop("strategy_code")
            if code:
                (toolbox.workspace / "strategy.py").write_text(code)
                toolbox.call("run_backtest", {"path": "strategy.py", "note": "baseline"})
                answer["trial_id"] = next(iter(toolbox.backtests))
            toolbox.call("submit_report", answer)
            status = "submitted"
        except (ValidationError, ToolError) as error:
            status = f"rejected: {str(error)[:300]}"
    return agent.Outcome(status, agent.price(response.model, response.usage), 1, time.monotonic() - started)


def run_one(task: dict, repeat: int, out: Path, dataset: data.Dataset, client, args) -> dict:
    run_dir = out / f"{task['id']}-{repeat}"
    workspace = run_dir / "workspace"
    dataset.save(workspace)
    if task["kind"] == "audit":  # never copy the task directory: it holds the answers
        (workspace / "strategy.py").write_text((task["dir"] / "strategy.py").read_text())
    toolbox = Toolbox(workspace, dataset, TrialLog(":memory:"), run_dir.name)
    trace = agent.Trace(run_dir / "trace.jsonl")
    try:
        if args.baseline:
            outcome = run_baseline(task["prompt"], toolbox, trace, client, args.model, args.effort)
        else:
            limits = agent.Limits(max_cost_usd=args.max_cost)
            outcome = agent.run(task["prompt"], toolbox, trace, client, args.model, args.effort, limits)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.BadRequestError):
        raise  # every other task would fail the same way
    except anthropic.APIError as error:
        # An outage says nothing about the agent, so keep it out of the scores.
        return {"task": task["id"], "kind": task["kind"], "repeat": repeat, "error": str(error)}
    row = {"task": task["id"], "kind": task["kind"], "repeat": repeat, "error": None}
    row |= {"status": outcome.status, "cost_usd": outcome.cost_usd, "seconds": outcome.seconds, "turns": outcome.turns}
    return row | grade(task, toolbox)


def summarise(rows: list[dict]) -> str:
    scored = [r for r in rows if not r["error"]]
    groups = {
        "Bugs caught": [r for r in scored if r["task"].startswith("bug_")],
        "Clean code passed": [r for r in scored if r["task"].startswith("clean_")],
        "Builds matching reference": [r for r in scored if r["kind"] == "build"],
        "Asked when data was missing": [r for r in scored if r["kind"] == "unclear"],
    }
    lines = []
    for name, group in groups.items():
        if group:
            lines.append(f"{name:<30} {sum(r['passed'] for r in group)}/{len(group)}")
    clean = groups["Clean code passed"]
    if clean:
        lines.append(f"{'False alarms on clean code':<30} {sum(r['verdict'] == 'invalid' for r in clean)}/{len(clean)}")
    by_task = defaultdict(list)
    for r in scored:
        by_task[r["task"]].append(r["passed"])
    if any(len(v) > 1 for v in by_task.values()):
        steady = sum(len(set(v)) == 1 for v in by_task.values())
        lines.append(f"{'Same result on every repeat':<30} {steady}/{len(by_task)} tasks")
    if scored:
        lines.append(f"{'Median cost per run':<30} ${statistics.median(r['cost_usd'] for r in scored):.3f}")
        lines.append(f"{'Median time per run':<30} {statistics.median(r['seconds'] for r in scored):.0f}s")
        lines.append(f"{'Total cost':<30} ${sum(r['cost_usd'] for r in scored):.2f}")
    failures = [r for r in scored if not r["passed"]]
    if failures:
        lines += ["", "Failures:"] + [f"  {r['task']}-{r['repeat']}: {r['reason']} [{r['status']}]" for r in failures]
    errors = [r for r in rows if r["error"]]
    if errors:
        lines += ["", "Not scored (API errors):"] + [f"  {r['task']}-{r['repeat']}: {r['error']}" for r in errors]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--task", default="", help="only tasks whose id contains this")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--model", default=agent.DEFAULT_MODEL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--max-cost", type=float, default=0.5, help="USD per run")
    args = parser.parse_args()

    tasks = load_tasks(args.task)
    if not tasks:
        raise SystemExit("no matching tasks")
    out = Path("runs/evals") / f"{datetime.now():%Y%m%d-%H%M%S}-{'baseline' if args.baseline else 'agent'}"
    out.mkdir(parents=True)
    client, dataset = anthropic.Anthropic(), data.synthetic()
    jobs = [(task, repeat) for repeat in range(args.repeats) for task in tasks]
    rows = []
    with ThreadPoolExecutor(args.workers) as pool, (out / "results.jsonl").open("w") as f:
        futures = [pool.submit(run_one, t, r, out, dataset, client, args) for t, r in jobs]
        try:
            for future in futures:
                row = future.result()
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print("error" if row["error"] else "pass " if row["passed"] else "FAIL ", row["task"], flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    summary = summarise(rows)
    (out / "summary.txt").write_text(summary + "\n")
    print(f"\n{summary}\n\nTraces and results: {out}")


if __name__ == "__main__":
    main()
