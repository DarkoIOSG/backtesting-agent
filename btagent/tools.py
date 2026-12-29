"""The agent's tools, bound to one workspace. Inputs are validated before anything runs."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import backtest, engine, sandbox
from .data import Dataset
from .trials import TrialLog

MAX_FILE = 60_000


class ToolError(Exception):
    """Reported back to the model as a failed call."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadFile(Strict):
    path: str = Field(description="Path relative to the workspace")


class WriteFile(Strict):
    path: str = Field(description="Path relative to the workspace")
    content: str = Field(description="Full file content")


class RunPython(Strict):
    code: str = Field(description="A complete Python script; print what you want to see")


class RunBacktest(Strict):
    path: str = Field(description="Strategy file that defines target_weights(data)")
    cost_bps: float | None = Field(
        default=None, ge=0, description="Cost per side in basis points. Omit to use the default."
    )
    note: str = Field(description="What this trial tests, in one short line")


class BugType(StrEnum):
    lookahead = "lookahead"
    leakage = "leakage"
    survivorship = "survivorship"
    missing_costs = "missing_costs"
    execution = "execution"
    leverage = "leverage"
    metric_error = "metric_error"
    other = "other"


class Bug(Strict):
    type: BugType = Field(
        description=(
            "lookahead: a decision uses a price or value from a later bar, or earns the return of the bar it "
            "was computed from. leakage: a parameter, scaler or model is fitted on data that includes the future. "
            "survivorship: the universe is chosen using who survived. missing_costs: costs are absent or far "
            "below the stated ones."
        )
    )
    line: int | None = Field(description="1-based line in the audited file, or null")
    explanation: str


class SubmitReport(Strict):
    verdict: Literal["valid", "invalid", "needs_clarification"]
    summary: str = Field(description="What was tested and what it shows, for a portfolio manager")
    bugs: list[Bug] = Field(description="Only defects that make the result untrustworthy; empty if none")
    assumptions: list[str] = Field(description="Choices you made that the request did not specify")
    questions: list[str] = Field(description="What you need to know; empty unless needs_clarification")
    trial_id: int | None = Field(description="The run_backtest trial your conclusion rests on, or null")


TOOLS: dict[str, tuple[type[Strict], str]] = {
    "read_file": (ReadFile, "Read a text file from the workspace. Lines are numbered."),
    "write_file": (WriteFile, "Create or replace a text file in the workspace."),
    "run_python": (
        RunPython,
        "Run a Python script in the workspace, in a sandbox with numpy and pandas, no network and a 60 second "
        "limit. Each call is a new process. Use it to inspect data or to test a suspicion about existing code.",
    ),
    "run_backtest": (
        RunBacktest,
        "Backtest a strategy file with trusted accounting: next-open fills, costs on turnover, a gross exposure "
        "limit and an automatic look-ahead check. Every call is recorded as a trial and lowers the deflated Sharpe "
        "of all results on this dataset, so do not use it to hunt for better parameters.",
    ),
    "submit_report": (SubmitReport, "Finish the job. Call it exactly once, on its own, when you are done."),
}


def definitions(names: list[str] | None = None) -> list[dict]:
    return [
        {
            "name": name,
            "description": description,
            "input_schema": model.model_json_schema(),
            "eager_input_streaming": True,
        }
        for name, (model, description) in TOOLS.items()
        if names is None or name in names
    ]


class Toolbox:
    def __init__(
        self,
        workspace: Path,
        data: Dataset,
        log: TrialLog,
        run_id: str,
        default_cost_bps: float = 10.0,
        max_leverage: float = 1.0,
    ):
        self.workspace = workspace.resolve()
        self.data = data
        self.log = log
        self.run_id = run_id
        self.default_cost_bps = default_cost_bps
        self.max_leverage = max_leverage
        self.backtests: dict[int, tuple[str, backtest.Backtest]] = {}
        self.python_runs = 0
        self.report: SubmitReport | None = None

    def call(self, name: str, raw_input: object) -> str:
        if name not in TOOLS:
            raise ToolError(f"unknown tool {name!r}")
        try:
            args = TOOLS[name][0].model_validate(raw_input)
        except ValidationError as error:
            raise ToolError(f"invalid input: {error}") from None
        return getattr(self, f"_{name}")(args)

    def _path(self, relative: str) -> Path:
        # resolve() follows links, so sandboxed code cannot plant one that leads us outside.
        path = (self.workspace / relative).resolve()
        if not path.is_relative_to(self.workspace):
            raise ToolError("path is outside the workspace")
        return path

    def _text(self, relative: str) -> str:
        path = self._path(relative)
        if not path.is_file():
            raise ToolError(f"no such file: {relative}")
        if path.stat().st_size > MAX_FILE:
            raise ToolError(f"{relative} is over {MAX_FILE} bytes; inspect it with run_python")
        try:
            return path.read_text()
        except UnicodeDecodeError:
            raise ToolError(f"{relative} is not a text file") from None

    def _read_file(self, args: ReadFile) -> str:
        lines = self._text(args.path).splitlines()
        return "\n".join(f"{i:4d}  {line}" for i, line in enumerate(lines, 1)) or "(empty file)"

    def _write_file(self, args: WriteFile) -> str:
        path = self._path(args.path)
        if path == self.workspace or path.is_dir():
            raise ToolError("path is a directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content)
        return f"wrote {args.path}"

    def _run_python(self, args: RunPython) -> str:
        self.python_runs += 1
        script = self._path("_scratch.py")
        script.write_text(args.code)
        try:
            result = sandbox.run_python(script, self.workspace)
        finally:
            script.unlink(missing_ok=True)
        status = "timed out" if result.timed_out else f"exit code {result.code}"
        return f"[{status}]\n{result.output}"

    def _run_backtest(self, args: RunBacktest) -> str:
        code = self._text(args.path)
        cost = self.default_cost_bps if args.cost_bps is None else args.cost_bps
        try:
            result = backtest.run(code, self.data, cost, self.max_leverage)
        except backtest.StrategyError as error:
            raise ToolError(str(error)) from None
        trial = self.log.add(
            self.data.name, self.run_id, result.code_hash, code, cost, result.metrics["sharpe"],
            {"metrics": result.metrics, "lookahead": result.lookahead}, args.note,
        )  # fmt: skip
        self.backtests[trial] = (code, result)
        return json.dumps({"trial_id": trial, **self.describe(trial)}, indent=1)

    def describe(self, trial: int) -> dict:
        """Current statistics for a trial. The deflated Sharpe moves as trials pile up."""
        _, result = self.backtests[trial]
        sharpes = self.log.sharpes(self.data.name)
        return {
            "cost_bps": result.cost_bps,
            "metrics": result.metrics,
            "sharpe_at_cost_multiple": result.sharpe_by_cost,
            "trials_on_this_dataset": len(sharpes),
            "deflated_sharpe_probability": engine.deflated_sharpe(
                result.net, sharpes, self.data.periods_per_year
            ),
            "lookahead_check": result.lookahead,
        }

    def _submit_report(self, args: SubmitReport) -> str:
        if args.trial_id is not None and args.trial_id not in self.backtests:
            raise ToolError(f"trial {args.trial_id} was not run in this session")
        if args.verdict == "valid" and args.trial_id is not None:
            if not self.backtests[args.trial_id][1].lookahead["passed"]:
                raise ToolError("that trial failed the look-ahead check, so it cannot be reported as valid")
        if args.verdict == "invalid" and not args.bugs:
            raise ToolError("an invalid verdict needs at least one bug")
        if args.verdict == "valid" and args.bugs:
            raise ToolError("a valid verdict cannot list bugs; put minor remarks in the summary")
        if args.verdict == "needs_clarification" and not args.questions:
            raise ToolError("needs_clarification needs at least one question")
        self.report = args
        return "report received"
