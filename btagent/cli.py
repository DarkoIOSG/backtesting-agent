from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

import anthropic

from . import agent, backtest, data, report, sandbox
from .tools import RunBacktest, Toolbox, ToolError
from .trials import TrialLog

RUNS = Path("runs")
DATASETS = Path("datasets")


def _prepare(args) -> tuple[data.Dataset, object, Toolbox, Path]:
    directory = Path(args.dataset) if Path(args.dataset).is_dir() else DATASETS / args.dataset
    if not (directory / "prices.csv").is_file():
        raise SystemExit(f"No dataset at {directory}. Create one with `btagent fetch` or `btagent synth`.")
    full = data.load(directory)
    visible, holdout_start = full.split(args.holdout)
    run_dir = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    workspace = run_dir / "workspace"
    visible.save(workspace)
    toolbox = Toolbox(
        workspace, visible, TrialLog(RUNS / "trials.db"), run_dir.name, args.cost_bps, args.max_leverage
    )
    return full, holdout_start, toolbox, run_dir


def _score_holdout(full, holdout_start, toolbox: Toolbox, trial: int) -> tuple[dict | None, int]:
    if holdout_start is None:
        return None, 0
    code, result = toolbox.backtests[trial]
    try:
        metrics = backtest.holdout_metrics(code, full, holdout_start, result.cost_bps, toolbox.max_leverage)
    except backtest.StrategyError as error:
        return {"error": str(error)}, 0
    looks = toolbox.log.look(full.name, toolbox.run_id, result.code_hash, metrics["sharpe"])
    return metrics, looks


def _save_equity(toolbox: Toolbox, trial: int, run_dir: Path) -> None:
    net = toolbox.backtests[trial][1].net
    (1 + net).cumprod().rename("equity").to_csv(run_dir / "equity.csv")


def cmd_fetch(args) -> None:
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    dataset = data.fetch_binance(args.name, symbols, args.start, args.end, args.interval)
    dataset.save(DATASETS / args.name)
    print(f"Saved {len(dataset.prices)} rows, {len(symbols)} symbols to {DATASETS / args.name}")


def cmd_synth(args) -> None:
    data.synthetic(seed=args.seed).save(DATASETS / args.name)
    print(f"Saved to {DATASETS / args.name}")


def cmd_run(args) -> None:
    if args.file and not Path(args.file).is_file():
        raise SystemExit(f"No such file: {args.file}")
    full, holdout_start, toolbox, run_dir = _prepare(args)
    prompt = args.prompt
    if args.file:
        name = Path(args.file).name
        if name in {"prices.csv", "meta.json"}:
            raise SystemExit(f"{name} would overwrite the dataset in the workspace; rename the file")
        shutil.copy(args.file, toolbox.workspace / name)
        prompt += f"\n\nThe code to audit is {name}."
    prompt += f"\n\nDefault cost: {args.cost_bps:g} bps per side. Gross exposure limit: {args.max_leverage:g}x."
    outcome = agent.run(
        prompt, toolbox, agent.Trace(run_dir / "trace.jsonl"), model=args.model, effort=args.effort,
        limits=agent.Limits(args.max_cost, args.max_minutes), on_event=lambda t: print(f"  {t}", file=sys.stderr),
    )  # fmt: skip
    holdout, looks = None, 0
    submitted = toolbox.report
    if submitted and submitted.trial_id is not None:
        _save_equity(toolbox, submitted.trial_id, run_dir)
        if submitted.verdict == "valid":  # do not spend the holdout on a broken strategy
            holdout, looks = _score_holdout(full, holdout_start, toolbox, submitted.trial_id)
    text = report.render(args.prompt, toolbox, outcome, holdout, looks)
    (run_dir / "report.md").write_text(text)
    print(text)
    print(f"Saved in {run_dir}")


def cmd_check(args) -> None:
    """Backtest a strategy file with no model involved."""
    full, holdout_start, toolbox, run_dir = _prepare(args)
    shutil.copy(args.file, toolbox.workspace / "strategy.py")
    try:
        toolbox._run_backtest(RunBacktest(path="strategy.py", note="manual check"))
    except ToolError as error:
        raise SystemExit(str(error)) from None
    trial, (_, result) = next(iter(toolbox.backtests.items()))
    _save_equity(toolbox, trial, run_dir)
    holdout, looks = None, 0
    if args.score_holdout:
        if not result.lookahead["passed"]:
            print("Holdout not scored: the look-ahead check failed.\n")
        else:
            holdout, looks = _score_holdout(full, holdout_start, toolbox, trial)
    shorts = bool((result.weights < -1e-9).any(axis=None))
    text = report.performance(toolbox.describe(trial), toolbox.data, shorts, holdout, looks)
    (run_dir / "report.md").write_text(text + "\n")
    print(text)
    for failure in result.lookahead["failures"]:
        print(f"\nLook-ahead at cut {failure['cut']}: {failure['problem']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="btagent", description="Build and audit trading backtests")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download Binance spot candles")
    fetch.add_argument("name")
    fetch.add_argument("--symbols", required=True, help="comma separated, e.g. BTCUSDT,ETHUSDT")
    fetch.add_argument("--start", required=True)
    fetch.add_argument("--end", required=True)
    fetch.add_argument("--interval", default="1d", choices=sorted(data.PERIODS_PER_YEAR))
    fetch.set_defaults(func=cmd_fetch)

    synth = commands.add_parser("synth", help="create a synthetic dataset")
    synth.add_argument("name")
    synth.add_argument("--seed", type=int, default=7)
    synth.set_defaults(func=cmd_synth)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--dataset", required=True, help="name under datasets/, or a directory")
    shared.add_argument("--cost-bps", type=float, default=10.0, help="cost per side (default 10)")
    shared.add_argument("--max-leverage", type=float, default=1.0)
    shared.add_argument("--holdout", type=float, default=0.2, help="final fraction hidden from the agent")

    run = commands.add_parser("run", parents=[shared], help="give the agent a strategy to build or audit")
    run.add_argument("prompt")
    run.add_argument("--file", help="existing code to audit")
    run.add_argument("--model", default=agent.DEFAULT_MODEL)
    run.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    run.add_argument("--max-cost", type=float, default=1.0, help="USD")
    run.add_argument("--max-minutes", type=float, default=10.0)
    run.set_defaults(func=cmd_run)

    check = commands.add_parser("check", parents=[shared], help="backtest a strategy file without a model")
    check.add_argument("file")
    check.add_argument("--score-holdout", action="store_true", help="spend one look at the holdout")
    check.set_defaults(func=cmd_check)

    args = parser.parse_args()
    try:
        args.func(args)
    except sandbox.SandboxUnavailable as error:
        raise SystemExit(str(error)) from None
    except anthropic.AuthenticationError:
        raise SystemExit("Claude API sign-in failed. Check your credentials (see README).") from None
    except TypeError as error:  # how the SDK reports that no credentials were found
        if "authentication method" not in str(error):
            raise
        raise SystemExit("No Claude API credentials found. See Setup in README.md.") from None
    except (anthropic.APIError, anthropic.AnthropicError) as error:
        raise SystemExit(f"Claude API error: {error}") from None
