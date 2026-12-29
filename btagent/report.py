"""Render a run. Every number comes from the engine, never from the model's prose."""

from __future__ import annotations

from .agent import Outcome
from .data import Dataset
from .tools import Toolbox


def _stats(m: dict) -> list[str]:
    return [
        f"| Period | {m['start'][:10]} to {m['end'][:10]} ({m['bars']} bars) |",
        f"| Sharpe, after costs | {m['sharpe']:.2f} |",
        f"| Total return | {m['total_return']:.1%} |",
        f"| CAGR | {m['cagr']:.1%} |",
        f"| Volatility | {m['volatility']:.1%} |",
        f"| Max drawdown | {m['max_drawdown']:.1%} |",
        f"| Annual turnover | {m['annual_turnover']:.1f}x |",
    ]


def performance(details: dict, data: Dataset, shorts: bool, holdout: dict | None, looks: int) -> str:
    check = details["lookahead_check"]
    costs = ", ".join(f"{k}: {v:.2f}" for k, v in details["sharpe_at_cost_multiple"].items())
    lines = ["## In-sample result", "", "| | |", "|---|---|", *_stats(details["metrics"])]
    lines += [
        f"| Cost per side | {details['cost_bps']:g} bps |",
        f"| Sharpe at 0x / 1x / 2x cost | {costs} |",
        f"| Distinct trials on this dataset | {details['trials_on_this_dataset']} |",
        f"| Probability the Sharpe beats luck | {details['deflated_sharpe_probability']:.0%} |",
        f"| Look-ahead check | {'passed' if check['passed'] else 'FAILED'} ({check['cuts_tested']} cuts) |",
    ]
    if holdout and "error" in holdout:
        lines += ["", "## Holdout", "", f"Could not be scored: {holdout['error']}"]
    elif holdout:
        lines += ["", "## Holdout", "", "| | |", "|---|---|", *_stats(holdout)]
        lines += ["", f"Distinct strategies scored on this holdout so far: {looks}."]
        if looks > 1:
            lines += ["Each further look makes it less of a real out-of-sample test."]
    lines += ["", "## Data caveats", "", f"- {data.meta.get('universe_note', 'Universe construction not recorded.')}"]
    if data.meta.get("not_included"):
        lines += [f"- Not in the data: {data.meta['not_included']}."]
    if shorts:
        lines += ["- The strategy shorts. Borrow and funding costs are not modelled."]
    return "\n".join(lines)


def render(prompt: str, toolbox: Toolbox, outcome: Outcome, holdout: dict | None, looks: int) -> str:
    report = toolbox.report
    lines = ["# Backtest report", "", f"**Request:** {prompt}", ""]
    if report is None:
        lines += [f"**No conclusion.** The agent stopped early: {outcome.status}."]
    else:
        lines += [f"**Verdict:** {report.verdict.replace('_', ' ')}", "", report.summary]
        if report.bugs:
            lines += ["", "## Defects", ""]
            for bug in report.bugs:
                where = f" (line {bug.line})" if bug.line else ""
                lines.append(f"- **{bug.type.value}**{where}: {bug.explanation}")
        for title, items in (("Questions", report.questions), ("Assumptions", report.assumptions)):
            if items:
                lines += ["", f"## {title}", "", *[f"- {item}" for item in items]]
        if report.trial_id is not None:
            result = toolbox.backtests[report.trial_id][1]
            shorts = bool((result.weights < -1e-9).any(axis=None))
            lines += ["", performance(toolbox.describe(report.trial_id), toolbox.data, shorts, holdout, looks)]
    lines += [
        "",
        "---",
        f"Agent run: {outcome.turns} turns, {outcome.seconds:.0f}s, ${outcome.cost_usd:.3f}. "
        f"{len(toolbox.backtests)} logged backtests, {toolbox.python_runs} free-form Python runs "
        "(not counted as trials).",
    ]
    return "\n".join(lines) + "\n"
