"""Run a strategy file: sandboxed weights, trusted accounting, look-ahead check."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine, sandbox
from .data import Dataset

RUNNER = Path(__file__).with_name("strategy_runner.py")
MAX_WEIGHTS_BYTES = 200_000_000


class StrategyError(RuntimeError):
    """The strategy crashed or returned something unusable. Safe to show to the model."""


@dataclass
class Backtest:
    code_hash: str
    cost_bps: float
    weights: pd.DataFrame
    net: pd.Series
    turnover: pd.Series
    metrics: dict
    sharpe_by_cost: dict[str, float]
    lookahead: dict


def compute_weights(code: str, data: Dataset, timeout: float = 60) -> pd.DataFrame:
    """Run the strategy in a fresh directory that holds nothing but `data`."""
    with tempfile.TemporaryDirectory(prefix="btagent-") as tmp:
        stage = Path(tmp).resolve()
        (stage / "strategy.py").write_text(code)
        shutil.copy(RUNNER, stage / "runner.py")
        data.prices.to_csv(stage / "prices.csv", index=False)
        result = sandbox.run_python(stage / "runner.py", stage, timeout)
        if result.timed_out:
            raise StrategyError(f"strategy timed out after {timeout:.0f}s")
        if result.code != 0:
            raise StrategyError(f"strategy failed:\n{result.output[-4000:]}")
        output = stage / "weights.csv"
        # The strategy controls this path, so do not follow a link out of the sandbox.
        if output.is_symlink() or not output.is_file() or output.stat().st_size > MAX_WEIGHTS_BYTES:
            raise StrategyError("strategy did not produce a usable weights file")
        try:
            weights = pd.read_csv(output, index_col="date", parse_dates=["date"]).astype(float)
        except (ValueError, TypeError) as error:
            raise StrategyError(f"weights are not a numeric dates x symbols table: {error}") from None
    if weights.index.has_duplicates or weights.columns.has_duplicates:
        raise StrategyError("weights have duplicate dates or symbols")
    return weights


def check_lookahead(code: str, data: Dataset, weights: pd.DataFrame, cuts: int = 6) -> dict:
    """Delete the future and see whether past decisions change.

    Reruns the strategy on data ending at several dates. Causal code must reproduce
    the same weights. Most cuts are dates where the strategy trades, since a one-bar
    peek only shows up at the last row of the shortened data.
    """
    dates = data.dates
    full = weights.reindex(index=dates, columns=sorted(data.prices["symbol"].unique())).fillna(0.0)
    usable = np.arange(len(dates) // 5, len(dates) - 1)
    trades = usable[(full.diff().abs().sum(axis=1) > 1e-9).to_numpy()[usable]]
    picked: set[int] = set()
    for pool, count in ((trades, cuts - 2), (usable, 2)):
        if len(pool):
            picked |= {int(pool[i]) for i in np.linspace(0, len(pool) - 1, count + 2).astype(int)[1:-1]}

    def rerun(position: int) -> dict | None:
        cut = dates[position]
        try:
            short = compute_weights(code, data.until(cut))
        except StrategyError as error:
            return {"cut": str(cut), "problem": f"failed on shortened data: {str(error)[-300:]}"}
        expected = full.iloc[: position + 1]
        short = short.reindex(index=expected.index, columns=expected.columns).fillna(0.0)
        changed = ((short - expected).abs() > 1e-6).any(axis=1)
        if not changed.any():
            return None
        return {
            "cut": str(cut),
            "problem": "past weights changed when later data was removed",
            "first_changed": str(changed.idxmax()),
            "rows_changed": int(changed.sum()),
        }

    with ThreadPoolExecutor(4) as pool:
        failures = [f for f in pool.map(rerun, sorted(picked)) if f]
    return {"passed": not failures, "cuts_tested": len(picked), "failures": failures[:3]}


def run(code: str, data: Dataset, cost_bps: float, max_leverage: float = 1.0) -> Backtest:
    weights = compute_weights(code, data)
    try:
        net, turnover = engine.net_returns(weights, data, cost_bps, max_leverage)
        sharpes = {}
        for multiple in (0, 1, 2):
            returns, _ = engine.net_returns(weights, data, cost_bps * multiple, max_leverage)
            sharpes[f"{multiple}x"] = engine.metrics(returns, turnover, data.periods_per_year)["sharpe"]
        stats = engine.metrics(net, turnover, data.periods_per_year)
    except engine.InvalidWeights as error:
        raise StrategyError(str(error)) from None
    return Backtest(
        code_hash=hashlib.sha256(code.encode()).hexdigest()[:16],
        cost_bps=cost_bps,
        weights=weights,
        net=net,
        turnover=turnover,
        metrics=stats,
        sharpe_by_cost=sharpes,
        lookahead=check_lookahead(code, data, weights),
    )


def holdout_metrics(code: str, data: Dataset, start: pd.Timestamp, cost_bps: float, max_leverage: float) -> dict:
    """Score on bars from `start` on. Earlier bars only serve as warm-up."""
    try:
        net, turnover = engine.net_returns(compute_weights(code, data), data, cost_bps, max_leverage)
        return engine.metrics(net[net.index >= start], turnover[turnover.index >= start], data.periods_per_year)
    except engine.InvalidWeights as error:
        raise StrategyError(str(error)) from None
