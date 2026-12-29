"""Trusted accounting. Turns target weights into net returns and statistics.

Timing: weights in row t may use data up to the close of t. They are filled at the
open of t+1 and earn open-to-open returns. The caller never gets to change this.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .data import Dataset

EULER = 0.5772156649015329


class InvalidWeights(ValueError):
    pass


def net_returns(
    weights: pd.DataFrame, data: Dataset, cost_bps: float, max_leverage: float = 1.0
) -> tuple[pd.Series, pd.Series]:
    """Return (net return, turnover) per bar. Cost is charged per unit of traded notional."""
    if cost_bps < 0:
        raise InvalidWeights("cost_bps cannot be negative")
    open_ = data.wide("open")
    unknown = set(weights.columns) - set(open_.columns)
    if unknown:
        raise InvalidWeights(f"weights for unknown symbols: {sorted(unknown)[:5]}")
    if not weights.index.isin(open_.index).all():
        raise InvalidWeights("weights contain dates that are not in the data")
    if np.isinf(weights.to_numpy(dtype=float)).any():
        raise InvalidWeights("weights contain infinite values")
    weights = weights.reindex(index=open_.index, columns=open_.columns).fillna(0.0)
    gross = weights.abs().sum(axis=1).max()
    if gross > max_leverage + 1e-6:
        raise InvalidWeights(f"gross exposure reaches {gross:.2f}x; the limit is {max_leverage:.2f}x")

    # A position can only be filled where there is an open to trade at.
    held = weights.shift(1).fillna(0.0).where(open_.notna(), 0.0)
    asset_returns = (open_.shift(-1) / open_ - 1).fillna(0.0)
    turnover = held.diff().fillna(held).abs().sum(axis=1)
    net = (held * asset_returns).sum(axis=1) - turnover * cost_bps / 1e4
    return net.iloc[:-1], turnover.iloc[:-1]  # the last bar has no next open


def metrics(net: pd.Series, turnover: pd.Series, periods_per_year: int) -> dict:
    n = len(net)
    if n < 2:
        raise InvalidWeights("not enough bars to compute metrics")
    equity = (1 + net).cumprod()
    std = net.std(ddof=1)
    total = equity.iloc[-1] - 1
    return {
        "bars": n,
        "start": str(net.index[0]),
        "end": str(net.index[-1]),
        "sharpe": float(net.mean() / std * math.sqrt(periods_per_year)) if std > 1e-12 else 0.0,
        "total_return": float(total),
        "cagr": float((1 + total) ** (periods_per_year / n) - 1) if total > -1 else -1.0,
        "volatility": float(std * math.sqrt(periods_per_year)),
        "max_drawdown": float((equity / equity.cummax().clip(lower=1.0) - 1).min()),
        "annual_turnover": float(turnover.mean() * periods_per_year),
    }


def deflated_sharpe(net: pd.Series, trial_sharpes: list[float], periods_per_year: int) -> float:
    """Probability that the true Sharpe is above what the best of N lucky trials would show.

    Bailey & Lopez de Prado (2014). `trial_sharpes` are annualised, one per distinct
    trial, this one included. With one trial it is the probabilistic Sharpe ratio vs 0.
    """
    n, std = len(net), net.std(ddof=1)
    if std < 1e-12:
        return 0.0
    sharpe = net.mean() / std  # per bar
    trials = max(1, len(trial_sharpes))
    benchmark = 0.0
    if trials > 1:
        # Never below the sampling variance of a zero-skill strategy.
        variance = max(np.var(np.array(trial_sharpes) / math.sqrt(periods_per_year), ddof=1), 1 / n)
        z = NormalDist().inv_cdf
        benchmark = math.sqrt(variance) * (
            (1 - EULER) * z(1 - 1 / trials) + EULER * z(1 - 1 / (trials * math.e))
        )
    skew, kurtosis = float(net.skew()), float(net.kurt()) + 3
    denominator = math.sqrt(max(1e-12, 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2))
    return NormalDist().cdf((sharpe - benchmark) * math.sqrt(n - 1) / denominator)
