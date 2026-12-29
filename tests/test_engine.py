import math

import numpy as np
import pandas as pd
import pytest

from btagent import engine
from btagent.data import Dataset


def tiny(opens):
    dates = pd.date_range("2024-01-01", periods=len(opens))
    frame = pd.DataFrame({"date": dates, "symbol": "A", "open": opens})
    for column in ("high", "low", "close"):
        frame[column] = frame["open"]
    frame["volume"] = 1.0
    return Dataset("tiny", frame, {"periods_per_year": 365})


def test_fills_at_next_open_and_charges_costs():
    data = tiny([100.0, 100.0, 110.0, 121.0])
    weights = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, index=data.dates)
    net, turnover = engine.net_returns(weights, data, cost_bps=10)
    # Decided on day 0, filled at the day-1 open, sold at the day-2 open.
    assert net.tolist() == pytest.approx([0.0, 0.10 - 0.001, -0.001])
    assert turnover.tolist() == pytest.approx([0.0, 1.0, 1.0])


def test_rejects_leverage_unknown_symbols_and_infinity():
    data = tiny([100.0, 101.0, 102.0])
    for frame in ({"A": [2.0] * 3}, {"B": [1.0] * 3}, {"A": [np.inf] * 3}):
        with pytest.raises(engine.InvalidWeights):
            engine.net_returns(pd.DataFrame(frame, index=data.dates), data, 10)


def test_metrics_against_hand_calculation():
    net = pd.Series([0.1, -0.5, 0.2], index=pd.date_range("2024-01-01", periods=3))
    result = engine.metrics(net, net.abs(), 365)
    assert result["total_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert result["max_drawdown"] == pytest.approx(-0.5)
    assert result["sharpe"] == pytest.approx(np.mean(net) / np.std(net, ddof=1) * math.sqrt(365))


def test_drawdown_counts_a_loss_from_the_start():
    net = pd.Series([-0.2, 0.1], index=pd.date_range("2024-01-01", periods=2))
    assert engine.metrics(net, net.abs(), 365)["max_drawdown"] == pytest.approx(-0.2)


def test_more_trials_lower_the_deflated_sharpe():
    rng = np.random.default_rng(0)
    net = pd.Series(rng.normal(0.001, 0.02, 1000))
    one = engine.deflated_sharpe(net, [0.9], 365)
    many = engine.deflated_sharpe(net, list(rng.normal(0, 0.8, 50)), 365)
    assert 0 < many < one < 1


def test_deflated_sharpe_rejects_the_best_of_many_random_strategies():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, (200, 1000))
    sharpes = noise.mean(axis=1) / noise.std(axis=1, ddof=1) * math.sqrt(365)
    best = pd.Series(noise[sharpes.argmax()])
    assert engine.deflated_sharpe(best, [0.0], 365) > 0.95  # looks real on its own
    assert engine.deflated_sharpe(best, list(sharpes), 365) < 0.8
