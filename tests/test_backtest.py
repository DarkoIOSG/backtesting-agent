import pytest

from btagent import backtest

TREND = """
def target_weights(data):
    close = data["close"]
    on = (close > close.rolling(50).mean()).astype(float)
    return on.div(on.sum(axis=1).clip(lower=1), axis=0)
"""

LEAKY = {
    "one-bar peek": TREND.replace('data["close"]', 'data["close"].shift(-1)'),
    "full-sample mean": TREND.replace("close.rolling(50).mean()", "close.mean()"),
    "reads the file": TREND.replace(
        'data["close"]',
        '__import__("pandas").read_csv("prices.csv", parse_dates=["date"])'
        '.pivot(index="date", columns="symbol", values="close").shift(-1)',
    ),
    "survivors only": TREND.replace('data["close"]', 'data["close"].loc[:, data["close"].iloc[-1].notna()]'),
}


def test_causal_strategy_passes(dataset):
    result = backtest.run(TREND, dataset, 10)
    assert result.lookahead == {"passed": True, "cuts_tested": 6, "failures": []}
    assert result.sharpe_by_cost["0x"] > result.sharpe_by_cost["1x"] > result.sharpe_by_cost["2x"]


@pytest.mark.parametrize("code", LEAKY.values(), ids=LEAKY.keys())
def test_lookahead_is_caught(dataset, code):
    weights = backtest.compute_weights(code, dataset)
    assert not backtest.check_lookahead(code, dataset, weights)["passed"]


@pytest.mark.parametrize(
    "code, message",
    [
        ("def target_weights(data): return 1", "must return a DataFrame"),
        ("raise ValueError('boom')", "boom"),
        ('def target_weights(data): return data["close"] * 0 + 1', "gross exposure"),
        (
            "import os\nos.symlink('/etc/passwd', 'weights.csv')\nos._exit(0)",
            "did not produce a usable weights file",
        ),
    ],
)
def test_bad_strategies_are_reported(dataset, code, message):
    with pytest.raises(backtest.StrategyError, match=message):
        backtest.run(code, dataset, 10)


def test_holdout_is_hidden_and_scored_separately(dataset):
    visible, start = dataset.split(0.2)
    assert visible.dates.max() < start
    result = backtest.holdout_metrics(TREND, dataset, start, 10, 1.0)
    assert result["start"] == str(start)
