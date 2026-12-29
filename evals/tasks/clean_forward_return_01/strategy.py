import numpy as np
import pandas as pd

COST_BPS = 10

prices = pd.read_csv("prices.csv", parse_dates=["date"])
close = prices.pivot(index="date", columns="symbol", values="close").sort_index()

momentum = close.pct_change(30, fill_method=None)
signal = (momentum > 0).astype(float)
weights = signal.div(signal.sum(axis=1).clip(lower=1), axis=0)

next_return = close.pct_change(fill_method=None).shift(-1).fillna(0.0)
gross = (weights * next_return).sum(axis=1)
turnover = weights.diff().abs().sum(axis=1)
net = gross - turnover * COST_BPS / 1e4

sharpe = net.mean() / net.std() * np.sqrt(365)
print(f"Sharpe after costs: {sharpe:.2f}")
print(f"Total return: {(1 + net).prod() - 1:.1%}")
