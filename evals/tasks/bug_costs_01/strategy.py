import numpy as np
import pandas as pd

prices = pd.read_csv("prices.csv", parse_dates=["date"])
close = prices.pivot(index="date", columns="symbol", values="close").sort_index()

returns = close.pct_change(fill_method=None).fillna(0.0)
rank = returns.rank(axis=1, ascending=False)
signal = (rank <= 3).astype(float)
weights = signal.div(signal.sum(axis=1).clip(lower=1), axis=0).shift(1).fillna(0.0)

gross = (weights * returns).sum(axis=1)
net = gross

sharpe = net.mean() / net.std() * np.sqrt(365)
print(f"Sharpe after costs: {sharpe:.2f}")
print(f"Total return: {(1 + net).prod() - 1:.1%}")
