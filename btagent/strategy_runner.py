"""Copied into the sandbox. Loads prices.csv, calls the strategy, writes weights.csv."""

import importlib.util

import pandas as pd

prices = pd.read_csv("prices.csv", parse_dates=["date"])
data = {
    column: prices.pivot(index="date", columns="symbol", values=column).sort_index()
    for column in ["open", "high", "low", "close", "volume"]
}
spec = importlib.util.spec_from_file_location("strategy", "strategy.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
weights = module.target_weights(data)
if not isinstance(weights, pd.DataFrame):
    raise TypeError("target_weights must return a DataFrame (dates x symbols)")
weights.rename_axis("date").to_csv("weights.csv")
