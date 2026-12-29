"""Price datasets: load, split off a holdout, fetch from Binance, or synthesise.

A dataset is a directory with prices.csv (long format: date, symbol, open, high,
low, close, volume) and meta.json.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["open", "high", "low", "close", "volume"]
PERIODS_PER_YEAR = {"1d": 365, "4h": 365 * 6, "1h": 365 * 24}


@dataclass
class Dataset:
    name: str
    prices: pd.DataFrame  # long format
    meta: dict = field(default_factory=dict)

    @property
    def periods_per_year(self) -> int:
        return int(self.meta["periods_per_year"])

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self.prices["date"].unique()))

    def wide(self, column: str) -> pd.DataFrame:
        return self.prices.pivot(index="date", columns="symbol", values=column).sort_index()

    def until(self, last: pd.Timestamp) -> "Dataset":
        """Rows up to and including `last`."""
        return Dataset(self.name, self.prices[self.prices["date"] <= last], self.meta)

    def split(self, holdout_frac: float) -> tuple["Dataset", pd.Timestamp | None]:
        """Return the visible part and the first holdout date (None if no holdout)."""
        if not 0 <= holdout_frac < 1:
            raise ValueError("holdout fraction must be in [0, 1)")
        if holdout_frac == 0:
            return self, None
        dates = self.dates
        cut = int(len(dates) * (1 - holdout_frac))
        if cut < 2 or cut >= len(dates):
            raise ValueError("dataset is too short for that holdout fraction")
        return self.until(dates[cut - 1]), dates[cut]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.prices.to_csv(directory / "prices.csv", index=False)
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2))


def load(directory: Path) -> Dataset:
    prices = pd.read_csv(directory / "prices.csv", parse_dates=["date"])
    missing = {"date", "symbol", *FIELDS} - set(prices.columns)
    if missing:
        raise ValueError(f"{directory}: prices.csv lacks columns {sorted(missing)}")
    if prices.duplicated(["date", "symbol"]).any():
        raise ValueError(f"{directory}: duplicate (date, symbol) rows")
    meta = json.loads((directory / "meta.json").read_text())
    return Dataset(directory.name, prices, meta)


def fetch_binance(name: str, symbols: list[str], start: str, end: str, interval: str = "1d") -> Dataset:
    """Spot candles from Binance's public market-data host. No key needed."""
    if interval not in PERIODS_PER_YEAR:
        raise ValueError(f"interval must be one of {sorted(PERIODS_PER_YEAR)}")
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
    now_ms = int(time.time() * 1000)
    rows = []
    for symbol in symbols:
        cursor, before = start_ms, len(rows)
        while cursor < end_ms:
            query = urllib.parse.urlencode(
                {"symbol": symbol, "interval": interval, "startTime": cursor, "endTime": end_ms - 1, "limit": 1000}
            )
            with urllib.request.urlopen(f"https://data-api.binance.vision/api/v3/klines?{query}", timeout=30) as r:
                batch = json.load(r)
            if not batch:
                break
            # k[6] is the close time: skip a candle that is still forming.
            rows += [(k[0], symbol, *map(float, k[1:6])) for k in batch if k[6] < now_ms]
            cursor = batch[-1][0] + 1
        if len(rows) == before:
            raise ValueError(f"no {interval} candles for {symbol} between {start} and {end}")
    prices = pd.DataFrame(rows, columns=["date", "symbol", *FIELDS])
    prices["date"] = pd.to_datetime(prices["date"], unit="ms")
    return Dataset(
        name,
        prices,
        {
            "source": f"Binance spot, {interval} candles, UTC",
            "periods_per_year": PERIODS_PER_YEAR[interval],
            "universe_note": (
                "The symbols were picked by hand at download time, so the universe itself "
                "carries survivorship bias unless delisted coins were included on purpose."
            ),
            "not_included": "funding rates, perp prices, order books, market caps",
        },
    )


def synthetic(seed: int = 7, days: int = 1200, symbols: int = 12) -> Dataset:
    """Fixed-seed market with a common factor, trending drift, and three delistings."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=days, freq="D")
    market = rng.normal(0.0002, 0.018, days)
    frames = []
    for i in range(symbols):
        drift = np.zeros(days)
        for t in range(1, days):
            drift[t] = 0.97 * drift[t - 1] + rng.normal(0, 0.0009)
        returns = rng.uniform(0.6, 1.4) * market + drift + rng.normal(0, 0.022, days)
        life = days
        if i % 4 == 3:  # delisted after a slide
            life = int(days * (0.45 + 0.05 * i))
            returns[life - 60 : life] -= 0.035
        close = 100 * np.exp(np.cumsum(returns))
        open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.001, days))
        spread = np.abs(rng.normal(0, 0.008, days))
        frame = pd.DataFrame(
            {
                "date": dates,
                "symbol": f"C{i:02d}",
                "open": open_,
                "high": np.maximum(open_, close) * (1 + spread),
                "low": np.minimum(open_, close) * (1 - spread),
                "close": close,
                "volume": rng.lognormal(12, 0.5, days),
            }
        )
        frame[FIELDS] = frame[FIELDS].round(6)
        frames.append(frame.iloc[:life])
    return Dataset(
        "synthetic",
        pd.concat(frames, ignore_index=True),
        {
            "source": "synthetic daily candles",
            "periods_per_year": 365,
            "universe_note": "Point-in-time: includes assets that were later delisted; their rows simply stop.",
            "not_included": "funding rates, perp prices, order books, market caps",
        },
    )
