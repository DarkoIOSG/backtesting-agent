"""Persistent log of every backtest, so repeated attempts count against the result."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class TrialLog:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(
            """
            create table if not exists trials (
              id integer primary key, dataset text not null, run_id text not null,
              code_hash text not null, code text not null, cost_bps real not null,
              sharpe real not null, details text not null, note text not null, created real not null);
            create table if not exists holdout_looks (
              id integer primary key, dataset text not null, run_id text not null,
              code_hash text not null, sharpe real not null, created real not null);
            """
        )

    def add(self, dataset, run_id, code_hash, code, cost_bps, sharpe, details: dict, note="") -> int:
        with self.db:
            return self.db.execute(
                "insert into trials (dataset, run_id, code_hash, code, cost_bps, sharpe, details, note, created)"
                " values (?,?,?,?,?,?,?,?,?)",
                (dataset, run_id, code_hash, code, cost_bps, sharpe, json.dumps(details), note, time.time()),
            ).lastrowid

    def sharpes(self, dataset: str) -> list[float]:
        """One Sharpe per distinct (code, cost) ever tried on this dataset."""
        rows = self.db.execute(
            "select max(sharpe) from trials where dataset = ? group by code_hash, cost_bps", (dataset,)
        )
        return [r[0] for r in rows]

    def look(self, dataset, run_id, code_hash, sharpe) -> int:
        """Record a holdout evaluation; return how many distinct strategies have now used it."""
        with self.db:
            self.db.execute(
                "insert into holdout_looks (dataset, run_id, code_hash, sharpe, created) values (?,?,?,?,?)",
                (dataset, run_id, code_hash, sharpe, time.time()),
            )
        return self.db.execute(
            "select count(distinct code_hash) from holdout_looks where dataset = ?", (dataset,)
        ).fetchone()[0]
