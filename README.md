# Backtesting agent

An agent that builds a backtest from a strategy description, or audits backtest code for
bias. The model writes and reads code. Plain Python does the accounting, so the model
cannot make up a Sharpe ratio.

## Setup

Needs macOS (the sandbox uses `sandbox-exec`) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Only `run` and the evals call the Claude API. `fetch`, `synth`, `check` and the tests do not.

## Use

```bash
# Daily candles from Binance's public API
uv run python -m btagent fetch majors --symbols BTCUSDT,ETHUSDT,SOLUSDT --start 2021-01-01 --end 2026-12-01

# Build from a description
uv run python -m btagent run "Long any coin above its 50-day average, equal weight" --dataset majors

# Audit existing code, which reads prices.csv from its own folder
uv run python -m btagent run "Is this backtest valid?" --file their_strategy.py --dataset majors

# Backtest a strategy file without a model
uv run python -m btagent check my_strategy.py --dataset majors
```

Reports, equity curves and full traces go to `runs/`. A run stops at $1 or 10 minutes
unless you change `--max-cost` or `--max-minutes`.

A strategy file defines one function. Weights in row *t* may use data up to the close of *t*:

```python
def target_weights(data):          # data["close"] etc: dates x symbols
    close = data["close"]
    on = (close > close.rolling(50).mean()).astype(float)
    return on.div(on.sum(axis=1).clip(lower=1), axis=0)
```

## How results are kept honest

| Risk | Guard |
|---|---|
| Look-ahead | The strategy is rerun with the future deleted; past weights must not change |
| Same-bar fills | The engine always fills at the next open |
| Missing costs | Charged on turnover (10 bps per side by default), with Sharpe shown at 0x, 1x and 2x |
| Hidden leverage | Rejected above the gross exposure limit |
| Trying until it works | Every backtest is logged; the deflated Sharpe accounts for all trials on the dataset |
| Tuning on the test period | The last 20% is never given to the agent, and looks at it are counted |

## Evals

Ten tasks: four planted bugs, three clean scripts that look suspicious, two builds with a
reference answer, and one request the data cannot support.

```bash
uv run python -m evals.run --baseline     # one model call, no tools
uv run python -m evals.run --repeats 3    # the agent
uv run pytest                             # also checks the answer key
```

Each agent run in the evals is capped at $0.50 by default. The cap is checked between model
calls, so a run can go slightly over.

## Limits

- The look-ahead check samples six dates. It can miss a rare leak, and it does not apply to
  audited scripts that do not define `target_weights`.
- The sandbox contains mistakes and careless code. It is not a virtual machine, so do not
  run code from someone you distrust.
- Funding, borrow costs and market impact are not modelled. A delisted coin is dropped at its
  last open, which leaves out any loss after that.
- Coins you pick today are survivors. Include dead ones in `--symbols` where you can.
- The agent's free-form Python runs are counted in the report but not logged as trials.
