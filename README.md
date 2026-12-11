# quantlm

Research code for testing systematic trading ideas on Indian equities (NSE) after realistic costs and tax. The emphasis is on honest evaluation: walk-forward validation, a locked test period used only once, multi-sleeve averaging, and checks for whether a result is real or luck.

This is a research project, not investment advice. Market data is not included in this repository.

## What was tested

**Monthly stock ranking (Rs 1 lakh delivery account).** 12-1 momentum with a market trend filter as the baseline, against ridge regression, gradient-boosted regressors and LightGBM LambdaRank rankers, all walk-forward on 2010-2018. No model beat the baseline on both the top-500 and top-200 universes, so momentum remained the strategy. Locked test 2019-01-01 to 2026-10-08, top 500, after costs and tax: 12-1 momentum 14.8% CAGR against an equal-weight index of 16.6%.

**Intraday.** 5- and 15-minute direction prediction, 38 candlestick patterns, reinforcement learning, and 19 rule families derived from public intraday strategies (498 variants plus a LambdaRank combination). On stocks, nothing survived intraday round-trip costs: the LambdaRank combination passed 2023-2025 but lost 9.2% on the locked 2026 test.

**NIFTY options.** A 1% out-of-the-money strangle sold at the open with a 50% stop per leg, closed by the end of the day, tested on NSE daily option prices. It was profitable in every year 2022-2025 and in the one-time 2026 holdout. Next step: paper trading with real entries on data after 2026-10-07.

## Code (`src/`)

- `qdata.py`: loads price panels, applies verified corporate-action corrections, builds the universe and an equal-weight index.
- `bt.py`: monthly backtester with brokerage, statutory charges, slippage, tax, cash interest and circuit-limit handling.
- `baseline.py`, `features.py`, `models.py`, `variants.py`, `tree_lab.py`, `locked_test.py`: the monthly ranking pipeline.
- `intra_*.py`, `intra5.py`, `candles.py`, `pattern_cov.py`, `rl_trader.py`: intraday experiments.
- `tt_*.py`: rule-family tests and options-selling tests.
- `upstox_dl.py`, `kite_dl.py`, `kite_login.py`, `nse_fo_dl.py`: data download. Broker credentials are read from `~/.config/quantlm/kite.json`, outside the repository.
- `live_paper.py`: paper-trading runner.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
