# A regime-aware multi-asset risk and allocation platform

Markets move between calm and turbulent periods. This project asks a practical
question: if a model can tell which period we are in, using only data available
on the day, does acting on it improve a portfolio after trading costs?

The project is built in phases. **Phase 1, which is what this repository holds
today, is the research core**: a point-in-time data layer, a hidden Markov model
of market regimes written from scratch, a backtest engine with costs and
execution lag, six baseline strategies, and the statistics needed to say whether
one strategy really beat another.

## The result so far

Study window: 3 January 2006 to 30 November 2026, 5,260 trading days. All
numbers are after costs of 5 basis points per unit of weight traded, with every
decision executed one session after it is made.

The clean comparison is between three versions of the same portfolio, 60% US
equities and 40% Treasuries:

| Strategy | Return | Volatility | Sharpe (95% interval) | Worst drawdown | Turnover | Cost | Invested |
|---|---|---|---|---|---|---|---|
| 60/40 | 8.1% | 10.8% | 0.62 (0.25 to 1.04) | -32.3% | 0.2 | 0.01% | 100% |
| 60/40 volatility target | 7.5% | 8.1% | 0.72 (0.32 to 1.13) | -19.4% | 1.0 | 0.05% | 91% |
| 60/40 HMM regime | 5.9% | 7.0% | 0.61 (0.23 to 1.02) | -18.3% | 7.7 | 0.38% | 80% |

Return, volatility and cost are per year. Turnover is the sum of absolute
weight changes per year. Invested is the average share not held in cash.

![Growth and drawdown of the three versions of 60/40](results/figures/overlays.png)

**What this says.** The regime model did what it was built to do: it cut the
worst drawdown from 32% to 18% and lost less than plain 60/40 in all five
stress episodes. But it did not improve the Sharpe ratio. A much simpler
rule, volatility targeting, earned a higher return and a higher Sharpe ratio
with almost the same drawdown and one seventh of the trading. I report this as
the finding. The
section [What the regime model knows](#what-the-regime-model-knows) explains
why, and the roadmap says what phase 2 does about it.

Nothing here separates the three strategies with statistical confidence. Twenty
years of daily data pins a Sharpe ratio down to about plus or minus 0.4:

| Comparison | Sharpe difference | 95% interval | p-value |
|---|---|---|---|
| HMM regime minus 60/40 | -0.01 | -0.16 to +0.13 | 0.87 |
| Volatility target minus 60/40 | +0.10 | -0.06 to +0.25 | 0.27 |
| HMM regime minus volatility target | -0.10 | -0.21 to +0.01 | 0.08 |

The configuration for this run (`configs/base.yaml`) was committed before the
backtest was first run, and the numbers above are from that first run.

## How it works

### 1. Data that only knows the past

Seven exchange-traded funds stand in for the asset classes: US equities (SPY),
developed markets outside the US (EFA), intermediate and long Treasuries (IEF,
TLT), investment-grade credit (LQD), gold (GLD) and real estate (VNQ). Cash
earns the 3-month Treasury bill rate. The regime model is fitted on the S&P 500
index, whose daily history goes back much further than any fund.

Every series carries a publication lag. A closing price is known at the close,
so its lag is zero. The bill rate is published the next business day, so its
lag is one. `ramp.data.panel.as_known` applies the lag, so row `t` of the panel
only ever holds what an investor could have known at the close of day `t`.

Before anything uses the data, quality checks look for duplicate or unsorted
dates, missing sessions, non-positive prices, daily moves above 25%, stale
prices and series that end too early. Errors stop the run. Warnings go to
`results/tables/data_quality_issues.csv`. The current data raises none.

Raw data is downloaded, never committed. `data/manifest.json` records the
source, date range, row count and hash of every series behind the results.

### 2. A hidden Markov model of regimes

The model assumes the market is in one of two hidden regimes each day. Each
regime has its own mean and variance of daily S&P 500 returns, and the regime
tends to persist from one day to the next. Nobody observes the regime. The
model infers it from returns.

`ramp/regime/hmm.py` implements the model without a library:

- **Filtering** gives the probability of each regime today, given returns up to
  today. This is the only output a trading rule is allowed to use.
- **Smoothing** gives the same probability using the whole history. It is more
  accurate and it is useless for trading, because it reads the future.
- **Baum-Welch** fits the parameters by maximum likelihood.
- **Viterbi** finds the single most likely path of regimes.

The tests check these against brute-force sums over every possible regime path
on short sequences, and check that fitting recovers the parameters of simulated
data.

The model is refitted on the first session of every year, on data strictly
before that day, starting from 1960. Between refits, the latest parameters
filter each new day. Here is what it learned by January 2026:

| Regime | Volatility per year | Mean return per year | Chance of staying another day |
|---|---|---|---|
| Calm | 10.4% | +15.6% | 98.9% |
| Turbulent | 27.7% | -19.5% | 96.6% |

![S&P 500 and the filtered probability of the turbulent regime](results/figures/regimes.png)

### 3. A backtest engine that cannot cheat

A strategy returns a table of target weights, one row per decision. The engine
(`ramp/backtest/engine.py`) then does the rest:

1. It waits one session before trading. A decision made at Monday's close is
   traded at Tuesday's close and first earns Wednesday's return.
2. It lets weights drift with prices between trades.
3. It skips trades smaller than a no-trade band.
4. It charges 5 basis points on every unit of weight traded.
5. It pays the bill rate on cash.

There is no leverage and no shorting.

**The look-ahead audit.** The most common way a backtest lies is by letting a
decision see data from after the decision date. `ramp/backtest/audit.py` tests
for this directly. It cuts the data off at a date, reruns the strategy, and
compares every decision up to the cut with the decision made when the strategy
could see the full history. Any difference means the strategy read the future.
All seven strategies pass at three cut dates on the real data
(`results/tables/lookahead_audit.csv`), including the regime strategy, which is
refitted from scratch for each cut. The tests also confirm that the audit
catches two deliberately cheating strategies.

### 4. Strategies

| Strategy | Rule |
|---|---|
| US equities | Buy SPY and hold |
| 60/40 | 60% SPY, 40% IEF, rebalanced monthly |
| Equal weight | One seventh in each fund, rebalanced monthly |
| Inverse volatility | Weights proportional to 1 / volatility over 63 days, monthly |
| Trend following | Each fund held only while above its 200-day average, else cash |
| 60/40 volatility target | 60/40 scaled so its forecast volatility is 10%, never above 100% invested |
| 60/40 HMM regime | 60/40 scaled by the regime model, never above 100% invested |

The last two are built to be compared. Both hold the same mix and both move
between that mix and cash. They differ only in what sets the exposure. The
volatility target uses an exponentially weighted average of recent squared
returns. The regime strategy uses the calm regime's volatility divided by each
regime's volatility, averaged over the regime probabilities projected two
sessions ahead. That is 100% in the calm regime and about 40% in the turbulent
one, with no parameter to tune.

![Share invested over time for the two overlays](results/figures/exposure.png)

### 5. Statistics

A Sharpe ratio from a backtest is an estimate, and often a poor one. Every
Sharpe ratio here comes with a 95% interval from a circular block bootstrap
with 63-day blocks and 5,000 resamples. Blocks keep volatility clustering
intact, which resampling single days would destroy. All strategies are
resampled with the same blocks, so the difference between two strategies is a
paired comparison.

## Results in detail

### All strategies

| Strategy | Return | Volatility | Sharpe (95% interval) | Worst drawdown | Turnover | Cost | Invested |
|---|---|---|---|---|---|---|---|
| 60/40 volatility target | 7.5% | 8.1% | 0.72 (0.32 to 1.13) | -19.4% | 1.0 | 0.05% | 91% |
| 60/40 | 8.1% | 10.8% | 0.62 (0.25 to 1.04) | -32.3% | 0.2 | 0.01% | 100% |
| 60/40 HMM regime | 5.9% | 7.0% | 0.61 (0.23 to 1.02) | -18.3% | 7.7 | 0.38% | 80% |
| Inverse volatility | 5.9% | 7.3% | 0.59 (0.15 to 1.03) | -23.0% | 0.8 | 0.04% | 100% |
| US equities | 10.9% | 19.2% | 0.54 (0.18 to 0.96) | -55.2% | 0.0 | 0.00% | 100% |
| Trend following | 5.1% | 6.4% | 0.54 (0.18 to 0.91) | -14.8% | 2.0 | 0.10% | 70% |
| Equal weight | 6.8% | 10.0% | 0.54 (0.14 to 0.96) | -28.0% | 0.3 | 0.02% | 100% |

![Sharpe ratios with bootstrap intervals](results/figures/sharpe_intervals.png)

Every interval overlaps every other. On this evidence no strategy here can be
called better than another on Sharpe ratio. They differ clearly in drawdown.

### Stress episodes

Total return over each window.

| Strategy | Financial crisis | Euro crisis | Q4 2018 | Covid crash | 2022 rate shock |
|---|---|---|---|---|---|
| 60/40 | -32.0% | -6.4% | -10.2% | -18.6% | -20.9% |
| 60/40 volatility target | -19.1% | -6.1% | -9.1% | -10.2% | -16.4% |
| 60/40 HMM regime | -18.0% | -4.1% | -7.6% | -10.0% | -13.5% |
| US equities | -54.8% | -18.4% | -18.7% | -33.4% | -23.8% |
| Equal weight | -25.3% | -1.8% | -4.6% | -15.7% | -23.8% |
| Inverse volatility | -8.2% | +2.7% | -1.5% | -11.6% | -22.6% |
| Trend following | +3.5% | +2.5% | -3.5% | -12.1% | -6.3% |

Windows: 9 Oct 2007 to 9 Mar 2009, 29 Apr to 3 Oct 2011, 20 Sep to 24 Dec 2018,
19 Feb to 23 Mar 2020, 3 Jan to 14 Oct 2022.

2022 is the instructive one. Bonds fell with equities, so the strategies that
lean on bonds for safety (equal weight, inverse volatility) lost as much as
equities did. Only the strategies that can move to cash held up.

### What the regime model knows

**It knows about risk.** The table shows SPY returns two sessions after each
regime reading, over the study window.

| Regime reading | Days | SPY volatility after | SPY mean return after | t-statistic of mean |
|---|---|---|---|---|
| Calm | 3,598 | 12.0% | +11.0% | 3.5 |
| Turbulent | 1,660 | 29.3% | +14.3% | 1.2 |

Volatility after a turbulent reading is 2.4 times higher. That is real,
out-of-sample information.

**It does not know about returns.** Inside the fitted model the turbulent
regime has a mean return of about -20% a year. Out of sample, returns after a
turbulent reading were not lower at all. My reading is that the fitted mean is
negative because fitting assigns crash days to the turbulent regime after the
fact, and by the time the filter recognises the regime, the crash days that
defined it have often passed. So cutting exposure in the turbulent regime reduces risk and
gives up return in about equal measure, which is why the Sharpe ratio does not
move.

**As a volatility forecast it loses to a one-line formula.** Each forecast
below was made with data to day `t` for day `t + 2`. QLIKE is the standard loss
for variance forecasts and lower is better.

| Forecast | QLIKE above best | Correlation with absolute return |
|---|---|---|
| Exponentially weighted average (0.94) | 0.000 | 0.50 |
| Rolling 21 days | 0.057 | 0.49 |
| HMM | 0.079 | 0.37 |
| Rolling 252 days | 0.294 | 0.25 |
| Long-run average | 0.456 | 0.02 |

A two-regime model can only forecast a volatility between 10% and 28%. In
March 2020 and late 2008 realised volatility went far above that, and the
model had no way to say so.

**It changes its mind too often.** The fitted model expects a turbulent spell
to last about 29 days. The filtered reading flipped about 12 times a year,
with a median turbulent spell of 5 days. One large move pushes the filter into
the turbulent regime and a few quiet days pull it back, because a Gaussian
regime has thin tails. Each flip trades about half the portfolio. That is where
the 7.7 turnover and 0.38% annual cost come from.

### Robustness

Each row changes one assumption from the base run. Every variant that was run
is shown.

| Change | 60/40 | Volatility target | HMM regime |
|---|---|---|---|
| Base run | 0.62 | 0.72 | 0.61 |
| Costs 0 bps | 0.62 | 0.72 | 0.67 |
| Costs 10 bps | 0.62 | 0.71 | 0.56 |
| Costs 25 bps | 0.62 | 0.69 | 0.40 |
| Execution lag 0 sessions | 0.62 | 0.72 | 0.67 |
| Execution lag 2 sessions | 0.62 | 0.70 | 0.61 |
| No-trade band 0% | | 0.72 | 0.63 |
| No-trade band 10% | | 0.71 | 0.65 |
| Volatility target 8% | | 0.72 | |
| Volatility target 12% | | 0.71 | |
| HMM with 3 regimes | | | 0.65 |
| HMM refitted every 3 months | | | 0.62 |
| HMM projected 1 session ahead | | | 0.61 |
| HMM trained from 1990 | | | 0.63 |

Values are Sharpe ratios. The conclusion holds in every row: the regime
strategy never beats the volatility target. It is sensitive to costs because
it trades so much. The three-regime model is the most interesting variant. Its
worst drawdown was 12.0%, the lowest of anything tested. Full numbers are in
`results/tables/robustness.csv`.

## What I take from this

1. A simple baseline is hard to beat. Had I only compared the regime strategy
   with 60/40 on drawdown, it would have looked like a success. The volatility
   target is what shows it is not yet earning its complexity.
2. The regime model detects risk and does not predict return. Any design that
   uses it should treat it as a risk signal.
3. The weak points are specific and each has a known remedy: thin-tailed
   regimes that flip on single days, a volatility forecast with a ceiling, and
   a signal built from equities alone, which is blind to a bond selloff.

## Limits

- One history. Twenty years holds three or four major crises, and the Sharpe
  intervals show how little that settles.
- The funds are US-listed and the equity signal is the S&P 500. Nothing here
  speaks to other markets.
- Costs are a flat 5 basis points. Real costs rise in exactly the periods when
  these strategies trade most. The cost rows in the robustness table bound
  this, they do not model it.
- Trades execute at the closing price with no market impact, which is fair for
  a small portfolio in these funds and not for a large one.
- Prices come from Yahoo Finance through an unofficial endpoint. They are fine
  for research. A production system would use a licensed source, and the data
  layer is written so that only `ramp/data/sources.py` would change.
- From here on, every model change is tested on data that has already been
  looked at. Phase 2 adds the statistics that account for that.

## Reproduce

```bash
pip install -e ".[dev]"
```

```bash
python scripts/fetch_data.py
```

```bash
python scripts/run_backtest.py
```

```bash
pytest
```

The fetch needs network access to `query1.finance.yahoo.com` and
`fred.stlouisfed.org`. The run takes about five minutes and rewrites everything
under `results/`. Data ends on a fixed date set in the configuration, so a
later fetch gives the same study window. Yahoo serves adjusted prices with
rounding noise in about the fourth decimal place, so a fresh fetch reproduces
the tables to four decimal places, not to the last digit.

## Layout

```
configs/base.yaml          every number that shapes a result
scripts/fetch_data.py      download the raw series
scripts/run_backtest.py    run the study, write tables and figures
src/ramp/data/             sources, on-disk store, quality checks, point-in-time panel
src/ramp/regime/           the HMM and its walk-forward use
src/ramp/backtest/         engine and look-ahead audit
src/ramp/strategies/       baselines and the regime strategy
src/ramp/analytics/        performance, block bootstrap, regime diagnostics
src/ramp/experiment.py     assembles a run from a configuration
tests/                     61 tests
results/                   tables and figures from the base run
```

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Data layer, HMM regimes, backtest engine, baselines, bootstrap statistics | Done |
| 2 | Better regime models (heavy-tailed regimes, rates and credit as inputs, GARCH and change-point baselines), regime-aware allocation across all seven funds with risk parity and turnover limits, Value at Risk and expected shortfall with backtests of the risk numbers, deflated Sharpe ratio and probability of backtest overfitting | Next |
| 3 | Monitoring for data and model drift, an API, a live dashboard | Planned |
| 4 | Model risk document, Docker, continuous integration | Planned |
