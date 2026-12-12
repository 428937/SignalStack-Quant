# SignalStack Quant

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Research](https://img.shields.io/badge/workflow-walk--forward%20research-purple)
![Status](https://img.shields.io/badge/status-research%20framework-orange)

**SignalStack Quant** is a modular, walk-forward quantitative equity research system. It ingests adjusted market data, creates several cross-sectional alpha features, combines them with configurable statistical stackers, builds risk-controlled portfolios, and simulates next-open execution with explicit trading frictions and capacity constraints.

The repository is designed to be a serious starting point for an independent quant researcher or a small systematic desk. It is not a claim that a profitable strategy is already present. The framework gives a researcher a disciplined process for testing whether a collection of signals has incremental, persistent, tradable predictive value.

> **Important:** This software is for research and paper trading. It is not investment advice, a broker, a live execution system, or a guarantee of returns. The default Yahoo Finance data path is not a point-in-time institutional data source. Do not interpret a backtest produced from the default data path as survivorship-bias-free or fully production-validated.

---

## Contents

- [What the system is designed to do](#what-the-system-is-designed-to-do)
- [Where an edge could come from](#where-an-edge-could-come-from)
- [Features](#features)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Data, universe, and point-in-time policy](#data-universe-and-point-in-time-policy)
- [Algorithm walkthrough](#algorithm-walkthrough)
- [Stacking methods](#stacking-methods)
- [Portfolio construction and risk](#portfolio-construction-and-risk)
- [Backtest assumptions and output](#backtest-assumptions-and-output)
- [Generate the latest signals](#generate-the-latest-signals)
- [Validation and tests](#validation-and-tests)
- [Performance expectations and limitations](#performance-expectations-and-limitations)
- [Paper-trading checklist](#paper-trading-checklist)
- [Extending the framework](#extending-the-framework)
- [References](#references)
- [License and contributions](#license-and-contributions)

## What the system is designed to do

The system follows a research-to-portfolio workflow:

1. Download or load adjusted daily OHLCV history for a configurable US equity universe and a benchmark.
2. Validate and align dates, symbols, and available observations.
3. Calculate momentum, reversal, residual momentum, volatility, trend, and optional earnings-event features.
4. Normalize features cross-sectionally and, by default, remove sector-level location effects.
5. Produce a single meta-score using one of five stacking methods.
6. Convert scores into long/short or long-only target weights.
7. Apply volatility, market-regime, drawdown, position-size, liquidity, and borrow controls.
8. Simulate orders at the next session's open and hold to the following open.
9. Deduct commissions, base slippage, square-root market impact, and short borrow expense.
10. Save reproducible daily outputs, performance statistics, stacking diagnostics, and charts.

The core design separates **alpha estimation**, **portfolio construction**, **risk controls**, and **execution assumptions**. This makes it possible to find out whether a research result comes from the signals themselves, the portfolio transformation, leverage, or an optimistic trading assumption.

## Where an edge could come from

A useful stack is not simply a large number of indicators. It can add value when its components contain partially independent information, their predictive strength changes through time, and a training process learns those differences without fitting noise.

The intended sources of incremental information are:

- Medium- and long-horizon trend persistence.
- Short-horizon reversal after temporary price pressure.
- Market-residual momentum that is less dominated by broad market exposure.
- Lower realized volatility as a cross-sectional risk/return characteristic.
- Sector-relative information rather than a portfolio that accidentally concentrates in one industry.
- Earnings-surprise drift when the researcher supplies a timestamped, point-in-time event file.
- Regime-conditioned weights when the historical relationship between signals changes across market states.

The system does **not** establish that any of those effects are currently present, large enough to cover costs, or available at the stated capacity. An actual edge must survive point-in-time data controls, walk-forward testing, multiple-testing controls, realistic costs, parameter perturbations, and paper trading.

## Features

- Python 3.11+ package with a `src/` layout, typed interfaces, structured logging, Pydantic configuration validation, and a CLI.
- Adjusted OHLCV downloader and local Parquet cache with SHA-256 integrity checks.
- Configurable ticker universe with effective start/end dates and sector labels.
- Optional timestamp-aware earnings surprise signal.
- Six technical signal families plus the event feature.
- Cross-sectional ranking, winsorization, robust scaling, and optional sector neutralization.
- Four stacking methods: normalized equal-weight, rank-IC, Ridge, ElasticNet, and regime-conditioned rank-IC.
- Walk-forward training labels that are not available to the model until their full forward-return horizon matures.
- Long/short or long-only portfolio construction, position caps, sector gross caps, and dollar-neutral side balancing.
- Volatility targeting, market trend/volatility overlays, drawdown cooldown, ADV participation limits, and short borrow costs.
- Next-open execution model with commissions, slippage, and square-root impact.
- Performance statistics, monthly returns, weight history, rank-IC history, and equity/drawdown charts.
- Unit tests for core feature, stacking, portfolio, and backtest behavior.

## Architecture

```mermaid
flowchart TD
    A[Yahoo Finance or alternate provider] --> B[Adjusted OHLCV]
    U[Universe membership and sectors] --> C[Data validation and alignment]
    B --> C
    E[Timestamped event file] --> D[Signal engine]
    C --> D
    D --> F[Cross-sectional normalization]
    F --> G[Signal stacker]
    G --> H[Target portfolio construction]
    H --> I[Risk overlays]
    I --> J[Next-open execution simulator]
    J --> K[Costs and capacity accounting]
    K --> L[Performance and attribution diagnostics]
    L --> M[CSV, JSON, PNG, daily signals]
```

### Main components

| Component | Responsibility |
|---|---|
| `data/` | Download, cache, hash, align, and describe market data and universe membership. |
| `signals/` | Compute raw features, optional events, and cross-sectional normalization. |
| `stacking/` | Build matured forward-return labels, calculate rank IC, fit meta-models, and return scores/weights. |
| `portfolio/` | Turn scores into position weights and apply portfolio-level risk controls. |
| `backtest/` | Simulate next-open orders, position drift, costs, borrow, returns, and metrics. |
| `analytics/` | Summarize stacker weights and signal rank-IC diagnostics. |
| `pipeline.py` | Connect the components for backtesting and current signal generation. |
| `cli.py` | Expose the workflow through one command-line entry point. |

## Project structure

```text
signalstack-quant/
├── .github/
│   └── workflows/
│       └── tests.yml
├── configs/
│   └── default.yaml
├── data/
│   ├── cache/
│   │   └── .gitkeep
│   ├── earnings_events.csv
│   └── universe.csv
├── examples/
│   ├── earnings_events_template.csv
│   └── universe_template.csv
├── reports/
│   ├── latest/
│   └── signals/
├── src/
│   └── signalstack/
│       ├── analytics/
│       │   └── attribution.py
│       ├── backtest/
│       │   ├── engine.py
│       │   └── metrics.py
│       ├── data/
│       │   ├── cache.py
│       │   ├── models.py
│       │   ├── universe.py
│       │   └── yahoo.py
│       ├── portfolio/
│       │   ├── construction.py
│       │   └── risk.py
│       ├── signals/
│       │   ├── engine.py
│       │   ├── events.py
│       │   ├── normalization.py
│       │   └── technical.py
│       ├── stacking/
│       │   ├── methods.py
│       │   └── targets.py
│       ├── cli.py
│       ├── config.py
│       ├── logging_config.py
│       └── pipeline.py
├── tests/
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Installation

Python 3.11 or newer is required. A clean virtual environment is recommended.

### macOS / Linux

```bash
cd signalstack-quant
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Windows Command Prompt

```bat
cd signalstack-quant
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

The `requirements.txt` file pins the direct runtime and development dependencies. `pyproject.toml` also declares package metadata and the `signalstack` command. If you change a dependency, rerun the tests and record the new environment in your research artifacts.

## Quick start

Run commands from the repository root so the relative paths in `configs/default.yaml` resolve correctly.

### 1. Download market data

```bash
python -m signalstack.cli --config configs/default.yaml download
```

This downloads adjusted OHLCV data for the tickers in `data/universe.csv`, plus the configured benchmark (`SPY` by default), and stores five Parquet files and a manifest in `data/cache/`.

### 2. Validate the cache

```bash
python -m signalstack.cli --config configs/default.yaml validate --verify-hashes
```

### 3. Run the full walk-forward backtest

```bash
python -m signalstack.cli --config configs/default.yaml backtest
```

To refresh the cached market history before the run:

```bash
python -m signalstack.cli --config configs/default.yaml backtest --refresh-data
```

### 4. Generate the latest next-session signal file

```bash
python -m signalstack.cli --config configs/default.yaml signals --refresh-data
```

The last command writes a dated file such as `reports/signals/signals_YYYYMMDD.csv`, plus `reports/signals/latest.csv`. To run the portfolio on an approximately weekly schedule, set `portfolio.rebalance_every_days: 5`; the backtest will hold the last target between scheduled rebalances while risk overlays and forced exits remain active daily.

### 5. Run tests

```bash
pytest
```

### Alternative installed command

After `pip install -e .`, the same workflow is available through the console script:

```bash
signalstack --config configs/default.yaml backtest
signalstack --config configs/default.yaml signals
```

## Configuration

All settings live in `configs/default.yaml`. Unknown keys are rejected by Pydantic, which helps catch misspelled parameter names instead of silently ignoring them.

### Data settings

| Key | Default | Meaning |
|---|---:|---|
| `start_date` | `2014-01-01` | First requested date. A long history is needed for the 252-session momentum and 200-session trend features. |
| `end_date` | `null` | Latest available date from the provider when unset. |
| `benchmark` | `SPY` | Market benchmark used for residual features and excess-return labels. |
| `universe_file` | `data/universe.csv` | Ticker, sector, and optional membership date ranges. |
| `events_file` | `data/earnings_events.csv` | Optional timestamped event observations. |
| `cache_dir` | `data/cache` | Local Parquet store and integrity manifest. |
| `min_price` | `5.0` | Minimum adjusted close price for a name to be tradable. |
| `min_adv_dollars` | `$10m` | Minimum 20-session average dollar volume. |

### Signal settings

The lookbacks are in trading sessions. `momentum_skip: 21` excludes the most recent month from the 6- and 12-month momentum calculations. `neutralize_by_sector: true` subtracts the within-sector cross-sectional mean after ranking. `winsor_quantile: 0.02` clips the lower and upper two percentiles before ranking.

### Stacking settings

| Key | Default | Meaning |
|---|---:|---|
| `method` | `ridge` | `normalized_average`, `ic_weighted`, `ridge`, `elastic_net`, or `regime_conditioned`. |
| `horizon_days` | `5` | Forward return horizon used to evaluate and train the stacker. |
| `lookback_days` | `504` | Maximum historical signal dates used for the rolling IC/model window. |
| `min_ic_observations` | `30` | Minimum matured daily rank-IC observations before a signal gets a non-zero IC estimate. |
| `min_train_days` | `126` | Minimum matured dates required before fitting a linear meta-model. |
| `retrain_every` | `5` | Refit interval in trading sessions. |
| `ridge_alpha` | `10.0` | Ridge regularization strength. |
| `elastic_net_alpha` | `0.001` | ElasticNet regularization strength. |
| `elastic_net_l1_ratio` | `0.15` | ElasticNet L1/L2 mix. |
| `random_state` | `42` | Fixed estimator seed for reproducibility. |

For early dates or insufficient training history, Ridge/ElasticNet falls back to the historical IC-weighted stacker. This fallback is explicit in code and prevents a model from being fitted on an inadequately small sample.

### Portfolio and risk settings

- `long_short`, `long_fraction`, `short_fraction`: portfolio mode and the fraction of eligible names selected on each side.
- `gross_leverage`: desired gross exposure before risk scaling.
- `max_position_weight`: single-name absolute weight cap.
- `max_sector_gross_fraction`: maximum sector gross allocation as a fraction of the long or short side budget.
- `rebalance_every_days`: rebalance schedule in trading sessions (`1` for daily, `5` for approximately weekly). Risk overlays still run daily.
- `target_volatility`: annualized forecast volatility target.
- `max_gross_leverage`: hard gross exposure ceiling after risk scaling.
- `market_below_sma_scale`: gross multiplier when the benchmark is below its slow moving average.
- `high_vol_threshold`, `high_vol_scale`: volatility regime threshold and gross multiplier.
- `drawdown_stop`, `drawdown_cooldown_days`, `drawdown_recovery_level`: portfolio stop and re-entry controls.
- `max_adv_participation`: maximum order size as a fraction of trailing average daily dollar volume.
- `borrow_annual_rate`: annualized proxy borrow charge applied to short exposure.
- `shorting_enabled`: disables short exposure in the execution engine when false. It also forces long-only target construction.
- `commission_bps`, `slippage_bps`, `impact_coefficient`: trading-cost parameters.

These defaults are conservative examples, not calibrated estimates for a particular broker, venue, security, or account. Replace them with observed execution and financing data before relying on results.

## Data, universe, and point-in-time policy

### Market data

The default adapter uses Yahoo Finance through `yfinance.download` with `auto_adjust=True` and `actions=True`. Adjusted OHLCV is used for split/dividend-adjusted price features and price-based returns. The five fields are cached separately as Parquet files. Yahoo's unofficial interface can be rate-limited, changed, or unavailable; it is a convenient free research adapter, not a contracted data service.

The cache manifest records the date range, ticker list, data-provider metadata, and SHA-256 hash for each cached file. `validate --verify-hashes` recomputes the hashes before a research run. This is a local cache-integrity check; it is not a vendor data audit or a proof that the source history is point-in-time.

The adapter is isolated in `data/yahoo.py`. To change data vendors, implement the same `MarketData` contract (`open`, `high`, `low`, `close`, `volume`) and write the result through the cache layer. Keep adjusted-price definitions consistent across providers.

### Default universe

`data/universe.csv` contains a manageable liquid-US-equity starter list with sector labels. It is a **static convenience universe**, not a historical S&P 500 or Russell membership database. Backtesting it over past years creates survivorship and membership-selection bias.

For a better historical universe, replace it with a point-in-time membership file. Supported schema:

```csv
ticker,sector,start_date,end_date
ABC,Industrials,2012-01-01,
XYZ,Financials,2012-01-01,2022-06-30
XYZ,Financials,2023-01-01,
```

A ticker can have multiple membership intervals. A blank `start_date` or `end_date` means unbounded on that side. Membership is applied by signal date. A symbol should remain in the file through its actual final trading date, including delisted names, when historical data is available.

The software can apply dated membership records, but it cannot invent historical constituents, delisting returns, or delisted-symbol price history that the provider does not supply. A real point-in-time universe and delisting-return source are required for robust survivorship-bias control.

### Earnings-event data

The optional event file has this schema:

```csv
ticker,event_date,available_at,surprise
ABC,2025-02-04,2025-02-04T21:15:00Z,1.25
```

- `ticker`: symbol in the universe.
- `event_date`: date of the event or public release.
- `available_at`: UTC timestamp at which the observation became public and usable.
- `surprise`: a standardized surprise score supplied by the researcher or data vendor.

The event feature only uses rows with `available_at` no later than the US equity regular-session close (16:00 America/New_York) on the signal date and `event_date` no later than the signal date. It applies a 30-calendar-day exponential decay constant (the implementation uses `exp(-age / 30)`). This is an event-feature input contract, not an earnings-estimate database. The user must ensure the value itself is based on information available at that timestamp and that restatements/revisions are timestamped correctly.

### Point-in-time safeguards and remaining gaps

Implemented safeguards:

- Features are calculated with trailing rolling/shifted data only.
- Momentum signals explicitly skip the most recent 21 sessions.
- Historical signal labels use the next session's open as entry and an open `horizon_days` later as exit.
- A historical label is eligible for model training only after its exit open has passed. For a signal at index position `t`, the most recent eligible training signal is at most `t - horizon_days - 1`.
- Earnings events are gated by `available_at` and `event_date`.
- Universe membership is applied by effective date.
- Backtest positions are built from a signal at close `t` and traded at open `t+1`.
- Portfolio returns run from that entry open to the next session's open.

Not solved by free Yahoo history:

- Historical constituent membership and delisted securities are not complete or guaranteed.
- Yahoo's current adjusted historical series can be revised and is not a point-in-time snapshot archive.
- Fundamentals, analyst estimates, news, and event timestamps are not sourced automatically.
- The default event file is empty; the earnings signal is unavailable until supplied with licensed, timestamped data.
- Historical borrow availability, borrow recalls, short-sale restrictions, and actual borrow rates are not represented by the constant borrow proxy.
- Intraday execution, opening-auction queue priority, halts, limit-up/limit-down states, and venue-specific fees are not modeled.

For institutional-grade historical claims, use a provider with historical security master, delisting returns, point-in-time corporate actions, and timestamped fundamentals/events.

## Algorithm walkthrough

### 1. Data ingestion and cleaning

```mermaid
flowchart TD
    A[Configured symbols and date range] --> B[Yahoo adjusted OHLCV request]
    B --> C{Usable response?}
    C -- No --> D[Raise actionable data error]
    C -- Yes --> E[Normalize dates and ticker columns]
    E --> F[Align OHLCV panels]
    F --> G[Save Parquet files]
    G --> H[Write SHA-256 manifest]
    H --> I[Universe and liquidity masks]
```

Data ingestion performs a small set of deterministic operations: uppercase tickers, normalize timestamps, sort and de-duplicate the date index, align the same date/ticker dimensions across OHLCV fields, remove symbols without usable history, and cache the resulting panels. Price and liquidity screens are applied at the signal date, not by using future observations.

### 2. Individual signal generation

All signals are daily cross-sectional features. They are not direct buy/sell instructions.

| Signal | Construction | Intended information |
|---|---|---|
| `momentum_12_1` | `close[t-21] / close[t-252] - 1` | Medium/long-term trend persistence, excluding the most recent month. |
| `momentum_6_1` | `close[t-21] / close[t-126] - 1` | Shorter medium-term momentum with the same skip period. |
| `reversal_5d` | Negative 5-session return | Short-horizon reversal / temporary price pressure. |
| `residual_momentum` | Cumulative 105-session market-residual return, shifted by 21 sessions; rolling beta is estimated from trailing data and lagged for residual calculation. | Momentum not explained by broad benchmark moves. |
| `low_volatility` | Negative 63-session annualized realized volatility | Defensive cross-sectional risk characteristic. |
| `trend_strength` | 50-session moving average divided by 200-session moving average, minus one | Trend confirmation / slower price structure. |
| `earnings_drift` | Last usable timestamped standardized surprise, exponentially decayed by event age | Post-event drift, only when a correct point-in-time event file is supplied. |

The default package intentionally avoids pretending that a web headline scraper or an untimestamped earnings calendar is a point-in-time event feed. More event types can be added by implementing the same availability-time contract.

### 3. Signal normalization, ranking, and neutralization

For each date and signal independently:

1. Remove symbols outside the active membership/liquidity mask.
2. Drop missing or non-finite observations.
3. Winsorize the cross-section at the configured lower/upper quantiles.
4. Convert raw values to cross-sectional percentile ranks centered around zero.
5. If enabled, subtract each sector's cross-sectional mean rank.
6. Scale by a robust median-absolute-deviation estimate and clip extreme normalized values.

This reduces sensitivity to incomparable raw units and isolated outliers. Sector neutralization is performed using only the current date's available cross-section. The method is cross-sectional, not a time-series standardization that uses future observations.

### 4. Stacking and meta-model layer

```mermaid
flowchart TD
    A[Normalized signal panel at date t] --> B{Configured stacking method}
    B -->|normalized_average| C[Equal weight available signals]
    B -->|ic_weighted| D[Rolling matured rank-IC]
    B -->|ridge or elastic_net| E[Walk-forward linear meta-model]
    B -->|regime_conditioned| F[Rank-IC within current regime]
    D --> G[Fallback to equal weights if IC history is weak]
    E --> H{Enough matured training dates?}
    H -- No --> G
    H -- Yes --> I[Fit scaler and regularized regression]
    F --> J[Fallback to global IC if regime sample is small]
    C --> K[Weighted cross-sectional meta-score]
    G --> K
    I --> L[Predicted cross-sectional meta-score]
    J --> K
    L --> M[Portfolio input]
    K --> M
```

The stacker estimates how much each feature should contribute. It is not fitted against the backtest's contemporaneous return. All labels are forward returns, and the maturity cutoff prevents the model from training on outcomes that have not finished by the signal date.

Details for each method are in [Stacking methods](#stacking-methods).

### 5. Portfolio construction and position sizing

The portfolio layer takes the meta-score for a date and a tradability mask. It sector-demeans and standardizes the score, selects the highest-ranked names for the long side and lowest-ranked names for the short side, and weights each side using rank strength.

For long/short mode, the long and short side budgets begin at half the requested gross leverage. A water-filling allocator enforces the per-name cap. Sector gross caps are applied, and the two sides are then balanced down to the smaller side's gross exposure to preserve approximate dollar neutrality. Therefore, actual gross exposure can be lower than the configured target when the universe is too small or concentration caps bind.

When shorting is disabled, portfolio construction becomes long-only. The backtest does not create synthetic borrow availability: the configured borrow rate is only a cost proxy.

### 6. Risk overlays and constraints

```mermaid
flowchart TD
    A[Proposed target weights] --> B[Estimate trailing covariance]
    B --> C[Volatility target and gross cap]
    C --> D{Benchmark below slow average?}
    D -- Yes --> E[Reduce gross exposure]
    D -- No --> F[Keep trend scale]
    E --> G{Benchmark volatility above threshold?}
    F --> G
    G -- Yes --> H[Apply high-volatility scale]
    G -- No --> I[Keep volatility scale]
    H --> J{Drawdown stop active?}
    I --> J
    J -- Yes --> K[Set target exposure to zero]
    J -- No --> L[Keep risk-adjusted weights]
    K --> M[Position cap]
    L --> M
    M --> N[Execution participation limit]
```

Risk controls include:

- A shrinkage covariance estimate for portfolio volatility targeting.
- A benchmark trend de-risk multiplier.
- A benchmark high-volatility multiplier.
- A hard gross-leverage ceiling.
- A single-name weight cap.
- A drawdown stop with a fixed cooldown and recovery threshold.
- A per-order ADV participation cap in the execution simulator.
- Borrow expense on short exposure.

These are risk controls, not a guarantee that losses are bounded. Gaps, halts, delistings, stale data, and liquidity shocks can all create losses beyond a simple model's expectation.

### 7. Backtest engine flow

```mermaid
flowchart TD
    A[Signal computed after close t] --> B[Target portfolio]
    B --> C[Risk-adjust target]
    C --> D[Execute at open t+1]
    D --> E[Clamp orders to ADV participation]
    E --> F[Commission + slippage + impact]
    F --> G[Hold actual weights to open t+2]
    G --> H[Calculate gross asset PnL]
    H --> I[Deduct borrow and trading costs]
    I --> J[Update equity and drifted weights]
    J --> K[Advance one session]
    K --> A
```

The backtest uses next-open-to-next-open holding-period returns. The signal at close `t` is converted into an order at open `t+1`. The resulting position is marked from open `t+1` to open `t+2`. It does not assume that a close-derived signal can fill at the same close.

The engine also tracks portfolio weight drift between rebalances. Orders are changes from drifted holdings to the risk-adjusted target, not simply the difference from yesterday's unadjusted target.

### 8. Performance attribution and diagnostics

The pipeline exports:

- Daily gross and net portfolio returns.
- Commission, base slippage, market-impact, and borrow cost series.
- Daily turnover, gross/net exposure, drawdown, forecast volatility, and risk scales.
- Target and executed weight matrices.
- Stacker weights and daily forward rank-IC by feature.
- Summary mean/median/absolute stacker weights and rank-IC statistics.
- Monthly returns and equity/drawdown charts.

The signal P&L report uses a transparent proportional score-contribution convention: each asset's realized gross P&L is allocated across signals in proportion to the absolute value of each signal's contribution to that day's meta-score, scaled by the asset's executed position. Commission, slippage, market-impact, and borrow costs are then allocated using the same daily contribution shares. The allocations add back to portfolio net P&L, but they are **not causal marginal effects**: rank transforms, correlated features, selection thresholds, sector caps, and portfolio constraints make a unique causal decomposition impossible. Treat the file as a consistent diagnostic convention, not a proof that a signal independently caused its allocated return.

## Stacking methods

### 1. Normalized average

Every available normalized feature receives the same weight on each date. For asset `i` at date `t`:

\[
S_{i,t}=\frac{\sum_k I_{i,k,t}x_{i,k,t}}{\sum_k I_{i,k,t}},
\]

where `I` is one when feature `k` is available. This is a transparent benchmark and a useful control. It is not the default assumption that all features are equally predictive.

### 2. Rank-IC weighted

For each feature and historical signal date, the system measures Spearman rank correlation between the feature cross-section and the subsequent benchmark-excess forward return cross-section. At date `t`, only observations whose full forward horizon has matured are eligible. The rolling mean rank-IC is used as a non-negative weight; weak or negative historical estimates receive zero weight, and the method falls back to equal weights if every estimate is zero.

This method is simple to inspect and adapts to changing average signal quality. Its weakness is estimation noise: short histories, correlated signals, and non-stationary regimes can make rank-IC estimates unstable.

### 3. Ridge / ElasticNet meta-model

The meta-model pools historical cross-sectional observations. The input is the normalized signal vector for a ticker at a historical signal date. The target is the cross-sectional rank of that ticker's future benchmark-excess open-to-open return. Features are standardized inside the training pipeline, then fit with Ridge or ElasticNet regularization.

At each signal date:

- Identify historical signal dates with fully matured forward labels.
- Restrict to the most recent `lookback_days` eligible signal dates.
- Require at least `min_train_days` eligible dates and a minimum number of usable ticker samples.
- Fit/re-fit every `retrain_every` sessions.
- Predict the current cross-section from current signals only.
- Fall back to IC weights before the first valid fit or when training data is insufficient.

Ridge stabilizes correlated inputs by shrinking coefficients. ElasticNet adds sparse selection pressure. Neither method removes the need for an outer walk-forward test, parameter stability checks, and a separate holdout period.

### 4. Regime-conditioned stacking

The current regime is classified from trailing benchmark trend and realized volatility:

- `risk_on`: benchmark above its slow moving average and volatility below the high-vol threshold.
- `risk_off`: benchmark below its slow moving average and not classified as high volatility.
- `high_volatility`: benchmark realized volatility above the configured threshold.
- `unknown`: insufficient historical regime data.

Rank-IC estimates are calculated using matured historical observations in the same regime. If the regime-specific sample is too small, the stacker falls back to global matured IC history. This avoids fitting an entirely separate noisy model for every short-lived state.

## Backtest assumptions and output

The backtest report is written to `reports/latest/`.

| File | Contents |
|---|---|
| `performance.json` | CAGR, volatility, Sharpe, Sortino, drawdown, turnover, costs, beta, alpha, and capacity diagnostics. |
| `daily_returns.csv` | Daily gross/net returns, costs, exposure, turnover, equity, drawdown, risk diagnostics, and capacity flags. |
| `monthly_returns.csv` | Compounded monthly net returns. |
| `target_weights.csv` | Desired weights generated from each signal date. |
| `executed_weights.csv` | Actual weights after risk controls and participation constraints. |
| `stacking_weights.csv` | Daily feature weights or normalized model coefficients. |
| `meta_scores.csv` | Combined score panel. |
| `daily_rank_ic.csv` | Historical daily Spearman rank-IC observations. |
| `signal_weight_summary.csv` | Summary feature weights and rank-IC diagnostics. |
| `signal_attribution_daily.csv` | Daily gross P&L and allocated trading/borrow costs by signal. |
| `signal_attribution_summary.csv` | Aggregated signal-level gross and net P&L contribution. |
| `equity_curve.png` | Net compounded equity curve. |
| `drawdown.png` | Net drawdown series. |
| `configuration.yaml` | Exact application settings used for the run. |

### Cost model

For each rebalance, the system calculates order turnover as the sum of absolute changes in portfolio weights. It applies:

- Commission: `turnover × commission_bps / 10,000`.
- Base slippage: `turnover × slippage_bps / 10,000`.
- Market impact: a square-root participation model using estimated daily volatility, order/ADV participation, and `impact_coefficient`.
- Borrow: short gross exposure multiplied by the configured annual borrow rate divided by the annualization factor.

The cost model is a research approximation. Calibrate commissions, spread/slippage, impact coefficient, and borrow from actual fills, broker statements, and security-level liquidity. In particular, a constant borrow rate cannot represent hard-to-borrow names or recalls.

### Capacity model

For each asset, the order is capped at `max_adv_participation × ADV` notional. The unfilled amount remains as a difference between current holdings and the requested target, and the backtest flags a capacity-limited day. Impact also increases with order participation. This provides a basic capacity diagnostic, not a full order-book or market-impact model.

## Generate the latest signals

`signals` rebuilds the research objects using the latest cached or downloaded session, calculates the latest cross-sectional meta-score, constructs desired portfolio weights, and applies current market/volatility/portfolio risk overlays. It produces `reports/signals/latest.csv`.

Important operational details:

- The signal date is the latest date in the cache, not a forecast of the next calendar day.
- For daily rebalancing, the latest date is a rebalance date. For a multi-session schedule, `portfolio_signal_date` identifies the last scheduled portfolio formation date and `rebalance_due` tells the caller whether a new rebalance is scheduled on the latest signal date.
- Orders are intended for the next available session's open.
- The CSV contains desired target weights, risk-adjusted weights, ADV, and tradability flags. It does not submit orders to a broker.
- The drawdown overlay uses the most recent available report state when one exists. For a live process, persist and validate the actual paper/live portfolio state rather than relying on a stale backtest report.
- Check market-data freshness, corporate actions, ticker changes, event timestamps, and short availability before trading.

## Validation and tests

Run:

```bash
pytest
```

Tests use deterministic synthetic fixtures for software verification only. The synthetic fixtures are not used as example performance results or as evidence of alpha. They check:

- Momentum lookback alignment.
- Sector neutralization behavior.
- Forward target entry/exit indexing.
- The absence of future-price influence on an earlier IC-weighted stacker decision.
- Position, sector, gross, and dollar-neutral portfolio constraints.
- Positive transaction-cost accounting and execution timing in the backtest engine.

Run a configuration/cache validation with:

```bash
python -m signalstack.cli --config configs/default.yaml validate --verify-hashes
```

The first complete backtest downloads real provider history if no cache exists. No performance numbers are bundled because a credible result must be produced from the researcher's chosen data, universe, execution assumptions, and exact configuration rather than invented for a repository demo.

## Performance expectations and limitations

There is no honest universal expected return, Sharpe ratio, win rate, or drawdown for this framework. Signal behavior changes across assets, regimes, horizons, and market structure. A stack can degrade when it is exposed to crowded factors, when correlations rise, or when costs consume a small gross edge.

Before treating a result as evidence, investigate:

1. **Survivorship:** Replace the starter universe with a historical point-in-time universe that includes delisted names.
2. **Corporate actions:** Validate adjustment methodology and delisting proceeds. Free feeds can contain corrections or incomplete delisting histories.
3. **Point-in-time events:** Use timestamped event and fundamental data; do not backfill a modern value into historical dates.
4. **Selection bias:** Keep a final untouched holdout and account for the number of signals, parameters, and universes tested.
5. **Walk-forward behavior:** Inspect yearly and regime slices, rank-IC stability, turnover, drawdown duration, and coefficient/weight stability.
6. **Execution:** Use observed spread, fills, commissions, borrow, and impact. Do not rely on the default constant cost values as vendor quotes.
7. **Capacity:** Stress multiple NAV sizes and participation limits. A strategy can appear attractive at negligible size and fail at practical size.
8. **Parameter sensitivity:** Perturb lookbacks, thresholds, regularization, and rebalance frequency. A narrow optimum is a warning sign.
9. **Short constraints:** Validate locates, borrow availability, recalls, regulatory restrictions, and financing before using short positions.
10. **Operational reliability:** Monitor data freshness, missing symbols, stale caches, corporate actions, and model output anomalies.

The default universe and feed are appropriate for local research and pipeline development. They are not sufficient by themselves to substantiate an institutional-quality historical performance claim.

## Paper-trading checklist

Before connecting any broker or placing capital at risk:

- Replace free historical data with a validated source and record vendor timestamps/adjustment policy.
- Load point-in-time constituents, delisting returns, and point-in-time corporate actions.
- Validate the event data's timestamp and revision semantics.
- Calibrate order costs from actual fills and security-level liquidity.
- Add a persistent position/portfolio-state store and broker reconciliation.
- Independently validate target weights, order quantities, short locates, buying power, and restricted lists.
- Add order-state handling, partial-fill logic, cancel/replace rules, and trading halts.
- Add pre-trade risk limits and post-trade checks outside the alpha process.
- Run a long paper-trading period and compare predicted versus realized costs, exposures, and returns.
- Review code, data licenses, brokerage permissions, and jurisdiction-specific requirements.

## Extending the framework

### Add a new signal

1. Implement a function in `src/signalstack/signals/` that returns a date-indexed `DataFrame` with tickers as columns.
2. Add it to `build_signal_bundle` in `signals/engine.py`.
3. Ensure it only uses data available at the signal timestamp.
4. Add a focused unit test for alignment and leakage behavior.
5. Re-run all stackers and evaluate out-of-sample incremental value rather than only in-sample correlation.

### Add a different data source

Implement an adapter that returns `MarketData` with common chronological index and ticker columns for open, high, low, close, and volume. Preserve adjusted-price and timestamp semantics. Store provider metadata and input hashes in the cache manifest.

### Add a new meta-model

Extend `SignalStacker` with a new method. Keep the same matured-label cutoff, fit only on historical dates that have completed the configured horizon, and preserve a fallback for insufficient training data. Prefer regularized, explainable models first. More flexible models require larger samples and stronger nested validation.

### Improve execution realism

The next research steps are intraday spread estimates, opening-auction fills, volatility/volume-conditioned impact calibration, borrow availability, partial fills, and persistent order/position reconciliation. Those should be added as explicit modules with independent tests rather than hidden inside the signal formula.

### Suggested roadmap

- Add a vendor-backed point-in-time security master and delisting-return feed.
- Add sector/industry classifications with historical effective dates.
- Add fundamental revision histories and analyst-estimate surprise features.
- Add nested walk-forward hyperparameter selection and a final untouched holdout.
- Add block bootstrap / stationary bootstrap and multiple-testing diagnostics.
- Add risk-factor exposure constraints and a more complete covariance model.
- Add broker paper-trading integration with order-state persistence and reconciliation.
- Add monitoring for model drift, data quality, and realized-versus-expected trading costs.

## References

The framework borrows design ideas from the following foundational research and texts. These are references for methodology, not evidence that the default strategy is profitable.

- Grinold, R. C. and Kahn, R. N. — *Active Portfolio Management* (signal breadth, information coefficient, portfolio construction, and implementation shortfall concepts).
- López de Prado, M. — *Advances in Financial Machine Learning* (financial ML validation, leakage controls, and backtest-overfitting concerns).
- Jegadeesh, N. and Titman, S. — “Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency” (1993).
- Moskowitz, T. J., Ooi, Y. H. and Pedersen, L. H. — “Time Series Momentum” (2012).
- Fama, E. F. and French, K. R. — “Common Risk Factors in the Returns on Stocks and Bonds” (1993).
- Frazzini, A. and Pedersen, L. H. — “Betting Against Beta” (2014).
- Almgren, R. and Chriss, N. — “Optimal Execution of Portfolio Transactions” (2000).
- Bailey, D. H. et al. — “The Probability of Backtest Overfitting” (2017).
- White, H. — “A Reality Check for Data Snooping” (2000).

## License and contributions

This project is released under the MIT License. Contributions are welcome through issues and pull requests. For changes to signals, portfolio construction, risk, or execution, include tests and describe the information timing assumptions. Never submit a backtest result without its configuration, universe, data-source description, and cost assumptions.

---

**Research first. Validate the information set. Measure implementation. Only then consider deployment.**
