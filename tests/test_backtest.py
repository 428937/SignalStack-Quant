from __future__ import annotations

import numpy as np
import pandas as pd

from signalstack.backtest.engine import BacktestEngine
from signalstack.config import AppConfig
from signalstack.data.universe import Universe
from signalstack.signals.engine import SignalBundle
from signalstack.stacking.methods import StackResult


def test_backtest_charges_costs_and_executes_with_one_session_lag(market_data):
    dates = market_data.dates
    tickers = [ticker for ticker in market_data.tickers if ticker != "SPY"]
    rng = np.random.default_rng(12)
    signals = {"alpha": pd.DataFrame(rng.normal(size=(len(dates), len(tickers))), index=dates, columns=tickers)}
    scores = signals["alpha"].copy()
    weights = pd.DataFrame(1.0, index=dates, columns=["alpha"])
    empty_targets = pd.DataFrame(np.nan, index=dates, columns=tickers)
    regimes = pd.Series("risk_on", index=dates)
    stack = StackResult(scores, weights, pd.DataFrame(index=dates, columns=["alpha"]), empty_targets, regimes)
    membership = pd.DataFrame(True, index=dates, columns=market_data.tickers)
    tradable = pd.DataFrame(True, index=dates, columns=market_data.tickers)
    adv = pd.DataFrame(100_000_000.0, index=dates, columns=market_data.tickers)
    vol = pd.DataFrame(0.02, index=dates, columns=market_data.tickers)
    bundle = SignalBundle(
        signals=signals,
        market_trend=pd.Series(0.1, index=dates),
        market_volatility=pd.Series(0.15, index=dates),
        adv=adv,
        asset_volatility=vol,
        membership=membership,
        tradable=tradable,
        market_returns=market_data.daily_returns["SPY"],
    )
    members = pd.DataFrame({"ticker": tickers, "sector": [f"S{i % 6}" for i in range(len(tickers))], "start_date": pd.NaT, "end_date": pd.NaT})
    universe = Universe(members)
    config = AppConfig.model_validate({
        "data": {"benchmark": "SPY", "min_price": 1.0, "min_adv_dollars": 1.0},
        "stacking": {"method": "normalized_average"},
        "portfolio": {"min_universe": 20, "max_position_weight": 0.08},
        "risk": {"target_volatility": 0.20, "max_adv_participation": 0.05, "max_gross_leverage": 1.5},
        "backtest": {"initial_capital": 1000000.0},
    })
    result = BacktestEngine(config).run(market_data, universe, bundle, stack)
    assert not result.daily.empty
    assert (result.daily["transaction_cost"] >= 0).all()
    assert result.daily["transaction_cost"].sum() > 0
    assert result.executed_weights.index.equals(result.daily.index)
    assert result.metrics["observations"] == len(result.daily)


def test_signal_attribution_reconciles_to_portfolio_net_pnl(market_data):
    from signalstack.analytics.attribution import signal_pnl_attribution
    from signalstack.config import AppConfig
    from signalstack.data.universe import Universe
    from signalstack.signals.engine import SignalBundle
    from signalstack.stacking.methods import StackResult
    from signalstack.backtest.engine import BacktestEngine

    dates = market_data.dates
    tickers = [ticker for ticker in market_data.tickers if ticker != "SPY"]
    rng = np.random.default_rng(19)
    feature = pd.DataFrame(rng.normal(size=(len(dates), len(tickers))), index=dates, columns=tickers)
    scores = feature.copy()
    stack = StackResult(
        scores,
        pd.DataFrame(1.0, index=dates, columns=["alpha"]),
        pd.DataFrame(0.0, index=dates, columns=["alpha"]),
        pd.DataFrame(np.nan, index=dates, columns=tickers),
        pd.Series("risk_on", index=dates),
    )
    mask = pd.DataFrame(True, index=dates, columns=market_data.tickers)
    bundle = SignalBundle(
        signals={"alpha": feature},
        market_trend=pd.Series(0.1, index=dates),
        market_volatility=pd.Series(0.15, index=dates),
        adv=pd.DataFrame(100_000_000.0, index=dates, columns=market_data.tickers),
        asset_volatility=pd.DataFrame(0.02, index=dates, columns=market_data.tickers),
        membership=mask,
        tradable=mask,
        market_returns=market_data.daily_returns["SPY"],
    )
    universe = Universe(pd.DataFrame({
        "ticker": tickers,
        "sector": [f"S{i % 6}" for i in range(len(tickers))],
        "start_date": pd.NaT,
        "end_date": pd.NaT,
    }))
    config = AppConfig.model_validate({
        "data": {"benchmark": "SPY"},
        "portfolio": {"min_universe": 20},
        "risk": {"target_volatility": 0.20, "max_adv_participation": 0.05},
    })
    result = BacktestEngine(config).run(market_data, universe, bundle, stack)
    daily_attribution, _ = signal_pnl_attribution(result, stack, bundle, market_data)
    reconstructed = daily_attribution.groupby("date")["net_pnl"].sum().reindex(result.daily.index)
    assert np.allclose(reconstructed.to_numpy(), result.daily["net_return"].to_numpy(), atol=1e-10)
