from __future__ import annotations

import numpy as np
import pandas as pd

from signalstack.config import StackingConfig
from signalstack.stacking.methods import SignalStacker


def test_forward_open_target_enters_after_signal_date():
    dates = pd.bdate_range("2023-01-02", periods=12)
    prices = pd.DataFrame({"A": np.arange(100.0, 112.0), "SPY": np.arange(200.0, 212.0)}, index=dates)
    from signalstack.stacking.targets import forward_open_to_open_returns

    target = forward_open_to_open_returns(prices, 2)
    expected = prices["A"].iloc[3] / prices["A"].iloc[1] - 1.0
    assert np.isclose(target.loc[dates[0], "A"], expected)


def test_future_price_changes_do_not_change_past_ic_weights(market_data):
    rng = np.random.default_rng(7)
    dates = market_data.dates
    assets = [ticker for ticker in market_data.tickers if ticker != "SPY"]
    signals = {
        "momentum": pd.DataFrame(rng.normal(size=(len(dates), len(assets))), index=dates, columns=assets),
        "reversal": pd.DataFrame(rng.normal(size=(len(dates), len(assets))), index=dates, columns=assets),
    }
    regimes = pd.Series("risk_on", index=dates)
    config = StackingConfig(
        method="ic_weighted",
        horizon_days=5,
        lookback_days=80,
        min_ic_observations=5,
        min_train_days=30,
    )
    original = SignalStacker(config).combine(signals, market_data.open, "SPY", regimes)
    cutoff = dates[180]
    altered_open = market_data.open.copy()
    altered_open.loc[dates[181]:, assets] *= 1.5
    altered = SignalStacker(config).combine(signals, altered_open, "SPY", regimes)
    assert np.allclose(
        original.weights.loc[cutoff].to_numpy(dtype=float),
        altered.weights.loc[cutoff].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert np.allclose(
        original.scores.loc[cutoff].to_numpy(dtype=float),
        altered.scores.loc[cutoff].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_walk_forward_ridge_predictions_ignore_unmatured_future_prices(market_data):
    rng = np.random.default_rng(15)
    dates = market_data.dates
    assets = [ticker for ticker in market_data.tickers if ticker != "SPY"]
    signals = {
        "momentum": pd.DataFrame(rng.normal(size=(len(dates), len(assets))), index=dates, columns=assets),
        "reversal": pd.DataFrame(rng.normal(size=(len(dates), len(assets))), index=dates, columns=assets),
        "low_vol": pd.DataFrame(rng.normal(size=(len(dates), len(assets))), index=dates, columns=assets),
    }
    regimes = pd.Series("risk_on", index=dates)
    config = StackingConfig(
        method="ridge",
        horizon_days=5,
        lookback_days=80,
        min_ic_observations=5,
        min_train_days=30,
        retrain_every=5,
    )
    original = SignalStacker(config).combine(signals, market_data.open, "SPY", regimes)
    cutoff = dates[200]
    altered_open = market_data.open.copy()
    altered_open.loc[dates[201]:, assets] *= 1.35
    altered = SignalStacker(config).combine(signals, altered_open, "SPY", regimes)
    assert original.weights.loc[cutoff].notna().all()
    assert np.allclose(
        original.scores.loc[cutoff].to_numpy(dtype=float),
        altered.scores.loc[cutoff].to_numpy(dtype=float),
        equal_nan=True,
        atol=1e-10,
    )
