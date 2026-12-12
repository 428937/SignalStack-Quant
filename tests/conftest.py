from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signalstack.data.models import MarketData


@pytest.fixture
def market_data() -> MarketData:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=320)
    tickers = [f"S{i:02d}" for i in range(30)] + ["SPY"]
    common = rng.normal(0.0002, 0.009, size=(len(dates), 1))
    idiosyncratic = rng.normal(0.0001, 0.012, size=(len(dates), len(tickers)))
    returns = common + idiosyncratic
    returns[:, -1] = rng.normal(0.0003, 0.008, size=len(dates))
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), index=dates, columns=tickers)
    open_prices = close * (1.0 + rng.normal(0.0, 0.001, size=close.shape))
    high = pd.DataFrame(np.maximum(open_prices.to_numpy(), close.to_numpy()) * 1.01, index=dates, columns=tickers)
    low = pd.DataFrame(np.minimum(open_prices.to_numpy(), close.to_numpy()) * 0.99, index=dates, columns=tickers)
    volume = pd.DataFrame(800_000.0, index=dates, columns=tickers)
    return MarketData(open_prices, high, low, close, volume)
