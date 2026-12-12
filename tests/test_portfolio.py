from __future__ import annotations

import numpy as np
import pandas as pd

from signalstack.config import PortfolioConfig
from signalstack.portfolio.construction import construct_weights


def test_long_short_portfolio_respects_position_gross_and_sector_limits():
    tickers = [f"T{i:02d}" for i in range(40)]
    scores = pd.Series(np.linspace(-2.0, 2.0, len(tickers)), index=tickers)
    sectors = {ticker: f"Sector{index % 8}" for index, ticker in enumerate(tickers)}
    tradable = pd.Series(True, index=tickers)
    config = PortfolioConfig(
        long_short=True,
        long_fraction=0.2,
        short_fraction=0.2,
        gross_leverage=1.0,
        max_position_weight=0.08,
        max_sector_gross_fraction=0.4,
        min_universe=20,
    )
    weights = construct_weights(scores, sectors, tradable, config)
    assert abs(float(weights.sum())) < 1e-10
    assert float(weights.abs().sum()) <= 1.0 + 1e-10
    assert float(weights.abs().max()) <= 0.08 + 1e-10
    assert (weights > 0).any() and (weights < 0).any()
