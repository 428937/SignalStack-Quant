from __future__ import annotations

import pandas as pd


def forward_open_to_open_returns(open_prices: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    entry = open_prices.shift(-1)
    exit_price = open_prices.shift(-(horizon_days + 1))
    return exit_price.div(entry).sub(1.0)


def classify_market_regime(market_trend: pd.Series, market_volatility: pd.Series, high_vol_threshold: float) -> pd.Series:
    labels = pd.Series("risk_on", index=market_trend.index, dtype="object")
    labels.loc[market_trend < 0.0] = "risk_off"
    labels.loc[market_volatility >= high_vol_threshold] = "high_volatility"
    labels.loc[market_trend.isna() | market_volatility.isna()] = "unknown"
    return labels.rename("regime")
