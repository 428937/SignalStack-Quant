from __future__ import annotations

import pandas as pd

from signalstack.config import SignalConfig
from signalstack.data.models import MarketData


def build_technical_signals(data: MarketData, benchmark: str, config: SignalConfig) -> tuple[dict[str, pd.DataFrame], pd.Series, pd.Series, pd.DataFrame]:
    close = data.close
    returns = data.daily_returns
    if benchmark not in close.columns:
        raise ValueError(f"Benchmark {benchmark} is missing from downloaded data")

    market_returns = returns[benchmark]
    momentum_12_1 = close.shift(config.momentum_skip).div(close.shift(config.momentum_12m)).sub(1.0)
    momentum_6_1 = close.shift(config.momentum_skip).div(close.shift(config.momentum_6m)).sub(1.0)
    reversal = -close.pct_change(config.reversal_lookback, fill_method=None)

    beta = returns.rolling(config.residual_lookback, min_periods=max(40, config.residual_lookback // 2)).cov(market_returns)
    market_variance = market_returns.rolling(
        config.residual_lookback,
        min_periods=max(40, config.residual_lookback // 2),
    ).var()
    beta = beta.div(market_variance.replace(0.0, pd.NA), axis=0).shift(1)
    residual_returns = returns.sub(beta.mul(market_returns, axis=0))
    residual_momentum = residual_returns.shift(config.residual_skip).rolling(
        max(20, config.residual_lookback - config.residual_skip),
        min_periods=max(20, (config.residual_lookback - config.residual_skip) // 2),
    ).sum()

    annualized_volatility = returns.rolling(
        config.volatility_lookback,
        min_periods=max(20, config.volatility_lookback // 2),
    ).std() * (252.0 ** 0.5)
    low_volatility = -annualized_volatility

    fast_average = close.rolling(config.trend_fast, min_periods=max(20, config.trend_fast // 2)).mean()
    slow_average = close.rolling(config.trend_slow, min_periods=max(60, config.trend_slow // 2)).mean()
    trend_strength = fast_average.div(slow_average).sub(1.0)

    adv = (close * data.volume).rolling(
        config.adv_lookback,
        min_periods=max(10, config.adv_lookback // 2),
    ).mean()

    market_sma = close[benchmark].rolling(config.trend_slow, min_periods=max(60, config.trend_slow // 2)).mean()
    market_trend = close[benchmark].div(market_sma).sub(1.0).rename("market_trend")
    market_volatility = market_returns.rolling(20, min_periods=15).std().mul(252.0 ** 0.5).rename("market_volatility")

    signals = {
        "momentum_12_1": momentum_12_1,
        "momentum_6_1": momentum_6_1,
        "reversal_5d": reversal,
        "residual_momentum": residual_momentum,
        "low_volatility": low_volatility,
        "trend_strength": trend_strength,
    }
    for frame in signals.values():
        frame.replace([float("inf"), float("-inf")], pd.NA, inplace=True)
    return signals, market_trend, market_volatility, adv
