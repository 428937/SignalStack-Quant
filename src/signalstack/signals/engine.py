from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from signalstack.config import AppConfig
from signalstack.data.models import MarketData
from signalstack.data.universe import Universe
from signalstack.signals.events import build_earnings_drift
from signalstack.signals.normalization import normalize_cross_sectionally
from signalstack.signals.technical import build_technical_signals


@dataclass(frozen=True)
class SignalBundle:
    signals: dict[str, pd.DataFrame]
    market_trend: pd.Series
    market_volatility: pd.Series
    adv: pd.DataFrame
    asset_volatility: pd.DataFrame
    membership: pd.DataFrame
    tradable: pd.DataFrame
    market_returns: pd.Series


def build_signal_bundle(
    data: MarketData,
    universe: Universe,
    events_path: str | Path,
    config: AppConfig,
) -> SignalBundle:
    benchmark = config.data.benchmark.upper()
    raw, market_trend, market_volatility, adv = build_technical_signals(data, benchmark, config.signals)
    earnings = build_earnings_drift(events_path, data.dates, data.tickers)
    raw["earnings_drift"] = earnings

    membership = universe.active_mask(data.dates, data.tickers)
    eligible = data.close.ge(config.data.min_price) & adv.ge(config.data.min_adv_dollars)
    tradable = membership & eligible
    normalized = normalize_cross_sectionally(
        raw,
        sectors=universe.sectors,
        membership=membership & eligible,
        neutralize_by_sector=config.signals.neutralize_by_sector,
        winsor_quantile=config.signals.winsor_quantile,
    )
    normalized["earnings_drift"] = normalized["earnings_drift"].where(tradable)
    returns = data.daily_returns
    asset_volatility = returns.rolling(20, min_periods=15).std()
    market_returns = returns[benchmark].rename("benchmark_return")
    return SignalBundle(
        signals=normalized,
        market_trend=market_trend,
        market_volatility=market_volatility,
        adv=adv,
        asset_volatility=asset_volatility,
        membership=membership,
        tradable=tradable,
        market_returns=market_returns,
    )
