from __future__ import annotations

import math

import numpy as np
import pandas as pd

from signalstack.config import PortfolioConfig


def _waterfill(strengths: pd.Series, budget: float, max_weight: float) -> pd.Series:
    values = strengths.abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if values.empty or values.sum() <= 0.0 or budget <= 0.0:
        return pd.Series(0.0, index=strengths.index)
    allocation = pd.Series(0.0, index=values.index, dtype=float)
    remaining = values.index.tolist()
    remaining_budget = budget
    for _ in range(len(values) + 1):
        if not remaining or remaining_budget <= 1e-12:
            break
        active_strength = values.loc[remaining]
        if active_strength.sum() <= 0.0:
            break
        proposed = active_strength / active_strength.sum() * remaining_budget
        capped = proposed[proposed > max_weight]
        if capped.empty:
            allocation.loc[remaining] = proposed
            remaining_budget = 0.0
            break
        for ticker in capped.index:
            allocation.loc[ticker] = max_weight
            remaining_budget -= max_weight
            remaining.remove(ticker)
    return allocation


def _cap_sector_gross(weights: pd.Series, sectors: dict[str, str], maximum: float) -> pd.Series:
    output = weights.copy()
    if output.empty or maximum <= 0:
        return output
    labels = pd.Series({ticker: sectors.get(ticker, "Unknown") for ticker in output.index})
    for sector in labels.unique():
        members = labels.index[labels.eq(sector)]
        exposure = float(output.loc[members].abs().sum())
        if exposure > maximum:
            output.loc[members] *= maximum / exposure
    return output


def construct_weights(
    scores: pd.Series,
    sectors: dict[str, str],
    tradable: pd.Series,
    config: PortfolioConfig,
) -> pd.Series:
    candidates = scores.reindex(tradable.index)
    candidates = candidates.where(tradable.fillna(False).astype(bool)).dropna()
    output = pd.Series(0.0, index=scores.index, dtype=float)
    if len(candidates) < config.min_universe:
        return output

    sector_labels = pd.Series({ticker: sectors.get(ticker, "Unknown") for ticker in candidates.index})
    neutral = candidates - candidates.groupby(sector_labels).transform("mean")
    if neutral.std(ddof=0) > 1e-12:
        neutral = (neutral - neutral.mean()) / neutral.std(ddof=0)
    candidates = neutral

    if config.long_short:
        long_count = max(1, int(math.ceil(len(candidates) * config.long_fraction)))
        short_count = max(1, int(math.ceil(len(candidates) * config.short_fraction)))
        ranked = candidates.sort_values(ascending=False)
        longs = ranked.head(long_count)
        shorts = ranked.tail(short_count)
        long_strength = longs.rank(method="first", ascending=True)
        short_strength = (-shorts).rank(method="first", ascending=True)
        half_budget = config.gross_leverage / 2.0
        long_weights = _waterfill(long_strength, half_budget, config.max_position_weight)
        short_weights = _waterfill(short_strength, half_budget, config.max_position_weight)
        sector_limit = config.max_sector_gross_fraction * half_budget
        long_weights = _cap_sector_gross(long_weights, sectors, sector_limit)
        short_weights = _cap_sector_gross(short_weights, sectors, sector_limit)
        common_side_gross = min(float(long_weights.sum()), float(short_weights.sum()))
        if common_side_gross > 0:
            long_weights *= common_side_gross / max(float(long_weights.sum()), 1e-12)
            short_weights *= common_side_gross / max(float(short_weights.sum()), 1e-12)
        output.loc[long_weights.index] = long_weights
        output.loc[short_weights.index] = -short_weights
    else:
        count = max(1, int(math.ceil(len(candidates) * config.long_fraction)))
        selected = candidates.nlargest(count)
        strengths = selected.rank(method="first", ascending=True)
        weights = _waterfill(strengths, config.gross_leverage, config.max_position_weight)
        weights = _cap_sector_gross(weights, sectors, config.max_sector_gross_fraction * config.gross_leverage)
        output.loc[weights.index] = weights
    return output
