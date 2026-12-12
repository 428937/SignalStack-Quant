from __future__ import annotations

import numpy as np
import pandas as pd

from signalstack.config import RiskConfig


def forecast_portfolio_volatility(
    weights: pd.Series,
    historical_returns: pd.DataFrame,
    lookback: int,
    shrinkage: float,
    annualization: int = 252,
) -> float:
    active = weights[weights.abs() > 1e-10]
    if active.empty:
        return 0.0
    history = historical_returns.reindex(columns=active.index).tail(lookback)
    history = history.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if len(history) < 20:
        return float("nan")
    matrix = history.to_numpy(dtype=float)
    covariance = np.cov(matrix, rowvar=False, ddof=1)
    if np.ndim(covariance) == 0:
        covariance = np.array([[float(covariance)]])
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    vector = active.to_numpy(dtype=float)
    variance = float(vector @ covariance @ vector)
    return float(np.sqrt(max(variance, 0.0) * annualization))


def apply_risk_overlays(
    weights: pd.Series,
    market_trend: float,
    market_volatility: float,
    historical_returns: pd.DataFrame,
    current_drawdown: float,
    stop_active: bool,
    risk_config: RiskConfig,
    max_position_weight: float,
    annualization: int = 252,
) -> tuple[pd.Series, dict[str, float | bool]]:
    output = weights.copy()
    trend_scale = 1.0
    if np.isfinite(market_trend) and market_trend < 0.0:
        trend_scale = risk_config.market_below_sma_scale
    volatility_scale = 1.0
    if np.isfinite(market_volatility) and market_volatility >= risk_config.high_vol_threshold:
        volatility_scale = risk_config.high_vol_scale

    forecast_vol = forecast_portfolio_volatility(
        output,
        historical_returns,
        risk_config.covariance_lookback,
        risk_config.covariance_shrinkage,
        annualization,
    )
    if np.isfinite(forecast_vol) and forecast_vol > 1e-8:
        vol_target_scale = min(risk_config.max_gross_leverage, risk_config.target_volatility / forecast_vol)
    else:
        vol_target_scale = 1.0
    gross = float(output.abs().sum())
    if gross > 1e-12:
        vol_target_scale = min(vol_target_scale, risk_config.max_gross_leverage / gross)
    scale = vol_target_scale * trend_scale * volatility_scale
    if stop_active or current_drawdown <= risk_config.drawdown_stop:
        scale = 0.0
    output *= scale
    output = output.clip(lower=-max_position_weight, upper=max_position_weight)
    resulting_gross = float(output.abs().sum())
    if resulting_gross > risk_config.max_gross_leverage:
        output *= risk_config.max_gross_leverage / resulting_gross
    diagnostics: dict[str, float | bool] = {
        "forecast_volatility": forecast_vol,
        "vol_target_scale": vol_target_scale,
        "trend_scale": trend_scale,
        "high_vol_scale": volatility_scale,
        "combined_scale": scale,
        "drawdown_stop_active": bool(stop_active or current_drawdown <= risk_config.drawdown_stop),
    }
    return output, diagnostics
