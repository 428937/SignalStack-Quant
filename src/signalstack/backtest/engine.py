from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from signalstack.config import AppConfig
from signalstack.data.models import MarketData
from signalstack.data.universe import Universe
from signalstack.portfolio.construction import construct_weights
from signalstack.portfolio.risk import apply_risk_overlays
from signalstack.signals.engine import SignalBundle
from signalstack.stacking.methods import StackResult
from signalstack.backtest.metrics import performance_metrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    target_weights: pd.DataFrame
    executed_weights: pd.DataFrame
    metrics: dict[str, float | int | None]


class BacktestEngine:
    def __init__(self, config: AppConfig):
        self.config = config

    def run(
        self,
        data: MarketData,
        universe: Universe,
        bundle: SignalBundle,
        stack: StackResult,
    ) -> BacktestResult:
        dates = data.dates
        tickers = [ticker for ticker in data.tickers if ticker != self.config.data.benchmark.upper()]
        target_weights = pd.DataFrame(0.0, index=dates, columns=tickers)
        portfolio_config = self.config.portfolio.model_copy(update={
            "long_short": self.config.portfolio.long_short and self.config.risk.shorting_enabled
        })
        active_target = pd.Series(0.0, index=tickers, dtype=float)
        for position, current_date in enumerate(dates):
            if position % portfolio_config.rebalance_every_days == 0:
                active_target = construct_weights(
                    stack.scores.loc[current_date].reindex(tickers),
                    universe.sectors,
                    bundle.tradable.loc[current_date].reindex(tickers),
                    portfolio_config,
                )
            active_target = active_target.where(bundle.tradable.loc[current_date].reindex(tickers).fillna(False), 0.0)
            target_weights.loc[current_date] = active_target

        daily_records: list[dict[str, float | bool]] = []
        executed_records: list[pd.Series] = []
        current_weights = pd.Series(0.0, index=tickers, dtype=float)
        equity = self.config.backtest.initial_capital
        peak_equity = equity
        stop_until = -1
        stop_latched = False
        previous_asset_returns = pd.Series(0.0, index=tickers, dtype=float)
        annualization = self.config.backtest.annualization
        opens = data.open.reindex(columns=tickers)
        close_returns = data.daily_returns.reindex(columns=tickers)
        adv = bundle.adv.reindex(columns=tickers)
        asset_vol = bundle.asset_volatility.reindex(columns=tickers)
        benchmark = self.config.data.benchmark.upper()

        for entry_position in range(1, len(dates) - 1):
            signal_position = entry_position - 1
            signal_date = dates[signal_position]
            entry_date = dates[entry_position]
            exit_date = dates[entry_position + 1]
            signal_equity_drawdown = equity / peak_equity - 1.0 if peak_equity > 0 else 0.0
            if signal_equity_drawdown <= self.config.risk.drawdown_stop:
                stop_until = max(stop_until, entry_position + self.config.risk.drawdown_cooldown_days)
                stop_latched = True
            if stop_latched and entry_position > stop_until and signal_equity_drawdown >= self.config.risk.drawdown_recovery_level:
                stop_latched = False
            stop_active = stop_latched

            drifted = current_weights.mul(1.0 + previous_asset_returns)
            drift_denominator = 1.0 + float(current_weights.dot(previous_asset_returns))
            if abs(drift_denominator) > 1e-10:
                drifted /= drift_denominator
            else:
                drifted = current_weights.copy()

            desired = target_weights.loc[signal_date].copy()
            history = close_returns.loc[:signal_date].tail(self.config.risk.covariance_lookback)
            risk_adjusted, risk_diagnostics = apply_risk_overlays(
                desired,
                float(bundle.market_trend.loc[signal_date]) if pd.notna(bundle.market_trend.loc[signal_date]) else float("nan"),
                float(bundle.market_volatility.loc[signal_date]) if pd.notna(bundle.market_volatility.loc[signal_date]) else float("nan"),
                history,
                signal_equity_drawdown,
                stop_active,
                self.config.risk,
                self.config.portfolio.max_position_weight,
                annualization,
            )

            trade_delta = risk_adjusted - drifted
            current_adv = adv.loc[signal_date].replace([np.inf, -np.inf], np.nan)
            current_adv = current_adv.where(current_adv > 0.0)
            max_trade_fraction = self.config.risk.max_adv_participation * current_adv / max(equity, 1.0)
            max_trade_fraction = max_trade_fraction.fillna(0.0)
            executed_delta = trade_delta.clip(lower=-max_trade_fraction, upper=max_trade_fraction)
            actual_weights = drifted + executed_delta
            if not self.config.risk.shorting_enabled:
                actual_weights = actual_weights.clip(lower=0.0)
            turnover = float(executed_delta.abs().sum())
            participation = (executed_delta.abs() * equity).div(current_adv.replace(0.0, np.nan))
            participation = participation.replace([np.inf, -np.inf], np.nan).fillna(0.0)

            commission_cost = turnover * self.config.costs.commission_bps / 10_000.0
            slippage_cost = turnover * self.config.costs.slippage_bps / 10_000.0
            impact_bps = self.config.costs.impact_coefficient * asset_vol.loc[signal_date].fillna(0.02) * np.sqrt(participation.clip(lower=0.0)) * 10_000.0
            impact_cost = float((executed_delta.abs() * impact_bps / 10_000.0).sum())
            short_exposure = float(actual_weights.clip(upper=0.0).abs().sum())
            borrow_cost = short_exposure * self.config.risk.borrow_annual_rate / annualization if self.config.risk.shorting_enabled else 0.0
            transaction_cost = commission_cost + slippage_cost + impact_cost

            asset_return = opens.iloc[entry_position + 1].div(opens.iloc[entry_position]).sub(1.0)
            asset_return = asset_return.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            gross_return = float(actual_weights.dot(asset_return))
            net_return = gross_return - transaction_cost - borrow_cost
            if not np.isfinite(net_return):
                logger.warning("Non-finite return on %s; replacing with zero", exit_date.date())
                net_return = 0.0
            equity *= max(0.0, 1.0 + net_return)
            peak_equity = max(peak_equity, equity)
            drawdown = equity / peak_equity - 1.0 if peak_equity > 0 else 0.0
            gross_exposure = float(actual_weights.abs().sum())
            net_exposure = float(actual_weights.sum())
            capacity_limited = bool((executed_delta.abs() + 1e-10 < trade_delta.abs()).any())
            max_participation = float(participation.max()) if not participation.empty else 0.0

            daily_records.append({
                "date": exit_date,
                "gross_return": gross_return,
                "net_return": net_return,
                "transaction_cost": transaction_cost,
                "borrow_cost": borrow_cost,
                "commission_cost": commission_cost,
                "slippage_cost": slippage_cost,
                "market_impact_cost": impact_cost,
                "turnover": turnover,
                "gross_exposure": gross_exposure,
                "net_exposure": net_exposure,
                "equity": equity,
                "drawdown": drawdown,
                "capacity_limited": capacity_limited,
                "max_participation": max_participation,
                "forecast_volatility": float(risk_diagnostics["forecast_volatility"]),
                "risk_scale": float(risk_diagnostics["combined_scale"]),
                "trend_scale": float(risk_diagnostics["trend_scale"]),
                "high_vol_scale": float(risk_diagnostics["high_vol_scale"]),
                "drawdown_stop_active": bool(risk_diagnostics["drawdown_stop_active"]),
            })
            executed_records.append(actual_weights.rename(exit_date))

            current_weights = actual_weights.copy()
            previous_asset_returns = asset_return

        if daily_records:
            daily = pd.DataFrame(daily_records).set_index("date").sort_index()
            executed_weights = pd.DataFrame(executed_records, index=daily.index)
            benchmark_returns = data.open[benchmark].div(data.open[benchmark].shift(1)).sub(1.0)
            benchmark_aligned = benchmark_returns.reindex(daily.index)
            metrics = performance_metrics(
                daily,
                benchmark_aligned,
                self.config.backtest.initial_capital,
                annualization,
                self.config.backtest.risk_free_rate,
            )
        else:
            daily = pd.DataFrame(columns=["net_return", "gross_return"])
            executed_weights = pd.DataFrame(columns=tickers)
            metrics = {"observations": 0, "initial_capital": self.config.backtest.initial_capital}
        return BacktestResult(daily, target_weights, executed_weights, metrics)
