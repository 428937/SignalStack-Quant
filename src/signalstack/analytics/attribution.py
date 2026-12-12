from __future__ import annotations

import numpy as np
import pandas as pd

from signalstack.signals.engine import SignalBundle
from signalstack.stacking.methods import StackResult
from signalstack.backtest.engine import BacktestResult
from signalstack.data.models import MarketData


def stacking_diagnostics(stack: StackResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    weight_summary = pd.DataFrame({
        "mean_weight": stack.weights.mean(axis=0),
        "median_weight": stack.weights.median(axis=0),
        "weight_std": stack.weights.std(axis=0),
        "mean_absolute_weight": stack.weights.abs().mean(axis=0),
        "mean_rank_ic": stack.rank_ic.mean(axis=0),
        "rank_ic_std": stack.rank_ic.std(axis=0),
        "positive_rank_ic_fraction": (stack.rank_ic > 0).mean(axis=0),
    }).sort_values("mean_absolute_weight", ascending=False)
    return weight_summary, stack.rank_ic.copy()


def signal_pnl_attribution(
    result: BacktestResult,
    stack: StackResult,
    bundle: SignalBundle,
    data: MarketData,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(bundle.signals)
    records: list[dict[str, object]] = []
    returns = data.open.div(data.open.shift(1)).sub(1.0)
    for return_date, position_weights in result.executed_weights.iterrows():
        try:
            return_position = data.dates.get_loc(return_date)
        except KeyError:
            continue
        signal_position = return_position - 2
        if signal_position < 0:
            continue
        signal_date = data.dates[signal_position]
        active_tickers = position_weights.index
        asset_returns = returns.loc[return_date].reindex(active_tickers).fillna(0.0).to_numpy(dtype=float)
        actual_weights = position_weights.to_numpy(dtype=float)
        asset_pnl = actual_weights * asset_returns
        attribution_matrix = np.zeros((len(active_tickers), len(names)), dtype=float)
        for column, name in enumerate(names):
            model_weight = stack.weights.at[signal_date, name] if name in stack.weights.columns else np.nan
            if pd.isna(model_weight):
                continue
            feature_values = bundle.signals[name].loc[signal_date].reindex(active_tickers).fillna(0.0).to_numpy(dtype=float)
            attribution_matrix[:, column] = np.abs(float(model_weight) * feature_values) * np.abs(actual_weights)
        row_totals = attribution_matrix.sum(axis=1)
        allocated_asset_pnl = np.zeros_like(attribution_matrix)
        valid_rows = row_totals > 1e-12
        if valid_rows.any():
            allocated_asset_pnl[valid_rows] = (
                attribution_matrix[valid_rows] / row_totals[valid_rows, None]
            ) * asset_pnl[valid_rows, None]
        gross_by_signal = allocated_asset_pnl.sum(axis=0)
        allocation_totals = attribution_matrix.sum(axis=0)
        total_allocation = float(allocation_totals.sum())
        if total_allocation > 1e-12:
            cost_shares = allocation_totals / total_allocation
        else:
            gross_by_signal = np.zeros(len(names), dtype=float)
            cost_shares = np.zeros(len(names), dtype=float)
        unattributed_share = max(0.0, 1.0 - float(cost_shares.sum()))
        cost_fields = {
            "commission_cost": float(result.daily.at[return_date, "commission_cost"]),
            "slippage_cost": float(result.daily.at[return_date, "slippage_cost"]),
            "market_impact_cost": float(result.daily.at[return_date, "market_impact_cost"]),
            "borrow_cost": float(result.daily.at[return_date, "borrow_cost"]),
        }
        for column, name in enumerate(names):
            share = float(cost_shares[column])
            allocated_costs = {key: value * share for key, value in cost_fields.items()}
            records.append({
                "date": return_date,
                "signal": name,
                "gross_pnl": float(gross_by_signal[column]),
                **allocated_costs,
                "net_pnl": float(gross_by_signal[column] - sum(allocated_costs.values())),
            })
        if unattributed_share > 1e-12:
            allocated_costs = {key: value * unattributed_share for key, value in cost_fields.items()}
            unattributed_gross = float(asset_pnl.sum() - gross_by_signal.sum())
            records.append({
                "date": return_date,
                "signal": "unattributed",
                "gross_pnl": unattributed_gross,
                **allocated_costs,
                "net_pnl": float(unattributed_gross - sum(allocated_costs.values())),
            })

    daily_attribution = pd.DataFrame(records)
    if daily_attribution.empty:
        return daily_attribution, pd.DataFrame()
    summary = daily_attribution.groupby("signal", as_index=False)[
        ["gross_pnl", "commission_cost", "slippage_cost", "market_impact_cost", "borrow_cost", "net_pnl"]
    ].sum()
    net_total = float(summary["net_pnl"].sum())
    summary["fraction_of_total_net_pnl"] = summary["net_pnl"] / net_total if abs(net_total) > 1e-12 else np.nan
    return daily_attribution, summary.sort_values("net_pnl", ascending=False)
