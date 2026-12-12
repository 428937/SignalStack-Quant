from __future__ import annotations

import numpy as np
import pandas as pd


def performance_metrics(
    daily: pd.DataFrame,
    benchmark_returns: pd.Series | None,
    initial_capital: float,
    annualization: int,
    risk_free_rate: float,
) -> dict[str, float | int | None]:
    returns = daily["net_return"].dropna()
    if returns.empty:
        return {"observations": 0, "initial_capital": initial_capital}
    equity = (1.0 + returns).cumprod()
    years = len(returns) / annualization
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and equity.iloc[-1] > 0 else float("nan")
    volatility = float(returns.std(ddof=1) * np.sqrt(annualization)) if len(returns) > 1 else float("nan")
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / annualization) - 1.0
    excess = returns - daily_rf
    sharpe = float(excess.mean() / returns.std(ddof=1) * np.sqrt(annualization)) if len(returns) > 1 and returns.std(ddof=1) > 0 else float("nan")
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(annualization)) if len(downside) else float("nan")
    sortino = float((excess.mean() * annualization) / downside_deviation) if downside_deviation > 0 else float("nan")
    drawdown = equity.div(equity.cummax()).sub(1.0)
    max_drawdown = float(drawdown.min())
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < 0 else float("nan")
    metrics: dict[str, float | int | None] = {
        "observations": int(len(returns)),
        "initial_capital": float(initial_capital),
        "ending_equity_multiple": float(equity.iloc[-1]),
        "ending_equity": float(initial_capital * equity.iloc[-1]),
        "cagr": cagr,
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "win_rate": float((returns > 0).mean()),
        "average_daily_turnover": float(daily["turnover"].mean()),
        "average_gross_exposure": float(daily["gross_exposure"].mean()),
        "average_net_exposure": float(daily["net_exposure"].mean()),
        "average_transaction_cost_bps": float(daily["transaction_cost"].mean() * 10_000.0),
        "average_borrow_cost_bps": float(daily["borrow_cost"].mean() * 10_000.0),
        "average_max_participation": float(daily["max_participation"].mean()),
        "capacity_limited_days": int(daily["capacity_limited"].sum()),
    }
    if benchmark_returns is not None:
        aligned = pd.concat([returns.rename("strategy"), benchmark_returns.rename("benchmark")], axis=1).dropna()
        if len(aligned) > 2 and aligned["benchmark"].var(ddof=1) > 0:
            beta = float(aligned["strategy"].cov(aligned["benchmark"]) / aligned["benchmark"].var(ddof=1))
            alpha = float((aligned["strategy"].mean() - beta * aligned["benchmark"].mean()) * annualization)
            active = aligned["strategy"] - aligned["benchmark"]
            tracking_error = float(active.std(ddof=1) * np.sqrt(annualization))
            information_ratio = float(active.mean() * annualization / tracking_error) if tracking_error > 0 else float("nan")
        else:
            beta, alpha, information_ratio = float("nan"), float("nan"), float("nan")
        metrics.update({"benchmark_beta": beta, "annualized_alpha_arithmetic": alpha, "information_ratio": information_ratio})
    return metrics


def monthly_returns(daily_returns: pd.Series) -> pd.DataFrame:
    frame = daily_returns.dropna().to_frame("return")
    if frame.empty:
        return pd.DataFrame()
    monthly = (1.0 + frame["return"]).resample("ME").prod() - 1.0
    return monthly.to_frame("return")
