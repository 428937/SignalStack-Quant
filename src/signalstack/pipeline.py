from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from signalstack.analytics.attribution import signal_pnl_attribution, stacking_diagnostics
from signalstack.backtest.engine import BacktestEngine, BacktestResult
from signalstack.backtest.metrics import monthly_returns
from signalstack.config import AppConfig, resolve_project_path
from signalstack.data.cache import load_market_data
from signalstack.data.models import MarketData
from signalstack.data.universe import Universe
from signalstack.data.yahoo import download_yahoo
from signalstack.portfolio.construction import construct_weights
from signalstack.portfolio.risk import apply_risk_overlays
from signalstack.signals.engine import SignalBundle, build_signal_bundle
from signalstack.stacking.methods import SignalStacker, StackResult
from signalstack.stacking.targets import classify_market_regime

logger = logging.getLogger(__name__)


def load_universe(config: AppConfig, project_root: Path) -> Universe:
    path = resolve_project_path(project_root, config.data.universe_file)
    return Universe.from_csv(path)


def download_market_data(config: AppConfig, project_root: Path) -> MarketData:
    universe = load_universe(config, project_root)
    tickers = sorted(set(universe.tickers + [config.data.benchmark.upper()]))
    cache_dir = resolve_project_path(project_root, config.data.cache_dir)
    return download_yahoo(
        tickers=tickers,
        start=config.data.start_date,
        end=config.data.end_date,
        cache_dir=str(cache_dir),
        metadata={"universe_file": config.data.universe_file, "benchmark": config.data.benchmark},
    )


def get_market_data(config: AppConfig, project_root: Path, refresh: bool = False) -> MarketData:
    cache_dir = resolve_project_path(project_root, config.data.cache_dir)
    if refresh or not (cache_dir / "manifest.json").exists():
        return download_market_data(config, project_root)
    logger.info("Loading verified cached market data")
    return load_market_data(cache_dir, verify_hashes=True)


def build_research_objects(
    data: MarketData,
    universe: Universe,
    config: AppConfig,
    project_root: Path,
) -> tuple[SignalBundle, StackResult]:
    events_path = resolve_project_path(project_root, config.data.events_file)
    bundle = build_signal_bundle(data, universe, events_path, config)
    regimes = classify_market_regime(
        bundle.market_trend,
        bundle.market_volatility,
        config.risk.high_vol_threshold,
    )
    stack = SignalStacker(config.stacking).combine(
        bundle.signals,
        data.open,
        config.data.benchmark.upper(),
        regimes,
    )
    return bundle, stack


def _write_plots(result: BacktestResult, report_dir: Path) -> None:
    if result.daily.empty:
        return
    equity = result.daily["equity"]
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(equity.index, equity.values, linewidth=1.5)
    axis.set_title("SignalStack — Net Equity Curve")
    axis.set_ylabel("Equity (base currency)")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(report_dir / "equity_curve.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 4))
    axis.fill_between(result.daily.index, result.daily["drawdown"].values, 0.0, alpha=0.35)
    axis.set_title("Net Drawdown")
    axis.set_ylabel("Drawdown")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(report_dir / "drawdown.png", dpi=150)
    plt.close(figure)


def save_backtest_report(
    result: BacktestResult,
    stack: StackResult,
    bundle: SignalBundle,
    data: MarketData,
    config: AppConfig,
    project_root: Path,
) -> Path:
    report_dir = resolve_project_path(project_root, "reports/latest")
    report_dir.mkdir(parents=True, exist_ok=True)
    result.daily.to_csv(report_dir / "daily_returns.csv", index_label="date")
    result.target_weights.to_csv(report_dir / "target_weights.csv", index_label="signal_date")
    result.executed_weights.to_csv(report_dir / "executed_weights.csv", index_label="return_date")
    stack.weights.to_csv(report_dir / "stacking_weights.csv", index_label="signal_date")
    stack.scores.to_csv(report_dir / "meta_scores.csv", index_label="signal_date")
    weight_summary, rank_ic = stacking_diagnostics(stack)
    weight_summary.to_csv(report_dir / "signal_weight_summary.csv", index_label="signal")
    rank_ic.to_csv(report_dir / "daily_rank_ic.csv", index_label="signal_date")
    pnl_attribution, attribution_summary = signal_pnl_attribution(result, stack, bundle, data)
    pnl_attribution.to_csv(report_dir / "signal_attribution_daily.csv", index=False)
    attribution_summary.to_csv(report_dir / "signal_attribution_summary.csv", index=False)
    monthly_returns(result.daily["net_return"]).to_csv(report_dir / "monthly_returns.csv", index_label="month")
    (report_dir / "performance.json").write_text(json.dumps(result.metrics, indent=2, allow_nan=True), encoding="utf-8")
    (report_dir / "configuration.yaml").write_text(yaml.safe_dump(config.model_dump(), sort_keys=False), encoding="utf-8")
    _write_plots(result, report_dir)
    logger.info("Backtest report written to %s", report_dir)
    return report_dir


def run_backtest(config: AppConfig, project_root: Path, refresh_data: bool = False) -> tuple[BacktestResult, StackResult, Path]:
    data = get_market_data(config, project_root, refresh=refresh_data)
    universe = load_universe(config, project_root)
    bundle, stack = build_research_objects(data, universe, config, project_root)
    result = BacktestEngine(config).run(data, universe, bundle, stack)
    report_dir = save_backtest_report(result, stack, bundle, data, config, project_root)
    return result, stack, report_dir


def generate_latest_signals(
    config: AppConfig,
    project_root: Path,
    refresh_data: bool = False,
) -> Path:
    data = get_market_data(config, project_root, refresh=refresh_data)
    universe = load_universe(config, project_root)
    bundle, stack = build_research_objects(data, universe, config, project_root)
    signal_date = data.dates[-1]
    tickers = [ticker for ticker in data.tickers if ticker != config.data.benchmark.upper()]
    portfolio_config = config.portfolio.model_copy(update={
        "long_short": config.portfolio.long_short and config.risk.shorting_enabled
    })
    signal_position = len(data.dates) - 1
    rebalance_due = signal_position % portfolio_config.rebalance_every_days == 0
    portfolio_signal_position = signal_position - (signal_position % portfolio_config.rebalance_every_days)
    portfolio_signal_date = data.dates[portfolio_signal_position]
    raw_weights = construct_weights(
        stack.scores.loc[portfolio_signal_date].reindex(tickers),
        universe.sectors,
        bundle.tradable.loc[portfolio_signal_date].reindex(tickers),
        portfolio_config,
    )
    raw_weights = raw_weights.where(bundle.tradable.loc[signal_date].reindex(tickers).fillna(False), 0.0)

    current_drawdown = 0.0
    stop_active = False
    prior_report = resolve_project_path(project_root, "reports/latest/daily_returns.csv")
    if prior_report.exists():
        prior = pd.read_csv(prior_report, parse_dates=["date"])
        if not prior.empty:
            current_drawdown = float(prior.iloc[-1].get("drawdown", 0.0))
            stop_active = bool(prior.iloc[-1].get("drawdown_stop_active", False))
    risk_adjusted, diagnostics = apply_risk_overlays(
        raw_weights,
        float(bundle.market_trend.loc[signal_date]) if pd.notna(bundle.market_trend.loc[signal_date]) else float("nan"),
        float(bundle.market_volatility.loc[signal_date]) if pd.notna(bundle.market_volatility.loc[signal_date]) else float("nan"),
        data.daily_returns.reindex(columns=tickers).loc[:signal_date],
        current_drawdown,
        stop_active,
        config.risk,
        config.portfolio.max_position_weight,
        config.backtest.annualization,
    )
    output = pd.DataFrame({
        "ticker": tickers,
        "meta_score": stack.scores.loc[signal_date].reindex(tickers).to_numpy(),
        "target_weight": raw_weights.reindex(tickers).to_numpy(),
        "risk_adjusted_weight": risk_adjusted.reindex(tickers).to_numpy(),
        "adv_dollars": bundle.adv.loc[signal_date].reindex(tickers).to_numpy(),
        "tradable": bundle.tradable.loc[signal_date].reindex(tickers).fillna(False).to_numpy(),
    }).sort_values("risk_adjusted_weight", ascending=False)
    output["signal_date"] = signal_date.date().isoformat()
    output["portfolio_signal_date"] = portfolio_signal_date.date().isoformat()
    output["rebalance_due"] = rebalance_due
    output["regime"] = stack.regimes.loc[signal_date]
    output["forecast_volatility"] = diagnostics["forecast_volatility"]
    output["risk_scale"] = diagnostics["combined_scale"]
    report_dir = resolve_project_path(project_root, "reports/signals")
    report_dir.mkdir(parents=True, exist_ok=True)
    output_path = report_dir / f"signals_{signal_date:%Y%m%d}.csv"
    output.to_csv(output_path, index=False)
    latest_path = report_dir / "latest.csv"
    shutil.copy2(output_path, latest_path)
    logger.info("Latest signal file written to %s", output_path)
    return output_path
