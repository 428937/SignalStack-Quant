from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class DataConfig(StrictModel):
    start_date: str = "2014-01-01"
    end_date: str | None = None
    benchmark: str = "SPY"
    universe_file: str = "data/universe.csv"
    events_file: str = "data/earnings_events.csv"
    cache_dir: str = "data/cache"
    min_price: float = 5.0
    min_adv_dollars: float = 10_000_000.0
    cache_format: Literal["parquet"] = "parquet"


class SignalConfig(StrictModel):
    momentum_skip: int = 21
    momentum_12m: int = 252
    momentum_6m: int = 126
    reversal_lookback: int = 5
    residual_lookback: int = 126
    residual_skip: int = 21
    volatility_lookback: int = 63
    trend_fast: int = 50
    trend_slow: int = 200
    adv_lookback: int = 20
    neutralize_by_sector: bool = True
    winsor_quantile: float = Field(default=0.02, ge=0.0, le=0.10)


class StackingConfig(StrictModel):
    method: Literal["normalized_average", "ic_weighted", "ridge", "elastic_net", "regime_conditioned"] = "ridge"
    horizon_days: int = Field(default=5, ge=1, le=63)
    lookback_days: int = Field(default=504, ge=63)
    min_ic_observations: int = Field(default=30, ge=5)
    min_train_days: int = Field(default=126, ge=30)
    retrain_every: int = Field(default=5, ge=1)
    ridge_alpha: float = Field(default=10.0, gt=0.0)
    elastic_net_alpha: float = Field(default=0.001, gt=0.0)
    elastic_net_l1_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    random_state: int = 42


class PortfolioConfig(StrictModel):
    long_short: bool = True
    long_fraction: float = Field(default=0.20, gt=0.0, le=0.5)
    short_fraction: float = Field(default=0.20, gt=0.0, le=0.5)
    gross_leverage: float = Field(default=1.0, gt=0.0, le=3.0)
    max_position_weight: float = Field(default=0.08, gt=0.0, le=0.25)
    max_sector_gross_fraction: float = Field(default=0.40, gt=0.0, le=1.0)
    min_universe: int = Field(default=20, ge=5)
    rebalance_every_days: int = Field(default=1, ge=1, le=63)

    @model_validator(mode="after")
    def validate_sides(self) -> "PortfolioConfig":
        if self.long_short and (self.long_fraction + self.short_fraction > 0.8):
            raise ValueError("long_fraction + short_fraction must not exceed 0.8")
        return self


class CostConfig(StrictModel):
    commission_bps: float = Field(default=0.5, ge=0.0)
    slippage_bps: float = Field(default=1.0, ge=0.0)
    impact_coefficient: float = Field(default=0.10, ge=0.0)


class RiskConfig(StrictModel):
    target_volatility: float = Field(default=0.12, gt=0.0, le=1.0)
    max_gross_leverage: float = Field(default=1.50, gt=0.0, le=5.0)
    market_below_sma_scale: float = Field(default=0.65, ge=0.0, le=1.0)
    high_vol_threshold: float = Field(default=0.35, gt=0.0)
    high_vol_scale: float = Field(default=0.50, ge=0.0, le=1.0)
    drawdown_stop: float = Field(default=-0.15, lt=0.0, gt=-1.0)
    drawdown_cooldown_days: int = Field(default=20, ge=1)
    drawdown_recovery_level: float = Field(default=-0.05, lt=0.0, gt=-1.0)
    max_adv_participation: float = Field(default=0.01, gt=0.0, le=0.25)
    borrow_annual_rate: float = Field(default=0.03, ge=0.0, le=1.0)
    shorting_enabled: bool = True
    covariance_lookback: int = Field(default=60, ge=20)
    covariance_shrinkage: float = Field(default=0.50, ge=0.0, le=1.0)


class BacktestConfig(StrictModel):
    initial_capital: float = Field(default=1_000_000.0, gt=0.0)
    annualization: int = Field(default=252, ge=200, le=366)
    risk_free_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class AppConfig(StrictModel):
    data: DataConfig = DataConfig()
    signals: SignalConfig = SignalConfig()
    stacking: StackingConfig = StackingConfig()
    portfolio: PortfolioConfig = PortfolioConfig()
    costs: CostConfig = CostConfig()
    risk: RiskConfig = RiskConfig()
    backtest: BacktestConfig = BacktestConfig()


def load_config(path: str | Path) -> tuple[AppConfig, Path]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    config = AppConfig.model_validate(raw)
    project_root = config_path.parent.parent
    return config, project_root


def resolve_project_path(project_root: Path, configured_path: str) -> Path:
    path = Path(configured_path).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()
