from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from signalstack.config import StackingConfig
from signalstack.stacking.targets import forward_open_to_open_returns

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StackResult:
    scores: pd.DataFrame
    weights: pd.DataFrame
    rank_ic: pd.DataFrame
    forward_targets: pd.DataFrame
    regimes: pd.Series


class SignalStacker:
    def __init__(self, config: StackingConfig):
        self.config = config

    @staticmethod
    def _daily_rank_ic(signals: dict[str, pd.DataFrame], targets: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=targets.index, columns=list(signals), dtype=float)
        for name, frame in signals.items():
            mask = frame.notna() & targets.notna()
            x_rank = frame.where(mask).rank(axis=1, method="average")
            y_rank = targets.where(mask).rank(axis=1, method="average")
            x_centered = x_rank.sub(x_rank.mean(axis=1), axis=0)
            y_centered = y_rank.sub(y_rank.mean(axis=1), axis=0)
            numerator = (x_centered * y_centered).sum(axis=1, min_count=2)
            x_norm = (x_centered.pow(2).sum(axis=1, min_count=2)).pow(0.5)
            y_norm = (y_centered.pow(2).sum(axis=1, min_count=2)).pow(0.5)
            ic = numerator.div((x_norm * y_norm).replace(0.0, np.nan))
            ic.loc[mask.sum(axis=1) < 5] = np.nan
            result[name] = ic
        return result

    @staticmethod
    def _normalize_weights(values: pd.Series, positive_only: bool = True) -> pd.Series:
        clean = values.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if positive_only:
            clean = clean.clip(lower=0.0)
        total = float(clean.abs().sum())
        if total < 1e-10:
            return pd.Series(1.0 / len(values), index=values.index)
        return clean / total

    def _ic_weights(
        self,
        rank_ic: pd.DataFrame,
        current_date_position: int,
        regime_history: pd.Series | None = None,
        current_regime: str | None = None,
    ) -> pd.Series:
        mature_end = current_date_position - self.config.horizon_days - 1
        names = rank_ic.columns
        if mature_end < 0:
            return pd.Series(1.0 / len(names), index=names)
        history = rank_ic.iloc[max(0, mature_end - self.config.lookback_days + 1): mature_end + 1]
        if regime_history is not None and current_regime not in (None, "unknown"):
            regime_filter = regime_history.reindex(history.index).eq(current_regime)
            conditioned = history.loc[regime_filter]
            if len(conditioned) >= self.config.min_ic_observations:
                history = conditioned
        mean_ic = history.mean(axis=0, skipna=True)
        observations = history.count(axis=0)
        mean_ic = mean_ic.where(observations >= self.config.min_ic_observations, 0.0)
        return self._normalize_weights(mean_ic, positive_only=True)

    @staticmethod
    def _combine_with_weights(signals: dict[str, pd.DataFrame], current_date: pd.Timestamp, weights: pd.Series) -> pd.Series:
        numerator = None
        denominator = None
        for name, frame in signals.items():
            values = frame.loc[current_date]
            weight = float(weights.get(name, 0.0))
            available = values.notna()
            contribution = values.fillna(0.0) * weight
            numerator = contribution if numerator is None else numerator.add(contribution, fill_value=0.0)
            weight_frame = available.astype(float) * weight
            denominator = weight_frame if denominator is None else denominator.add(weight_frame, fill_value=0.0)
        if numerator is None or denominator is None:
            return pd.Series(dtype=float)
        return numerator.div(denominator.replace(0.0, np.nan)).rename("meta_score")

    @staticmethod
    def _training_frame(
        feature_cube: np.ndarray,
        ranked_targets: np.ndarray,
        start_position: int,
        end_position: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        feature_slice = feature_cube[start_position:end_position + 1]
        target_slice = ranked_targets[start_position:end_position + 1]
        if feature_slice.size == 0:
            return np.empty((0, feature_cube.shape[2])), np.empty(0)
        valid = np.isfinite(target_slice) & (
            np.isfinite(feature_slice).sum(axis=2) >= min(2, feature_cube.shape[2])
        )
        if not valid.any():
            return np.empty((0, feature_cube.shape[2])), np.empty(0)
        x_train = np.nan_to_num(feature_slice[valid], nan=0.0, posinf=0.0, neginf=0.0)
        y_train = target_slice[valid]
        return x_train, y_train

    def _new_model(self) -> Pipeline:
        if self.config.method == "elastic_net":
            estimator = ElasticNet(
                alpha=self.config.elastic_net_alpha,
                l1_ratio=self.config.elastic_net_l1_ratio,
                max_iter=5000,
                random_state=self.config.random_state,
            )
        else:
            estimator = Ridge(alpha=self.config.ridge_alpha)
        return Pipeline([("scale", StandardScaler()), ("model", estimator)])

    def combine(
        self,
        signals: dict[str, pd.DataFrame],
        open_prices: pd.DataFrame,
        benchmark: str,
        regimes: pd.Series,
    ) -> StackResult:
        if not signals:
            raise ValueError("At least one signal is required for stacking")
        index = open_prices.index
        tickers = open_prices.columns
        aligned_signals = {name: frame.reindex(index=index, columns=tickers) for name, frame in signals.items()}
        targets = forward_open_to_open_returns(open_prices, self.config.horizon_days)
        if benchmark not in targets.columns:
            raise ValueError(f"Benchmark {benchmark} is missing from the forward-return panel")
        excess_targets = targets.sub(targets[benchmark], axis=0).drop(columns=[benchmark])
        aligned_signals = {name: frame.drop(columns=[benchmark], errors="ignore") for name, frame in aligned_signals.items()}
        excess_targets = excess_targets.reindex(columns=next(iter(aligned_signals.values())).columns)
        rank_ic = self._daily_rank_ic(aligned_signals, excess_targets)
        regime_series = regimes.reindex(index).fillna("unknown")
        feature_names = list(aligned_signals)
        feature_cube = np.stack([aligned_signals[name].to_numpy(dtype=float) for name in feature_names], axis=2)
        ranked_targets = (excess_targets.rank(axis=1, method="average", pct=True) - 0.5).to_numpy(dtype=float)

        score_panel = pd.DataFrame(np.nan, index=index, columns=excess_targets.columns, dtype=float)
        weight_panel = pd.DataFrame(np.nan, index=index, columns=list(aligned_signals), dtype=float)
        model: Pipeline | None = None
        last_fit_position = -10_000
        last_model_weights: pd.Series | None = None

        for position, current_date in enumerate(index):
            current_regime = str(regime_series.loc[current_date])
            method = self.config.method
            if method == "normalized_average":
                weights = pd.Series(1.0 / len(aligned_signals), index=list(aligned_signals))
                score = self._combine_with_weights(aligned_signals, current_date, weights)
            elif method == "ic_weighted":
                weights = self._ic_weights(rank_ic, position)
                score = self._combine_with_weights(aligned_signals, current_date, weights)
            elif method == "regime_conditioned":
                weights = self._ic_weights(rank_ic, position, regime_series, current_regime)
                score = self._combine_with_weights(aligned_signals, current_date, weights)
            else:
                mature_end = position - self.config.horizon_days - 1
                if mature_end >= 0 and (model is None or position - last_fit_position >= self.config.retrain_every):
                    start = max(0, mature_end - self.config.lookback_days + 1)
                    training_dates = index[start: mature_end + 1]
                    unique_training_dates = training_dates
                    if len(unique_training_dates) >= self.config.min_train_days:
                        x_train, y_train = self._training_frame(
                            feature_cube,
                            ranked_targets,
                            start,
                            mature_end,
                        )
                        if len(y_train) >= self.config.min_train_days * 5:
                            candidate = self._new_model()
                            candidate.fit(x_train, y_train)
                            model = candidate
                            last_fit_position = position
                            coefficients = pd.Series(
                                model.named_steps["model"].coef_,
                                index=list(aligned_signals),
                                dtype=float,
                            )
                            last_model_weights = self._normalize_weights(coefficients, positive_only=False)
                            logger.debug("Refit %s meta-model at %s using %d matured samples", method, current_date.date(), len(y_train))
                if model is not None:
                    current = feature_cube[position]
                    valid = np.isfinite(current).sum(axis=1) >= min(2, len(aligned_signals))
                    predicted = np.full(current.shape[0], np.nan, dtype=float)
                    if valid.any():
                        matrix = np.nan_to_num(current[valid], nan=0.0, posinf=0.0, neginf=0.0)
                        predicted[valid] = model.predict(matrix)
                    score = pd.Series(predicted, index=excess_targets.columns, name="meta_score")
                    weights = last_model_weights if last_model_weights is not None else self._ic_weights(rank_ic, position)
                else:
                    weights = self._ic_weights(rank_ic, position)
                    score = self._combine_with_weights(aligned_signals, current_date, weights)
            score_panel.loc[current_date, score.index] = score
            weight_panel.loc[current_date, weights.index] = weights

        return StackResult(
            scores=score_panel,
            weights=weight_panel,
            rank_ic=rank_ic,
            forward_targets=excess_targets,
            regimes=regime_series,
        )
