from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_cross_sectionally(
    signals: dict[str, pd.DataFrame],
    sectors: dict[str, str],
    membership: pd.DataFrame,
    neutralize_by_sector: bool = True,
    winsor_quantile: float = 0.02,
) -> dict[str, pd.DataFrame]:
    normalized: dict[str, pd.DataFrame] = {}
    for name, frame in signals.items():
        output = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns, dtype=float)
        for current_date, row in frame.iterrows():
            active = membership.loc[current_date].reindex(row.index).fillna(False).astype(bool)
            values = row.where(active).replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) < 3:
                continue
            lower = values.quantile(winsor_quantile)
            upper = values.quantile(1.0 - winsor_quantile)
            values = values.clip(lower=lower, upper=upper)
            ranks = values.rank(method="average", pct=True) - 0.5
            if neutralize_by_sector:
                groups = pd.Series({ticker: sectors.get(ticker, "Unknown") for ticker in ranks.index})
                ranks = ranks - ranks.groupby(groups).transform("mean")
            center = ranks.median()
            scale = (ranks - center).abs().median() * 1.4826
            if not np.isfinite(scale) or scale < 1e-8:
                scale = ranks.std(ddof=0)
            if not np.isfinite(scale) or scale < 1e-8:
                continue
            zscore = ((ranks - center) / scale).clip(-4.0, 4.0)
            output.loc[current_date, zscore.index] = zscore
        normalized[name] = output
    return normalized
