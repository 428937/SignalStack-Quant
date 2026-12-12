from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MarketData:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    def __post_init__(self) -> None:
        frames = (self.open, self.high, self.low, self.close, self.volume)
        base_index = self.close.index
        base_columns = self.close.columns
        for frame in frames:
            if not frame.index.equals(base_index):
                raise ValueError("All market-data fields must share the same date index")
            if not frame.columns.equals(base_columns):
                raise ValueError("All market-data fields must share the same ticker columns")
        if not base_index.is_monotonic_increasing:
            raise ValueError("Market-data index must be sorted chronologically")
        if base_index.has_duplicates:
            raise ValueError("Market-data index cannot contain duplicate dates")

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.close.index)

    @property
    def daily_returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)

    @property
    def open_to_open_returns(self) -> pd.DataFrame:
        return self.open.shift(-1).div(self.open).sub(1.0)

    def aligned(self) -> "MarketData":
        common_index = self.close.index
        common_columns = self.close.columns
        fields = [frame.reindex(index=common_index, columns=common_columns) for frame in (
            self.open, self.high, self.low, self.close, self.volume
        )]
        return MarketData(*fields)
