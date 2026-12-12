from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Universe:
    members: pd.DataFrame

    @classmethod
    def from_csv(cls, path: str | Path) -> "Universe":
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Universe file not found: {file_path}")
        frame = pd.read_csv(file_path, dtype={"ticker": "string", "sector": "string"})
        required = {"ticker", "sector"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Universe file is missing columns: {sorted(missing)}")
        frame["ticker"] = frame["ticker"].str.strip().str.upper()
        frame["sector"] = frame["sector"].fillna("Unknown").str.strip()
        frame["start_date"] = pd.to_datetime(frame["start_date"], errors="coerce") if "start_date" in frame else pd.NaT
        frame["end_date"] = pd.to_datetime(frame["end_date"], errors="coerce") if "end_date" in frame else pd.NaT
        frame = frame.dropna(subset=["ticker"]).copy()
        if frame.empty:
            raise ValueError("Universe file contains no valid tickers")
        if frame["ticker"].duplicated().any() and not (frame["start_date"].notna().any() or frame["end_date"].notna().any()):
            frame = frame.drop_duplicates(subset=["ticker"], keep="last")
        return cls(frame.reset_index(drop=True))

    @property
    def tickers(self) -> list[str]:
        return sorted(self.members["ticker"].dropna().unique().tolist())

    @property
    def sectors(self) -> dict[str, str]:
        ordered = self.members.sort_values("start_date", na_position="first")
        return ordered.drop_duplicates("ticker", keep="last").set_index("ticker")["sector"].to_dict()

    def active_mask(self, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
        mask = pd.DataFrame(False, index=dates, columns=tickers, dtype=bool)
        for row in self.members.itertuples(index=False):
            ticker = str(row.ticker)
            if ticker not in mask.columns:
                continue
            start = row.start_date if pd.notna(row.start_date) else dates.min()
            end = row.end_date if pd.notna(row.end_date) else dates.max()
            mask.loc[(mask.index >= start) & (mask.index <= end), ticker] = True
        return mask
