from __future__ import annotations

import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_earnings_drift(path: str | Path, dates: pd.DatetimeIndex, tickers: list[str], decay_days: float = 30.0) -> pd.DataFrame:
    columns = ["ticker", "event_date", "available_at", "surprise"]
    empty = pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=float)
    file_path = Path(path)
    if not file_path.exists():
        logger.info("No event file found at %s; earnings-drift signal will remain unavailable", file_path)
        return empty
    events = pd.read_csv(file_path)
    if events.empty:
        return empty
    missing = set(columns).difference(events.columns)
    if missing:
        raise ValueError(f"Earnings event file is missing columns: {sorted(missing)}")
    events["ticker"] = events["ticker"].astype(str).str.strip().str.upper()
    events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
    events["available_at"] = pd.to_datetime(events["available_at"], errors="coerce", utc=True).dt.tz_convert(None)
    events["surprise"] = pd.to_numeric(events["surprise"], errors="coerce")
    events = events.dropna(subset=["ticker", "event_date", "available_at", "surprise"])
    events = events[events["ticker"].isin(tickers)].sort_values(["ticker", "available_at"])
    if events.empty:
        return empty

    for ticker, ticker_events in events.groupby("ticker", sort=False):
        records = ticker_events.reset_index(drop=True)
        available_ns = records["available_at"].to_numpy(dtype="datetime64[ns]")
        for current_date in dates:
            close_local = pd.Timestamp(current_date.date()).tz_localize(ZoneInfo("America/New_York")) + pd.Timedelta(hours=16)
            close_utc = close_local.tz_convert("UTC").tz_localize(None)
            cutoff = np.searchsorted(available_ns, np.datetime64(close_utc), side="right")
            if cutoff == 0:
                continue
            eligible = records.iloc[:cutoff]
            eligible = eligible[eligible["event_date"] <= current_date]
            if eligible.empty:
                continue
            latest = eligible.iloc[-1]
            age = max(0.0, float((current_date - latest["event_date"]).days))
            empty.at[current_date, ticker] = float(latest["surprise"]) * np.exp(-age / decay_days)
    return empty
