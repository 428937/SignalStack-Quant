from __future__ import annotations

import logging
from datetime import date
from typing import Iterable

import pandas as pd

from signalstack.data.cache import save_market_data
from signalstack.data.models import MarketData

logger = logging.getLogger(__name__)


def _field_frame(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        levels = [raw.columns.get_level_values(i) for i in range(raw.columns.nlevels)]
        field_level = next((i for i, values in enumerate(levels) if field in set(values)), None)
        if field_level is None:
            raise ValueError(f"Yahoo response does not contain {field}")
        frame = raw.xs(field, axis=1, level=field_level, drop_level=True)
        if isinstance(frame, pd.Series):
            frame = frame.to_frame(name=tickers[0])
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(-1)
    else:
        if field not in raw.columns:
            raise ValueError(f"Yahoo response does not contain {field}")
        frame = raw[[field]].copy()
        if len(tickers) == 1:
            frame.columns = tickers
        else:
            raise ValueError("Unexpected single-level Yahoo response for multiple tickers")
    frame.columns = [str(column).upper() for column in frame.columns]
    return frame.reindex(columns=tickers)


def download_yahoo(
    tickers: Iterable[str],
    start: str,
    end: str | None,
    cache_dir: str,
    metadata: dict | None = None,
) -> MarketData:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is required for downloads. Install requirements.txt first.") from exc

    requested = sorted(set(str(ticker).strip().upper() for ticker in tickers if ticker))
    if not requested:
        raise ValueError("At least one ticker is required")
    logger.info("Downloading adjusted OHLCV data for %d tickers", len(requested))
    raw = yf.download(
        tickers=requested,
        start=start,
        end=end or date.today().isoformat(),
        auto_adjust=True,
        actions=True,
        group_by="column",
        progress=False,
        threads=True,
        repair=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no market data")
    raw.index = pd.to_datetime(raw.index)
    if getattr(raw.index, "tz", None) is not None:
        raw.index = raw.index.tz_localize(None)
    raw.index = raw.index.normalize()
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()

    frames = {
        key.lower(): _field_frame(raw, key, requested)
        for key in ("Open", "High", "Low", "Close", "Volume")
    }
    present = [ticker for ticker in requested if frames["close"][ticker].notna().any()]
    missing = sorted(set(requested).difference(present))
    if missing:
        logger.warning("No usable price history for %d tickers: %s", len(missing), ", ".join(missing[:15]))
    if not present:
        raise RuntimeError("No requested tickers had usable price history")
    for key in frames:
        frames[key] = frames[key][present].astype(float)
    data = MarketData(**frames)
    save_market_data(data, cache_dir, metadata={**(metadata or {}), "provider": "yfinance", "auto_adjust": True})
    return data
