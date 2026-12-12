from __future__ import annotations

import numpy as np
import pandas as pd

from signalstack.config import SignalConfig
from signalstack.signals.normalization import normalize_cross_sectionally
from signalstack.signals.technical import build_technical_signals


def test_momentum_12_1_uses_only_lagged_prices(market_data):
    config = SignalConfig()
    signals, _, _, _ = build_technical_signals(market_data, "SPY", config)
    ticker = "S00"
    position = 270
    expected = market_data.close[ticker].iloc[position - 21] / market_data.close[ticker].iloc[position - 252] - 1.0
    actual = signals["momentum_12_1"].iloc[position][ticker]
    assert np.isclose(actual, expected, equal_nan=True)


def test_cross_sectional_neutralization_centers_sectors():
    dates = pd.bdate_range("2024-01-01", periods=1)
    frame = pd.DataFrame([[1.0, 2.0, 10.0, 12.0]], index=dates, columns=["A", "B", "C", "D"])
    membership = pd.DataFrame(True, index=dates, columns=frame.columns)
    normalized = normalize_cross_sectionally(
        {"test": frame},
        {"A": "one", "B": "one", "C": "two", "D": "two"},
        membership,
        neutralize_by_sector=True,
        winsor_quantile=0.0,
    )["test"]
    one = normalized.loc[dates[0], ["A", "B"]]
    two = normalized.loc[dates[0], ["C", "D"]]
    assert abs(one.mean()) < 1e-10
    assert abs(two.mean()) < 1e-10


def test_event_signal_respects_us_regular_session_availability_time(tmp_path):
    from signalstack.signals.events import build_earnings_drift

    event_file = tmp_path / "events.csv"
    event_file.write_text(
        "ticker,event_date,available_at,surprise\n"
        "AAA,2024-07-01,2024-07-01T19:00:00Z,1.0\n"
        "BBB,2024-07-01,2024-07-01T21:00:00Z,2.0\n",
        encoding="utf-8",
    )
    dates = pd.DatetimeIndex([pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02")])
    result = build_earnings_drift(event_file, dates, ["AAA", "BBB"])
    assert result.loc[dates[0], "AAA"] == 1.0
    assert pd.isna(result.loc[dates[0], "BBB"])
    assert result.loc[dates[1], "BBB"] > 0.0
