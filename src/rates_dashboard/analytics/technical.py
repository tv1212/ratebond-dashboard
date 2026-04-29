from __future__ import annotations

import numpy as np
import pandas as pd

from rates_dashboard.analytics.common import rolling_zscore


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_technical_indicators(
    market_daily: pd.DataFrame,
    bond_code: str,
    windows: tuple[int, int, int, int] = (20, 60, 120, 250),
) -> pd.DataFrame:
    if "bond_code" not in market_daily.columns:
        return pd.DataFrame()
    data = market_daily[market_daily["bond_code"] == bond_code].copy().sort_values("date")
    if data.empty:
        return data
    if "yield" not in data.columns:
        return data
    if "volume" not in data.columns:
        data["volume"] = 0.0
    for window in windows:
        data[f"ma_{window}"] = data["yield"].rolling(window, min_periods=max(3, window // 4)).mean()
        data[f"momentum_{window}"] = (data["yield"] - data["yield"].shift(window)) * 100
        data[f"zscore_{window}"] = rolling_zscore(data["yield"], window)
    fast = data["yield"].ewm(span=12, adjust=False).mean()
    slow = data["yield"].ewm(span=26, adjust=False).mean()
    data["macd"] = (fast - slow) * 100
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["rsi_14"] = _rsi(data["yield"], 14)
    mid = data["yield"].rolling(20, min_periods=5).mean()
    std = data["yield"].rolling(20, min_periods=5).std(ddof=0)
    data["bollinger_mid"] = mid
    data["bollinger_upper"] = mid + 2 * std
    data["bollinger_lower"] = mid - 2 * std
    data["volume_ma_20"] = data["volume"].rolling(20, min_periods=5).mean()
    data["volume_confirm"] = data["volume"] > data["volume_ma_20"]
    return data
