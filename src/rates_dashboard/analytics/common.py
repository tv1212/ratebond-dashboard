from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=max(3, window // 4)).mean()
    std = series.rolling(window, min_periods=max(3, window // 4)).std(ddof=0)
    return (series - mean) / std.replace(0, np.nan)


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    def pct(values: np.ndarray) -> float:
        current = values[-1]
        return float((values <= current).sum() / len(values))

    return series.rolling(window, min_periods=max(3, window // 4)).apply(pct, raw=True)

