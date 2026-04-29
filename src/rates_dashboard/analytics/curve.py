from __future__ import annotations

from typing import Iterable, Tuple

import pandas as pd

from rates_dashboard.analytics.common import rolling_percentile, rolling_zscore


def calc_curve_value(
    curve_daily: pd.DataFrame,
    curve_type: str,
    spread_pairs: Iterable[Tuple[float, float]] = ((10, 1), (10, 5), (30, 10)),
    butterfly: Tuple[float, float, float] = (2, 5, 10),
    lookback: int = 250,
) -> pd.DataFrame:
    curve = curve_daily[curve_daily["curve_type"] == curve_type].copy()
    if curve.empty:
        return pd.DataFrame()
    wide = curve.pivot_table(index="date", columns="tenor", values="yield", aggfunc="last").sort_index()
    result = pd.DataFrame(index=wide.index)
    for long_tenor, short_tenor in spread_pairs:
        if long_tenor in wide and short_tenor in wide:
            name = f"{int(long_tenor)}Y-{int(short_tenor)}Y"
            result[name] = (wide[long_tenor] - wide[short_tenor]) * 100
            result[f"{name}_zscore"] = rolling_zscore(result[name], lookback)
            result[f"{name}_percentile"] = rolling_percentile(result[name], lookback)
    left, belly, right = butterfly
    if all(tenor in wide for tenor in butterfly):
        result[f"{int(belly)}Y_butterfly"] = (2 * wide[belly] - wide[left] - wide[right]) * 100
    if 10.0 in wide and 7.0 in wide:
        result["rolldown_10Y_to_7Y_bp"] = (wide[10.0] - wide[7.0]) * 100
    return result.reset_index()

