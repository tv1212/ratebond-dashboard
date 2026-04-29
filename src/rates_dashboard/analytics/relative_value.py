from __future__ import annotations

import pandas as pd

from rates_dashboard.analytics.common import rolling_percentile, rolling_zscore


def calc_cross_asset_spread(
    curve_daily: pd.DataFrame,
    base_curve: str,
    target_curve: str,
    tenor: float,
    lookback: int = 250,
) -> pd.DataFrame:
    required = {"curve_type", "tenor", "date", "yield"}
    if curve_daily.empty or not required.issubset(curve_daily.columns):
        return pd.DataFrame()
    pivot = curve_daily[curve_daily["curve_type"].isin([base_curve, target_curve])]
    pivot = pivot[pivot["tenor"] == float(tenor)].pivot_table(
        index="date", columns="curve_type", values="yield", aggfunc="last"
    )
    if base_curve not in pivot or target_curve not in pivot:
        return pd.DataFrame()
    result = pivot.sort_index().reset_index()
    result["spread_bp"] = (result[target_curve] - result[base_curve]) * 100
    result["zscore"] = rolling_zscore(result["spread_bp"], lookback)
    result["percentile"] = rolling_percentile(result["spread_bp"], lookback)
    return result


def calc_on_off_the_run(market_daily: pd.DataFrame, lookback: int = 120) -> pd.DataFrame:
    required = {
        "date",
        "bond_type",
        "tenor",
        "bond_code",
        "bond_name",
        "yield",
        "turnover_amount",
        "is_active",
    }
    if market_daily.empty or not required.issubset(market_daily.columns):
        return pd.DataFrame()
    data = market_daily.copy()
    data["liquidity_score"] = data["turnover_amount"].fillna(0)
    active = data[data["is_active"]].rename(
        columns={
            "bond_code": "active_bond_code",
            "bond_name": "active_bond_name",
            "yield": "active_yield",
            "turnover_amount": "active_turnover",
        }
    )
    inactive = data[~data["is_active"]].rename(
        columns={
            "bond_code": "off_bond_code",
            "bond_name": "off_bond_name",
            "yield": "off_yield",
            "turnover_amount": "off_turnover",
        }
    )
    merged = inactive.merge(
        active[["date", "bond_type", "tenor", "active_bond_code", "active_bond_name", "active_yield", "active_turnover"]],
        on=["date", "bond_type", "tenor"],
        how="inner",
    )
    merged["off_active_spread_bp"] = (merged["off_yield"] - merged["active_yield"]) * 100
    group_cols = ["bond_type", "tenor", "off_bond_code"]
    merged["spread_zscore"] = merged.groupby(group_cols)["off_active_spread_bp"].transform(
        lambda s: rolling_zscore(s, lookback)
    )
    merged["liquidity_ratio"] = merged["off_turnover"] / merged["active_turnover"].replace(0, pd.NA)
    merged["switch_signal"] = "neutral"
    merged.loc[(merged["spread_zscore"] > 1.2) & (merged["liquidity_ratio"] > 0.35), "switch_signal"] = "off-the-run cheap"
    merged.loc[merged["spread_zscore"] < -1.2, "switch_signal"] = "active rich"
    return merged.sort_values(["date", "bond_type", "tenor", "off_bond_code"])
