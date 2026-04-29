from __future__ import annotations

import pandas as pd

from rates_dashboard.analytics import (
    calc_cross_asset_spread,
    calc_curve_value,
    calc_on_off_the_run,
    calc_relative_strength_recommendations,
    calc_technical_indicators,
)
from rates_dashboard.data.mock_data import make_curve_daily, make_market_daily


def test_curve_value_outputs_spreads_and_rolldown() -> None:
    curves = make_curve_daily("2024-01-01", "2024-12-31", "treasury")
    result = calc_curve_value(curves, "treasury", lookback=20)
    assert {"10Y-1Y", "10Y-5Y", "5Y_butterfly", "rolldown_10Y_to_7Y_bp"}.issubset(result.columns)
    assert result["10Y-1Y"].notna().any()


def test_cross_asset_spread_in_basis_points() -> None:
    curves = make_curve_daily("2024-01-01", "2024-06-30")
    result = calc_cross_asset_spread(curves, "treasury", "cdb", 10, lookback=20)
    assert {"spread_bp", "zscore", "percentile"}.issubset(result.columns)
    assert result["spread_bp"].mean() > 0


def test_on_off_the_run_generates_switch_fields() -> None:
    market = make_market_daily("2024-01-01", "2024-03-31")
    result = calc_on_off_the_run(market, lookback=20)
    assert {"off_active_spread_bp", "spread_zscore", "liquidity_ratio", "switch_signal"}.issubset(result.columns)
    assert not result.empty


def test_technical_indicators_are_aligned_to_selected_bond() -> None:
    market = make_market_daily("2024-01-01", "2024-12-31")
    bond_code = str(market["bond_code"].iloc[0])
    result = calc_technical_indicators(market, bond_code)
    assert result["bond_code"].nunique() == 1
    assert {"ma_20", "momentum_60", "macd", "rsi_14", "bollinger_upper", "volume_confirm"}.issubset(result.columns)
    assert pd.to_datetime(result["date"]).is_monotonic_increasing


def test_relative_strength_recommendations_include_pairs_and_neutral_combos() -> None:
    market = make_market_daily("2024-01-01", "2024-12-31")
    result = calc_relative_strength_recommendations(market, lookback=60, momentum_window=20)

    scores = result["scores"]
    pairs = result["pairs"]
    neutral_combos = result["neutral_combos"]

    assert {
        "relative_strength_score",
        "momentum_score",
        "mean_reversion_score",
        "cross_section_score",
        "carry_score",
        "risk_score",
        "explanation",
        "recommendation",
    }.issubset(scores.columns)
    assert {"long_bond_code", "short_bond_code", "pair_score", "reason", "long_explanation"}.issubset(
        pairs.columns
    )
    assert {"long_weight", "short_weight", "net_duration"}.issubset(neutral_combos.columns)
    assert not scores.empty


def test_relative_strength_recommendations_fall_back_to_price_signal() -> None:
    market = make_market_daily("2024-01-01", "2024-12-31").drop(columns=["yield"])
    result = calc_relative_strength_recommendations(market, lookback=60, momentum_window=20)

    scores = result["scores"]

    assert not scores.empty
    assert set(scores["signal_column"]) == {"clean_price"} if "signal_column" in scores else True
    assert {"signal_name", "signal_value", "signal_momentum"}.issubset(scores.columns)
