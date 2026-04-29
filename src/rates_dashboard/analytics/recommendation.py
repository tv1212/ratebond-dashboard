from __future__ import annotations

import numpy as np
import pandas as pd

from rates_dashboard.analytics.common import rolling_zscore
from rates_dashboard.analytics.relative_value import calc_on_off_the_run


def _latest_by_bond(market_daily: pd.DataFrame) -> pd.DataFrame:
    if market_daily.empty or "bond_code" not in market_daily.columns or "date" not in market_daily.columns:
        return pd.DataFrame()
    return market_daily.sort_values(["bond_code", "date"]).groupby("bond_code", as_index=False).tail(1)


def _safe_zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def _score_bucket(frame: pd.DataFrame, column: str, group_cols: list[str]) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return frame.groupby(group_cols, dropna=False)[column].transform(_safe_zscore).fillna(0)


def _clip_score(series: pd.Series, lower: float = -3.0, upper: float = 3.0) -> pd.Series:
    return series.replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower, upper)


def _direction_label(score: float) -> str:
    if score >= 0.75:
        return "偏多"
    if score <= -0.75:
        return "偏空"
    return "中性"


def _select_signal_column(market_daily: pd.DataFrame) -> tuple[str | None, str]:
    if "yield" in market_daily.columns and pd.to_numeric(market_daily["yield"], errors="coerce").notna().any():
        return "yield", "收益率"
    if "clean_price" in market_daily.columns and pd.to_numeric(market_daily["clean_price"], errors="coerce").notna().any():
        return "clean_price", "收盘结算价"
    return None, ""


def _format_score(value: float) -> str:
    if pd.isna(value):
        return "0.00"
    return f"{value:+.2f}"


def _bond_explanation(row: pd.Series) -> str:
    parts = []
    if row.get("momentum_score", 0) > 0.5:
        parts.append(f"动量占优({_format_score(row.get('momentum_score'))})")
    elif row.get("momentum_score", 0) < -0.5:
        parts.append(f"动量偏弱({_format_score(row.get('momentum_score'))})")
    if row.get("mean_reversion_score", 0) > 0.4:
        parts.append(f"均值回归偏便宜({_format_score(row.get('mean_reversion_score'))})")
    elif row.get("mean_reversion_score", 0) < -0.4:
        parts.append(f"均值回归偏贵({_format_score(row.get('mean_reversion_score'))})")
    if row.get("carry_score", 0) > 0.4:
        parts.append(f"持有收益代理较好({_format_score(row.get('carry_score'))})")
    if row.get("risk_score", 0) < -0.4:
        parts.append(f"波动惩罚较高({_format_score(row.get('risk_score'))})")
    return "；".join(parts) or "各分项接近中性"


def calc_relative_strength_recommendations(
    market_daily: pd.DataFrame,
    lookback: int = 120,
    momentum_window: int = 20,
    max_pairs: int = 12,
) -> dict[str, pd.DataFrame]:
    required = {"date", "bond_code", "bond_name", "bond_type", "tenor"}
    if market_daily.empty or not required.issubset(market_daily.columns):
        empty = pd.DataFrame()
        return {"scores": empty, "pairs": empty, "neutral_combos": empty}
    signal_column, signal_name = _select_signal_column(market_daily)
    if signal_column is None:
        empty = pd.DataFrame()
        return {"scores": empty, "pairs": empty, "neutral_combos": empty}

    data = market_daily.copy().sort_values(["bond_code", "date"])
    data["signal_value"] = pd.to_numeric(data[signal_column], errors="coerce")
    data = data[data["signal_value"].notna() & data["date"].notna()]
    if data.empty:
        empty = pd.DataFrame()
        return {"scores": empty, "pairs": empty, "neutral_combos": empty}
    data["duration"] = pd.to_numeric(data.get("duration", data["tenor"]), errors="coerce").fillna(
        pd.to_numeric(data["tenor"], errors="coerce")
    )
    data["turnover_amount"] = pd.to_numeric(data.get("turnover_amount", 0.0), errors="coerce").fillna(0)
    data["signal_return"] = data.groupby("bond_code")["signal_value"].diff()
    data["own_signal_zscore"] = data.groupby("bond_code")["signal_value"].transform(
        lambda s: rolling_zscore(s, lookback)
    )
    for window in (5, 20, 60):
        actual_window = max(1, min(window, lookback))
        data[f"signal_momentum_{window}"] = data.groupby("bond_code")["signal_value"].diff(actual_window)
    data["signal_momentum"] = data.groupby("bond_code")["signal_value"].diff(momentum_window)
    data["volatility"] = data.groupby("bond_code")["signal_return"].transform(
        lambda s: s.rolling(20, min_periods=5).std(ddof=0)
    )
    latest = _latest_by_bond(data).copy()
    if latest.empty:
        empty = pd.DataFrame()
        return {"scores": empty, "pairs": empty, "neutral_combos": empty}

    latest["peer_signal_zscore"] = _score_bucket(latest, "signal_value", ["bond_type", "tenor"])
    latest["type_tenor_zscore"] = _score_bucket(latest, "signal_value", ["tenor"])
    latest["term_signal_zscore"] = _score_bucket(latest, "signal_value", ["bond_type"])
    signal_direction = -1 if signal_column == "yield" else 1
    latest["momentum_score_5"] = signal_direction * _safe_zscore(latest["signal_momentum_5"]).fillna(0)
    latest["momentum_score_20"] = signal_direction * _safe_zscore(latest["signal_momentum_20"]).fillna(0)
    latest["momentum_score_60"] = signal_direction * _safe_zscore(latest["signal_momentum_60"]).fillna(0)
    latest["momentum_score"] = _clip_score(
        0.25 * latest["momentum_score_5"]
        + 0.50 * latest["momentum_score_20"]
        + 0.25 * latest["momentum_score_60"]
    )
    mean_reversion_direction = 1 if signal_column == "yield" else -1
    latest["mean_reversion_score"] = (
        latest[["own_signal_zscore", "peer_signal_zscore", "type_tenor_zscore", "term_signal_zscore"]]
        .fillna(0)
        .mean(axis=1)
        * mean_reversion_direction
    )
    latest["mean_reversion_score"] = _clip_score(latest["mean_reversion_score"])
    latest["cross_section_score"] = _clip_score(
        mean_reversion_direction
        * latest[["peer_signal_zscore", "type_tenor_zscore", "term_signal_zscore"]].fillna(0).mean(axis=1)
    )
    carry_proxy = pd.to_numeric(latest.get("yield", latest["signal_value"]), errors="coerce") / latest[
        "duration"
    ].replace(0, np.nan)
    latest["carry_score"] = _clip_score(_safe_zscore(carry_proxy).fillna(0))
    latest["liquidity_score"] = _safe_zscore(np.log1p(latest["turnover_amount"])).fillna(0)
    latest["risk_score"] = _clip_score(-_safe_zscore(latest["volatility"]).fillna(0))
    latest["relative_strength_score"] = (
        0.34 * latest["mean_reversion_score"]
        + 0.30 * latest["momentum_score"]
        + 0.18 * latest["cross_section_score"]
        + 0.10 * latest["carry_score"]
        + 0.05 * latest["liquidity_score"]
        + 0.03 * latest["risk_score"]
    )
    latest["recommendation"] = latest["relative_strength_score"].map(_direction_label)
    latest["signal_name"] = signal_name
    latest["signal_column"] = signal_column
    latest["explanation"] = latest.apply(_bond_explanation, axis=1)
    scores = latest[
        [
            "date",
            "bond_code",
            "bond_name",
            "bond_type",
            "tenor",
            "signal_name",
            "signal_column",
            "signal_value",
            "duration",
            "turnover_amount",
            "relative_strength_score",
            "momentum_score",
            "momentum_score_5",
            "momentum_score_20",
            "momentum_score_60",
            "mean_reversion_score",
            "cross_section_score",
            "carry_score",
            "liquidity_score",
            "risk_score",
            "own_signal_zscore",
            "peer_signal_zscore",
            "type_tenor_zscore",
            "term_signal_zscore",
            "signal_momentum",
            "volatility",
            "recommendation",
            "explanation",
        ]
    ].sort_values("relative_strength_score", ascending=False)

    pair_rows = []
    pair_rows.extend(_make_global_pair_rows(scores))
    pair_rows.extend(_make_pair_rows(scores, ["tenor"], "品种利差", max_pairs))
    pair_rows.extend(_make_pair_rows(scores, ["bond_type"], "期限利差", max_pairs))
    pair_rows.extend(_make_pair_rows(scores, ["bond_type", "tenor"], "同品种同期限", max_pairs))
    pair_rows.extend(_make_on_off_rows(market_daily, lookback))
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs = pairs.sort_values("pair_score", ascending=False).head(max_pairs).reset_index(drop=True)

    neutral_combos = _make_neutral_combos(pairs)
    return {"scores": scores.reset_index(drop=True), "pairs": pairs, "neutral_combos": neutral_combos}


def _make_global_pair_rows(scores: pd.DataFrame) -> list[dict]:
    if len(scores) < 2:
        return []
    ranked = scores.sort_values("relative_strength_score", ascending=False)
    long = ranked.iloc[0]
    short = ranked.iloc[-1]
    pair_score = float(long["relative_strength_score"] - short["relative_strength_score"])
    if pair_score <= 0:
        return []
    return [
        {
            "strategy": "综合强弱",
            "group": "全列表",
            "long_bond_code": long["bond_code"],
            "long_bond_name": long["bond_name"],
            "short_bond_code": short["bond_code"],
            "short_bond_name": short["bond_name"],
            "pair_score": pair_score,
            "long_score": float(long["relative_strength_score"]),
            "short_score": float(short["relative_strength_score"]),
            "long_duration": float(long["duration"]) if pd.notna(long["duration"]) else np.nan,
            "short_duration": float(short["duration"]) if pd.notna(short["duration"]) else np.nan,
            "reason": _pair_reason(long, short, "全列表综合强弱"),
            "long_explanation": long.get("explanation", ""),
            "short_explanation": short.get("explanation", ""),
        }
    ]


def _make_pair_rows(scores: pd.DataFrame, group_cols: list[str], strategy: str, max_pairs: int) -> list[dict]:
    rows = []
    for keys, group in scores.groupby(group_cols, dropna=False):
        if len(group) < 2:
            continue
        ranked = group.sort_values("relative_strength_score", ascending=False)
        long = ranked.iloc[0]
        short = ranked.iloc[-1]
        pair_score = float(long["relative_strength_score"] - short["relative_strength_score"])
        if pair_score <= 0:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append(
            {
                "strategy": strategy,
                "group": " / ".join([str(item) for item in keys]),
                "long_bond_code": long["bond_code"],
                "long_bond_name": long["bond_name"],
                "short_bond_code": short["bond_code"],
                "short_bond_name": short["bond_name"],
                "pair_score": pair_score,
                "long_score": float(long["relative_strength_score"]),
                "short_score": float(short["relative_strength_score"]),
                "long_duration": float(long["duration"]) if pd.notna(long["duration"]) else np.nan,
                "short_duration": float(short["duration"]) if pd.notna(short["duration"]) else np.nan,
                "reason": _pair_reason(long, short, strategy),
                "long_explanation": long.get("explanation", ""),
                "short_explanation": short.get("explanation", ""),
            }
        )
    return sorted(rows, key=lambda item: item["pair_score"], reverse=True)[:max_pairs]


def _make_on_off_rows(market_daily: pd.DataFrame, lookback: int) -> list[dict]:
    on_off = calc_on_off_the_run(market_daily, lookback)
    if on_off.empty:
        return []
    latest = on_off[on_off["date"] == on_off["date"].max()].copy()
    latest = latest.sort_values("spread_zscore", ascending=False).head(8)
    rows = []
    for _, row in latest.iterrows():
        if pd.isna(row.get("spread_zscore")):
            continue
        rows.append(
            {
                "strategy": "新老券",
                "group": f"{row.get('bond_type')} / {row.get('tenor')}Y",
                "long_bond_code": row.get("off_bond_code"),
                "long_bond_name": row.get("off_bond_name"),
                "short_bond_code": row.get("active_bond_code"),
                "short_bond_name": row.get("active_bond_name"),
                "pair_score": float(max(row.get("spread_zscore", 0), 0)),
                "long_score": np.nan,
                "short_score": np.nan,
                "long_duration": float(row.get("duration", np.nan)) if pd.notna(row.get("duration")) else np.nan,
                "short_duration": np.nan,
                "reason": "老券相对活跃券利差偏高，偏向买入便宜端、卖出活跃端等待利差修复。",
            }
        )
    return rows


def _pair_reason(long: pd.Series, short: pd.Series, strategy: str) -> str:
    score_gap = long.get("relative_strength_score", 0) - short.get("relative_strength_score", 0)
    details = [
        f"综合分差{_format_score(score_gap)}",
        f"多头端：{long.get('explanation', '分项接近中性')}",
        f"空头端：{short.get('explanation', '分项接近中性')}",
    ]
    if long.get("duration", 0) and short.get("duration", 0):
        details.append(
            f"久期约{float(long.get('duration')):.2f} vs {float(short.get('duration')):.2f}"
        )
    return f"{strategy}框架下，" + "；".join(details) + "。"


def _make_neutral_combos(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    combos = pairs.copy()
    combos["long_weight"] = 1.0
    duration_ratio = combos["long_duration"] / combos["short_duration"].replace(0, np.nan)
    combos["short_weight"] = -duration_ratio.fillna(1.0)
    combos["net_duration"] = combos["long_weight"] * combos["long_duration"].fillna(0) + combos[
        "short_weight"
    ] * combos["short_duration"].fillna(0)
    return combos[
        [
            "strategy",
            "group",
            "long_bond_code",
            "long_bond_name",
            "long_weight",
            "short_bond_code",
            "short_bond_name",
            "short_weight",
            "net_duration",
            "pair_score",
            "reason",
            "long_explanation",
            "short_explanation",
        ]
    ]
