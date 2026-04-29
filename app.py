from __future__ import annotations

from datetime import date, timedelta
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from rates_dashboard.analytics import (
    calc_cross_asset_spread,
    calc_on_off_the_run,
    calc_relative_strength_recommendations,
    calc_technical_indicators,
)
from rates_dashboard.config import load_api_config, load_instrument_config
from rates_dashboard.data import load_bond_static, load_curve_daily, load_market_daily, load_trade_daily
from rates_dashboard.ui.charts import bar_chart, latest_curve_chart, line_chart


st.set_page_config(page_title="利率债交易分析看板", layout="wide")


@st.cache_data(show_spinner=False)
def cached_static() -> pd.DataFrame:
    return load_bond_static()


@st.cache_data(show_spinner=False)
def cached_market(start: date, end: date) -> pd.DataFrame:
    return load_market_daily(start, end, {})


@st.cache_data(show_spinner=False)
def cached_curves(start: date, end: date) -> pd.DataFrame:
    return load_curve_daily(start, end)


@st.cache_data(show_spinner=False)
def cached_trades(start: date, end: date) -> pd.DataFrame:
    return load_trade_daily(start, end)


def safe_sum(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns:
        return 0.0
    return float(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum())


def safe_latest(frame: pd.DataFrame, date_column: str = "date") -> pd.DataFrame:
    if frame.empty or date_column not in frame.columns:
        return pd.DataFrame()
    latest_date = frame[date_column].max()
    if pd.isna(latest_date):
        return pd.DataFrame()
    return frame[frame[date_column] == latest_date]


def parse_codes(raw: str) -> list[str]:
    return [code.strip() for code in raw.replace("\n", ",").split(",") if code.strip()]


def data_quality_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    checks = [
        ("债券代码", "bond_code"),
        ("交易日期", "date"),
        ("收益率", "yield"),
        ("收盘结算价", "clean_price"),
        ("券种", "bond_type"),
        ("期限", "tenor"),
        ("成交额", "turnover_amount"),
        ("久期", "duration"),
    ]
    for label, column in checks:
        if column not in frame.columns:
            rows.append({"字段": label, "列名": column, "状态": "缺失", "非空条数": 0, "唯一值数": 0})
            continue
        series = frame[column]
        rows.append(
            {
                "字段": label,
                "列名": column,
                "状态": "可用" if series.notna().any() else "全空",
                "非空条数": int(series.notna().sum()),
                "唯一值数": int(series.dropna().nunique()),
            }
        )
    return pd.DataFrame(rows)


def filter_bond_types(frame: pd.DataFrame, selected_types: list[str], labels: dict[str, str]) -> pd.DataFrame:
    if frame.empty or "bond_type" not in frame.columns or not selected_types:
        return frame
    selected_values = set(selected_types) | {labels.get(item, item) for item in selected_types}
    if "treasury" in selected_types:
        selected_values.update({"记账式国债", "附息国债", "储蓄国债", "国债"})
    if "policy_bank_cdb" in selected_types:
        selected_values.update({"国家开发银行", "国开债", "政策性银行债券", "政策性金融债"})
    if "policy_bank_exim" in selected_types:
        selected_values.update({"中国进出口银行", "口行债", "政策性银行债券", "政策性金融债"})
    if "policy_bank_adbc" in selected_types:
        selected_values.update({"中国农业发展银行", "农发债", "政策性银行债券", "政策性金融债"})
    if any(item.startswith("policy_bank") for item in selected_types):
        selected_values.update({"政策性银行债券", "政策性金融债", "政策银行债", "政策性银行债"})
    return frame[frame["bond_type"].isin(selected_values)].copy()


def _code_text(codes: list[str]) -> str:
    return "\n".join(codes)


def _curve_text(curve_codes: dict) -> str:
    lines = []
    for curve_type, value in curve_codes.items():
        if isinstance(value, dict):
            for tenor, code in value.items():
                if code:
                    lines.append(f"{curve_type}.{tenor}={code}")
        elif value:
            lines.append(f"{curve_type}={value}")
    return "\n".join(lines)


instrument_config = load_instrument_config()
api_config = load_api_config()
bond_type_labels = instrument_config["bond_types"]
curve_type_labels = instrument_config["curve_types"]

st.title("利率债交易分析看板")

with st.sidebar:
    st.header("数据接入")
    ths_config = api_config.get("ths", {})
    st.caption(f"当前模式：{api_config.get('mode', 'mock')}")
    st.caption(f"债券代码数：{len(ths_config.get('bond_codes', []))}")
    with st.expander("临时补充 iFinD 代码"):
        bond_code_text = st.text_area(
            "债券代码，一行一个或逗号分隔",
            value=_code_text(ths_config.get("bond_codes", [])),
            placeholder="例如：230026.IB\n240205.IB",
            height=110,
        )
        curve_code_text = st.text_area(
            "曲线代码，格式 curve.tenor=code",
            value=_curve_text(ths_config.get("curve_codes", {})),
            placeholder="例如：\ntreasury.1=...\ntreasury.10=...\ncdb.10=...",
            height=110,
        )
        if st.button("应用代码并刷新", type="primary"):
            os.environ["IFIND_BOND_CODES"] = bond_code_text
            os.environ["IFIND_CURVE_CODES"] = curve_code_text
            st.cache_data.clear()
            st.rerun()
    analysis_bond_codes = parse_codes(bond_code_text)

    st.header("筛选")
    today = date.today()
    start_date = st.date_input("开始日期", today - timedelta(days=365))
    end_date = st.date_input("结束日期", today)
    selected_bond_types = st.multiselect(
        "券种",
        options=list(bond_type_labels),
        default=list(bond_type_labels)[:2],
        format_func=lambda key: bond_type_labels.get(key, key),
    )
    selected_tenor = st.selectbox("期限", options=[1, 2, 3, 5, 7, 10, 20, 30], index=5)
    lookback = st.selectbox("回看窗口", options=[20, 60, 120, 250], index=3)

if start_date > end_date:
    st.error("开始日期不能晚于结束日期。")
    st.stop()

static = cached_static()
market = cached_market(start_date, end_date)
curves = cached_curves(start_date, end_date)
trades = cached_trades(start_date, end_date)
if analysis_bond_codes and "bond_code" in market.columns:
    market = market[market["bond_code"].isin(analysis_bond_codes)].copy()
if analysis_bond_codes and "bond_code" in trades.columns:
    trades = trades[trades["bond_code"].isin(analysis_bond_codes)].copy()
market = filter_bond_types(market, selected_bond_types, bond_type_labels)

tabs = st.tabs(["总览", "相对强弱/推荐", "跨券种利差", "新老券", "技术分析"])

with tabs[0]:
    kpi_cols = st.columns(4)
    latest_market = safe_latest(market)
    kpi_cols[0].metric("债券数量", f"{static['bond_code'].nunique():,}")
    kpi_cols[1].metric("样本成交额", f"{safe_sum(market, 'turnover_amount') / 1e8:,.1f} 亿")
    kpi_cols[2].metric("活跃券数量", f"{static['is_active'].sum():,}")
    kpi_cols[3].metric("最新交易日", str(market["date"].max()) if not market.empty else "-")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(latest_curve_chart(curves), use_container_width=True)
    with col2:
        if not latest_market.empty:
            active = latest_market[latest_market["is_active"]].copy()
            if active.empty:
                active = latest_market.copy()
            active = active.sort_values("turnover_amount", ascending=False).head(12)
            st.plotly_chart(
                bar_chart(active, "bond_name", "turnover_amount", "bond_type", "活跃券成交额"),
                use_container_width=True,
            )

    if "date" in market.columns and "turnover_amount" in market.columns:
        turnover = market.groupby("date", as_index=False)["turnover_amount"].sum()
        st.plotly_chart(line_chart(turnover, "date", "turnover_amount", "市场成交额", "成交额"), use_container_width=True)

with tabs[1]:
    recommendations = calc_relative_strength_recommendations(
        market,
        lookback=lookback,
        momentum_window=min(20, lookback),
    )
    scores = recommendations["scores"]
    pairs = recommendations["pairs"]
    neutral_combos = recommendations["neutral_combos"]

    if scores.empty:
        st.info("当前债券列表没有足够数据生成推荐。请确认债券代码、收益率字段和日期范围。")
        st.dataframe(data_quality_frame(market), use_container_width=True)
        with st.expander("排查建议"):
            st.markdown(
                "- 当前推荐至少需要 `bond_code`、`date`、`yield`、`bond_type`、`tenor`。\n"
                "- 如果只有债券代码，通常是同花顺行情指标名没有返回数据，或债券代码格式不符合接口要求。\n"
                "- 请优先用 iFinD 超级命令确认历史行情里的收益率字段名，并把它填到 `config/api.yaml` 的 `ths.requests.market_daily.indicators` 和 `field_map`。\n"
                "- 债券代码建议使用同花顺接口原始代码格式；如果终端生成的是带后缀代码，例如 `.IB`，页面里也要粘贴完整代码。"
            )
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("偏多候选", f"{(scores['recommendation'] == '偏多').sum():,}")
        col2.metric("偏空候选", f"{(scores['recommendation'] == '偏空').sum():,}")
        col3.metric("推荐组合", f"{len(pairs):,}")

        with st.expander("评分逻辑说明", expanded=True):
            st.markdown(
                "- **动量效应**：综合 5/20/60 日信号变化。收益率下行视为强，价格上行视为强。\n"
                "- **均值回归**：看自身历史分位、同券种同期限、同期限跨品种、同券种跨期限的偏离。收益率偏高视为便宜，价格偏低视为便宜。\n"
                "- **持有收益代理**：用收益率/久期近似衡量单位久期收益补偿。\n"
                "- **风险与流动性**：成交额更高略加分，近期波动更大略扣分。\n"
                "- **组合权重**：中性组合用久期近似配平，多头权重为 1，空头权重按久期比例调整。"
            )

        rank_cols = [
            "bond_code",
            "bond_name",
            "bond_type",
            "tenor",
            "signal_name",
            "signal_value",
            "relative_strength_score",
            "momentum_score",
            "mean_reversion_score",
            "cross_section_score",
            "carry_score",
            "risk_score",
            "signal_momentum",
            "recommendation",
            "explanation",
        ]
        st.subheader("单券相对强弱")
        st.dataframe(scores[rank_cols], use_container_width=True)

        component_cols = [
            "bond_name",
            "relative_strength_score",
            "momentum_score_5",
            "momentum_score_20",
            "momentum_score_60",
            "mean_reversion_score",
            "cross_section_score",
            "carry_score",
            "liquidity_score",
            "risk_score",
        ]
        st.subheader("分项评分拆解")
        st.dataframe(scores[component_cols], use_container_width=True)

        top_scores = pd.concat([scores.head(8), scores.tail(8)]).drop_duplicates("bond_code")
        st.plotly_chart(
            bar_chart(
                top_scores.sort_values("relative_strength_score"),
                "bond_name",
                "relative_strength_score",
                "recommendation",
                "单券综合评分",
            ),
            use_container_width=True,
        )

    st.subheader("多空品种推荐")
    if pairs.empty:
        st.info("当前债券列表暂未形成可比多空配对。")
    else:
        pair_cols = [
            "strategy",
            "group",
            "long_bond_code",
            "long_bond_name",
            "short_bond_code",
            "short_bond_name",
            "pair_score",
            "reason",
            "long_explanation",
            "short_explanation",
        ]
        visible_pair_cols = [column for column in pair_cols if column in pairs.columns]
        st.dataframe(pairs[visible_pair_cols], use_container_width=True)

    st.subheader("中性组合推荐")
    if neutral_combos.empty:
        st.info("当前债券列表暂未形成中性组合。")
    else:
        st.dataframe(neutral_combos, use_container_width=True)

with tabs[2]:
    col1, col2 = st.columns(2)
    with col1:
        base_curve = st.selectbox("基准曲线", options=list(curve_type_labels), index=0, format_func=lambda key: curve_type_labels.get(key, key))
    with col2:
        target_curve = st.selectbox("比较曲线", options=list(curve_type_labels), index=1, format_func=lambda key: curve_type_labels.get(key, key))
    spread = calc_cross_asset_spread(curves, base_curve, target_curve, float(selected_tenor), lookback=lookback)
    if spread.empty:
        st.info("当前筛选条件下没有跨券种利差数据。")
    else:
        st.plotly_chart(line_chart(spread, "date", "spread_bp", f"{selected_tenor}Y 跨券种利差", "bp"), use_container_width=True)
        st.plotly_chart(line_chart(spread, "date", ["zscore", "percentile"], "Z-score 与历史分位", ""), use_container_width=True)
        st.dataframe(spread.tail(20), use_container_width=True)

with tabs[3]:
    on_off = calc_on_off_the_run(market, lookback=lookback)
    if on_off.empty:
        st.info("当前筛选条件下没有新老券数据。")
    else:
        latest = on_off[on_off["date"] == on_off["date"].max()].copy()
        st.plotly_chart(
            bar_chart(
                latest.sort_values("off_active_spread_bp", ascending=False).head(20),
                "off_bond_name",
                "off_active_spread_bp",
                "bond_type",
                "最新新老券利差",
            ),
            use_container_width=True,
        )
        st.dataframe(
            latest[
                [
                    "bond_type",
                    "tenor",
                    "active_bond_name",
                    "off_bond_name",
                    "off_active_spread_bp",
                    "spread_zscore",
                    "liquidity_ratio",
                    "switch_signal",
                ]
            ].sort_values("off_active_spread_bp", ascending=False),
            use_container_width=True,
        )

with tabs[4]:
    bond_options = market[["bond_code", "bond_name"]].drop_duplicates().sort_values("bond_code")
    if bond_options.empty:
        st.info("当前筛选条件下没有债券数据。")
    else:
        labels = dict(zip(bond_options["bond_code"], bond_options["bond_name"]))
        bond_code = st.selectbox("债券代码", options=bond_options["bond_code"], format_func=lambda code: f"{code} {labels.get(code, '')}")
        tech = calc_technical_indicators(market, bond_code)
        trade_slice = trades[trades["bond_code"] == bond_code].copy()
        st.plotly_chart(
            line_chart(tech, "date", ["yield", "ma_20", "ma_60", "bollinger_upper", "bollinger_lower"], "收益率趋势与布林带", "%"),
            use_container_width=True,
        )
        st.plotly_chart(line_chart(tech, "date", ["momentum_20", "momentum_60", "macd", "macd_signal"], "动量与 MACD", "bp"), use_container_width=True)
        st.plotly_chart(line_chart(tech, "date", ["rsi_14", "zscore_60"], "RSI 与 Z-score", ""), use_container_width=True)
        if not trade_slice.empty:
            st.plotly_chart(line_chart(trade_slice, "date", ["volume", "turnover_amount", "trade_count"], "成交量价", ""), use_container_width=True)
        st.dataframe(tech.tail(30), use_container_width=True)
