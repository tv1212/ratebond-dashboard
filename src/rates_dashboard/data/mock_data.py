from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


TENORS = [1, 2, 3, 5, 7, 10, 20, 30]
CURVE_BASES = {
    "treasury": 2.00,
    "cdb": 2.18,
    "exim": 2.24,
    "adbc": 2.26,
}
BOND_TYPES = {
    "treasury": "国债",
    "policy_bank_cdb": "国开债",
    "policy_bank_exim": "口行债",
    "policy_bank_adbc": "农发债",
}


def business_dates(start_date: str | date, end_date: str | date) -> pd.DatetimeIndex:
    return pd.bdate_range(pd.to_datetime(start_date), pd.to_datetime(end_date))


def make_curve_daily(start_date: str | date, end_date: str | date, curve_type: str | None = None) -> pd.DataFrame:
    dates = business_dates(start_date, end_date)
    curve_types = [curve_type] if curve_type else list(CURVE_BASES)
    rows = []
    rng = np.random.default_rng(7)
    for curve in curve_types:
        level_noise = rng.normal(0, 0.015, len(dates)).cumsum()
        for idx, dt in enumerate(dates):
            for tenor in TENORS:
                slope = 0.19 * np.log1p(tenor)
                cycle = 0.04 * np.sin(idx / 22 + tenor / 5)
                rows.append(
                    {
                        "date": dt.date(),
                        "curve_type": curve,
                        "tenor": float(tenor),
                        "yield": round(CURVE_BASES[curve] + slope + level_noise[idx] + cycle, 4),
                    }
                )
    return pd.DataFrame(rows)


def make_bond_static() -> pd.DataFrame:
    rows = []
    for bond_type, label in BOND_TYPES.items():
        for tenor in [1, 3, 5, 7, 10, 20, 30]:
            for vintage in range(1, 4):
                code = f"{bond_type[:3].upper()}{tenor:02d}{vintage}"
                rows.append(
                    {
                        "bond_code": code,
                        "bond_name": f"{label}{tenor}Y-{vintage}",
                        "bond_type": bond_type,
                        "issuer": label,
                        "tenor": float(tenor),
                        "coupon": round(1.8 + tenor * 0.035 + vintage * 0.01, 3),
                        "start_date": pd.Timestamp("2022-01-01").date(),
                        "maturity_date": (pd.Timestamp("2022-01-01") + pd.DateOffset(years=tenor)).date(),
                        "is_active": vintage == 1,
                    }
                )
    return pd.DataFrame(rows)


def make_market_daily(start_date: str | date, end_date: str | date) -> pd.DataFrame:
    static = make_bond_static()
    dates = business_dates(start_date, end_date)
    curve_map = {
        "treasury": "treasury",
        "policy_bank_cdb": "cdb",
        "policy_bank_exim": "exim",
        "policy_bank_adbc": "adbc",
    }
    curves = make_curve_daily(start_date, end_date)
    rng = np.random.default_rng(11)
    rows = []
    for _, bond in static.iterrows():
        curve_type = curve_map[bond["bond_type"]]
        base = curves[
            (curves["curve_type"] == curve_type) & (curves["tenor"] == float(bond["tenor"]))
        ].sort_values("date")
        liquidity_spread = 0.015 if bond["is_active"] else 0.045 + rng.normal(0, 0.008)
        idio = rng.normal(0, 0.01, len(base)).cumsum()
        for idx, (_, curve_row) in enumerate(base.iterrows()):
            yield_value = float(curve_row["yield"] + liquidity_spread + idio[idx] * 0.08)
            clean_price = 100 - (yield_value - bond["coupon"]) * float(bond["tenor"]) * 0.78
            volume = max(0, rng.normal(800, 260)) * (2.2 if bond["is_active"] else 0.7)
            rows.append(
                {
                    "date": curve_row["date"],
                    "bond_code": bond["bond_code"],
                    "bond_name": bond["bond_name"],
                    "bond_type": bond["bond_type"],
                    "tenor": bond["tenor"],
                    "is_active": bond["is_active"],
                    "clean_price": round(clean_price, 4),
                    "dirty_price": round(clean_price + 0.18, 4),
                    "yield": round(yield_value, 4),
                    "valuation_yield": round(float(curve_row["yield"] + liquidity_spread), 4),
                    "volume": round(volume, 2),
                    "turnover_amount": round(volume * clean_price * 10000, 2),
                    "duration": round(float(bond["tenor"]) * 0.82, 4),
                    "convexity": round(float(bond["tenor"]) ** 2 * 0.06, 4),
                }
            )
    return pd.DataFrame(rows)


def make_trade_daily(start_date: str | date, end_date: str | date) -> pd.DataFrame:
    market = make_market_daily(start_date, end_date)
    rng = np.random.default_rng(13)
    trades = market.copy()
    trades["trade_yield"] = trades["yield"] + rng.normal(0, 0.006, len(trades))
    trades["trade_price"] = trades["clean_price"] + rng.normal(0, 0.025, len(trades))
    trades["trade_count"] = np.maximum(0, (trades["volume"] / 140 + rng.normal(0, 2, len(trades))).round()).astype(int)
    trades["side"] = np.where(rng.random(len(trades)) > 0.5, "buy", "sell")
    return trades[
        ["date", "bond_code", "trade_yield", "trade_price", "volume", "turnover_amount", "trade_count", "side"]
    ]
