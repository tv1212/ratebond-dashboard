from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from rates_dashboard.config import PROJECT_ROOT, load_api_config
from rates_dashboard.data.api_client import ApiClient
from rates_dashboard.data.cache import DataCache
from rates_dashboard.data import mock_data
from rates_dashboard.data.ths_client import ThsApiError, ThsClient


DATE_COLUMNS = {"date", "start_date", "maturity_date"}
NUMERIC_COLUMNS = {
    "open_price",
    "high_price",
    "low_price",
    "clean_price",
    "dirty_price",
    "yield",
    "valuation_yield",
    "volume",
    "turnover_amount",
    "tenor_days",
    "duration",
    "convexity",
    "bpv",
    "calc_price",
    "valuation_net_price_cbr",
    "valuation_net_price",
    "valuation_full_price",
    "tenor",
    "coupon",
    "trade_yield",
    "trade_price",
    "trade_count",
}
MARKET_COLUMNS = {
    "date": pd.NaT,
    "bond_code": "",
    "bond_name": "",
    "bond_type": "unknown",
    "tenor": pd.NA,
    "is_active": False,
    "open_price": pd.NA,
    "high_price": pd.NA,
    "low_price": pd.NA,
    "clean_price": pd.NA,
    "dirty_price": pd.NA,
    "yield": pd.NA,
    "valuation_yield": pd.NA,
    "volume": 0.0,
    "turnover_amount": 0.0,
    "tenor_days": pd.NA,
    "duration": pd.NA,
    "convexity": pd.NA,
    "bpv": pd.NA,
    "calc_price": pd.NA,
    "valuation_net_price_cbr": pd.NA,
    "valuation_net_price": pd.NA,
    "valuation_full_price": pd.NA,
}
CURVE_COLUMNS = {
    "date": pd.NaT,
    "curve_type": "",
    "tenor": pd.NA,
    "yield": pd.NA,
}
TRADE_COLUMNS = {
    "date": pd.NaT,
    "bond_code": "",
    "trade_yield": pd.NA,
    "trade_price": pd.NA,
    "volume": 0.0,
    "turnover_amount": 0.0,
    "trade_count": 0,
    "side": "",
}


def _config() -> Dict[str, Any]:
    return load_api_config()


def _cache(config: Dict[str, Any]) -> DataCache:
    cache_config = config.get("cache", {})
    directory = Path(cache_config.get("directory", "data/cache"))
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    return DataCache(
        directory=directory,
        ttl_seconds=int(cache_config.get("ttl_seconds", 86400)),
        enabled=bool(cache_config.get("enabled", True)),
    )


def _normalize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    for column in DATE_COLUMNS.intersection(frame.columns):
        frame[column] = pd.to_datetime(frame[column]).dt.date
    return frame


def _normalize_types(frame: pd.DataFrame) -> pd.DataFrame:
    frame = _normalize_dates(frame)
    for column in NUMERIC_COLUMNS.intersection(frame.columns):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _ensure_columns(frame: pd.DataFrame, defaults: Dict[str, Any]) -> pd.DataFrame:
    for column, default in defaults.items():
        if column not in frame.columns:
            frame[column] = default
    return frame


def _derive_market_fields(frame: pd.DataFrame) -> pd.DataFrame:
    if "tenor" in frame.columns and "tenor_days" in frame.columns:
        tenor = pd.to_numeric(frame["tenor"], errors="coerce")
        tenor_days = pd.to_numeric(frame["tenor_days"], errors="coerce")
        frame["tenor"] = tenor.fillna(tenor_days / 365.0)
    if "bond_name" in frame.columns and "bond_code" in frame.columns:
        frame["bond_name"] = frame["bond_name"].replace("", pd.NA).fillna(frame["bond_code"])
    if "bond_type" in frame.columns and "bond_type_level1" in frame.columns:
        frame["bond_type"] = frame["bond_type"].replace("", pd.NA).fillna(frame["bond_type_level1"])
    return frame


def _from_api(namespace: str, params: Dict[str, Any]) -> pd.DataFrame:
    config = _config()
    client = ApiClient.from_config(config)
    endpoint = config.get("endpoints", {}).get(namespace)
    if not endpoint:
        raise KeyError(f"Missing endpoint for {namespace}")
    rows = client.get_paginated(endpoint, params=params)
    return _normalize_types(pd.DataFrame(rows))


def _apply_field_map(frame: pd.DataFrame, field_map: Dict[str, str]) -> pd.DataFrame:
    rename = {source: target for source, target in field_map.items() if source in frame.columns}
    return frame.rename(columns=rename)


def _ths_request_config(config: Dict[str, Any], namespace: str) -> Dict[str, Any]:
    request_config = config.get("ths", {}).get("requests", {}).get(namespace)
    if not request_config:
        raise KeyError(f"Missing iFinD request config for {namespace}")
    return request_config


def _ths_bond_codes(config: Dict[str, Any]) -> list[str]:
    return [str(code) for code in config.get("ths", {}).get("bond_codes", []) if code]


def _ths_curve_code_rows(config: Dict[str, Any], selected_curve_type: Optional[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for curve_type, value in config.get("ths", {}).get("curve_codes", {}).items():
        if selected_curve_type not in (None, curve_type):
            continue
        if isinstance(value, dict):
            for tenor, code in value.items():
                if code:
                    rows.append({"curve_type": curve_type, "tenor": float(tenor), "code": str(code)})
        elif value:
            rows.append({"curve_type": curve_type, "tenor": pd.NA, "code": str(value)})
    return rows


def _with_static_defaults(frame: pd.DataFrame) -> pd.DataFrame:
    if "bond_code" not in frame.columns and "thscode" in frame.columns:
        frame = frame.rename(columns={"thscode": "bond_code"})
    if "bond_name" not in frame.columns and "bond_code" in frame.columns:
        frame["bond_name"] = frame["bond_code"]
    if "bond_type" not in frame.columns:
        frame["bond_type"] = "unknown"
    if "issuer" not in frame.columns:
        frame["issuer"] = ""
    if "tenor" not in frame.columns:
        frame["tenor"] = pd.NA
    if "coupon" not in frame.columns:
        frame["coupon"] = pd.NA
    if "start_date" not in frame.columns:
        frame["start_date"] = pd.NaT
    if "maturity_date" not in frame.columns:
        frame["maturity_date"] = pd.NaT
    if "is_active" not in frame.columns:
        frame["is_active"] = False
    return frame


def _from_ths(namespace: str, params: Dict[str, Any]) -> pd.DataFrame:
    config = _config()
    ths_config = config.get("ths", {})
    request_config = _ths_request_config(config, namespace)
    client = ThsClient.from_config(config)

    if namespace == "bond_static":
        indicators = request_config.get("indicators", [])
        indipara = [
            {
                "indicator": item["indicator"],
                "indiparams": item.get("indiparams", [""]),
            }
            for item in indicators
        ]
        frame = client.basic_data(_ths_bond_codes(config), indipara)
        field_map = {"thscode": "bond_code"} | {
            item["indicator"]: item["target"] for item in indicators if item.get("target")
        }
        return _normalize_types(_with_static_defaults(_apply_field_map(frame, field_map)))

    if namespace in {"market_daily", "trade_daily"}:
        frame = client.history_quotes(
            _ths_bond_codes(config),
            str(request_config.get("indicators", "")),
            str(params["start_date"]),
            str(params["end_date"]),
            str(request_config.get("indicator_params", "")),
            ths_config.get("functionpara", {}),
            str(request_config.get("endpoint", "cmd_history_quotation")),
        )
        return _normalize_types(_apply_field_map(frame, request_config.get("field_map", {})))

    if namespace == "curve_daily":
        curve_code_rows = _ths_curve_code_rows(config, params.get("curve_type"))
        if not curve_code_rows:
            raise ThsApiError("No iFinD curve codes configured.")
        frame = client.history_quotes(
            [row["code"] for row in curve_code_rows],
            str(request_config.get("indicators", "yield")),
            str(params["start_date"]),
            str(params["end_date"]),
            str(request_config.get("indicator_params", "")),
            ths_config.get("functionpara", {}),
            str(request_config.get("endpoint", "cmd_history_quotation")),
        )
        frame = _apply_field_map(frame, request_config.get("field_map", {}))
        curve_meta = pd.DataFrame(curve_code_rows).rename(columns={"code": "curve_code"})
        frame = frame.merge(curve_meta, on="curve_code", how="left")
        if "tenor" not in frame.columns:
            frame["tenor"] = pd.NA
        return _normalize_types(frame)

    raise KeyError(f"Unsupported iFinD namespace: {namespace}")


def _load(namespace: str, params: Dict[str, Any], mock_loader) -> pd.DataFrame:
    config = _config()
    mode = str(config.get("mode", "mock")).lower()
    cache = _cache(config)
    cache_params = params | {
        "mode": mode,
        "ths_bond_codes": config.get("ths", {}).get("bond_codes", []),
        "ths_curve_codes": config.get("ths", {}).get("curve_codes", {}),
        "ths_request": config.get("ths", {}).get("requests", {}).get(namespace, {}),
    }

    def loader() -> pd.DataFrame:
        if mode == "mock":
            return _normalize_types(mock_loader())
        if mode == "ths":
            try:
                return _from_ths(namespace, params)
            except (KeyError, ThsApiError, ValueError) as error:
                if bool(config.get("fallback_to_mock", False)):
                    print(f"iFinD load failed for {namespace}; using mock data. Reason: {error}")
                    return _normalize_types(mock_loader())
                raise
        return _from_api(namespace, params)

    return cache.get_or_set(namespace, cache_params, loader)


def load_bond_static() -> pd.DataFrame:
    return _load("bond_static", {}, mock_data.make_bond_static)


def load_market_daily(
    start_date: str | date,
    end_date: str | date,
    filters: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    filters = filters or {}
    frame = _load(
        "market_daily",
        {"start_date": start_date, "end_date": end_date, **filters},
        lambda: mock_data.make_market_daily(start_date, end_date),
    )
    static = load_bond_static()
    missing_static_cols = [
        column
        for column in ["bond_type", "bond_name", "tenor", "is_active"]
        if column not in frame.columns
    ]
    if missing_static_cols:
        merged = frame.merge(static[["bond_code", *missing_static_cols]], on="bond_code", how="left")
    else:
        merged = frame
    merged = _derive_market_fields(_normalize_types(_ensure_columns(merged, MARKET_COLUMNS)))
    for key, value in filters.items():
        if key in merged.columns and value not in (None, "", []):
            values = value if isinstance(value, list) else [value]
            merged = merged[merged[key].isin(values)]
    return merged


def load_curve_daily(start_date: str | date, end_date: str | date, curve_type: Optional[str] = None) -> pd.DataFrame:
    params = {"start_date": start_date, "end_date": end_date, "curve_type": curve_type}
    frame = _load(
        "curve_daily",
        params,
        lambda: mock_data.make_curve_daily(start_date, end_date, curve_type),
    )
    return _normalize_types(_ensure_columns(frame, CURVE_COLUMNS))


def load_trade_daily(start_date: str | date, end_date: str | date, filters: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    filters = filters or {}
    frame = _load(
        "trade_daily",
        {"start_date": start_date, "end_date": end_date, **filters},
        lambda: mock_data.make_trade_daily(start_date, end_date),
    )
    frame = _normalize_types(_ensure_columns(frame, TRADE_COLUMNS))
    for key, value in filters.items():
        if key in frame.columns and value not in (None, "", []):
            values = value if isinstance(value, list) else [value]
            frame = frame[frame[key].isin(values)]
    return frame
