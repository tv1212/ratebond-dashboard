from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests


class ThsApiError(RuntimeError):
    """Raised when iFinD returns an error payload or an unsupported shape."""


@dataclass(frozen=True)
class ThsClient:
    base_url: str = "https://quantapi.51ifind.com/api/v1"
    timeout_seconds: int = 20
    refresh_token_env: str = "IFIND_REFRESH_TOKEN"
    access_token_env: str = "IFIND_ACCESS_TOKEN"
    ifindlang: str = "cn"

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ThsClient":
        ths = config.get("ths", {})
        return cls(
            base_url=str(ths.get("base_url", cls.base_url)).rstrip("/"),
            timeout_seconds=int(config.get("timeout_seconds", 20)),
            refresh_token_env=str(ths.get("refresh_token_env", "IFIND_REFRESH_TOKEN")),
            access_token_env=str(ths.get("access_token_env", "IFIND_ACCESS_TOKEN")),
            ifindlang=str(ths.get("ifindlang", "cn")),
        )

    def access_token(self) -> str:
        configured = os.getenv(self.access_token_env)
        if configured:
            return configured
        refresh_token = os.getenv(self.refresh_token_env)
        if not refresh_token:
            raise ThsApiError(
                f"Missing iFinD token. Set {self.access_token_env} or {self.refresh_token_env}."
            )
        response = requests.post(
            f"{self.base_url}/get_access_token",
            headers={"Content-Type": "application/json", "refresh_token": refresh_token},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        token = payload.get("data", {}).get("access_token")
        if not token:
            raise ThsApiError(f"Unable to get iFinD access token: {payload}")
        return str(token)

    def post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = requests.post(
            f"{self.base_url}/{endpoint.lstrip('/')}",
            json=payload,
            headers={
                "Content-Type": "application/json",
                "access_token": self.access_token(),
                "ifindlang": self.ifindlang,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        error_code = data.get("errorcode", data.get("errorCode", 0))
        if error_code not in (0, "0", None):
            raise ThsApiError(f"iFinD API error {error_code}: {data.get('errmsg', data)}")
        return data

    def history_quotes(
        self,
        codes: Iterable[str],
        indicators: str,
        start_date: str,
        end_date: str,
        indicator_params: str = "",
        functionpara: Optional[Dict[str, Any]] = None,
        endpoint: str = "cmd_history_quotation",
    ) -> pd.DataFrame:
        code_list = [code for code in codes if code]
        if not code_list:
            raise ThsApiError("No iFinD codes configured.")
        indipara = parse_indicator_params(indicators, indicator_params)
        if endpoint == "date_sequence":
            frames = []
            errors = []
            for code in code_list:
                payload = {
                    "codes": code,
                    "startdate": start_date,
                    "enddate": end_date,
                    "functionpara": functionpara or {},
                    "indipara": indipara,
                }
                try:
                    frames.append(tables_to_frame(self.post(endpoint, payload)))
                except ThsApiError as error:
                    errors.append(f"{code}: {error}")
            if frames:
                if errors:
                    print("Some iFinD date_sequence requests failed; continuing with partial data.")
                    for error in errors:
                        print(error)
                return pd.concat(frames, ignore_index=True)
            if errors:
                raise ThsApiError("; ".join(errors))
            return pd.DataFrame()

        payload = {
            "codes": ",".join(code_list),
            "indicators": indicators,
            "startdate": start_date,
            "enddate": end_date,
            "functionpara": functionpara or {},
        }
        if indipara:
            payload["indipara"] = indipara
        return tables_to_frame(self.post(endpoint, payload))

    def basic_data(self, codes: Iterable[str], indipara: List[Dict[str, Any]]) -> pd.DataFrame:
        code_list = [code for code in codes if code]
        if not code_list:
            raise ThsApiError("No iFinD codes configured.")
        payload = {"codes": ",".join(code_list), "indipara": indipara}
        return tables_to_frame(self.post("basic_data_service", payload))


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if value is None:
        return []
    return [value]


def parse_indicator_params(indicators: str, indicator_params: str) -> List[Dict[str, Any]]:
    if not indicator_params:
        return []
    indicator_list = [item.strip() for item in indicators.replace(",", ";").split(";") if item.strip()]
    param_list = indicator_params.split(";")
    rows = []
    for index, indicator in enumerate(indicator_list):
        raw_params = param_list[index] if index < len(param_list) else ""
        rows.append(
            {
                "indicator": indicator,
                "indiparams": [param.strip() for param in raw_params.split(",")] if raw_params else [""],
            }
        )
    return rows


def tables_to_frame(payload: Dict[str, Any]) -> pd.DataFrame:
    tables = payload.get("tables")
    if tables is None and isinstance(payload.get("data"), dict):
        tables = payload["data"].get("tables")
    if tables is None and isinstance(payload.get("data"), list):
        tables = payload.get("data")
    if not isinstance(tables, list):
        raise ThsApiError(f"Unsupported iFinD response shape: {payload}")

    rows: List[Dict[str, Any]] = []
    for item in tables:
        if not isinstance(item, dict):
            continue
        table = item.get("table", {})
        if not isinstance(table, dict):
            table = {}
        time_values = _as_list(item.get("time", table.get("time")))
        columns = {key: _as_list(value) for key, value in table.items() if key != "time"}
        max_len = max([len(time_values), *[len(values) for values in columns.values()], 1])
        for index in range(max_len):
            row = {"thscode": item.get("thscode")}
            if time_values:
                row["time"] = time_values[min(index, len(time_values) - 1)]
            for column, values in columns.items():
                if values:
                    row[column] = values[min(index, len(values) - 1)]
            rows.append(row)
    return pd.DataFrame(rows)
