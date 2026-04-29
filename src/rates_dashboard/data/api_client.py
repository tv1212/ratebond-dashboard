from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import requests


@dataclass(frozen=True)
class ApiClient:
    base_url: str
    timeout_seconds: int = 20
    auth_type: str = "none"
    token_env: Optional[str] = None

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ApiClient":
        auth = config.get("auth", {})
        return cls(
            base_url=str(config.get("base_url", "")).rstrip("/"),
            timeout_seconds=int(config.get("timeout_seconds", 20)),
            auth_type=str(auth.get("type", "none")),
            token_env=auth.get("token_env"),
        )

    def _headers(self) -> Dict[str, str]:
        if self.auth_type == "bearer" and self.token_env:
            token = os.getenv(self.token_env, "")
            if token:
                return {"Authorization": f"Bearer {token}"}
        return {}

    def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        response = requests.get(
            url,
            params=params or {},
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            data = payload.get("data", payload.get("items", []))
            if isinstance(data, list):
                return data
        raise ValueError(f"Unsupported API response shape from {endpoint}")

    def get_paginated(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        page_param: str = "page",
        page_size_param: str = "page_size",
        page_size: int = 1000,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        page = 1
        while True:
            page_params = dict(params or {})
            page_params.update({page_param: page, page_size_param: page_size})
            batch = self.get(endpoint, page_params)
            rows.extend(batch)
            if len(batch) < page_size:
                return rows
            page += 1


def flatten_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(record) for record in records]

