from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict

import pandas as pd


class DataCache:
    def __init__(self, directory: str | Path, ttl_seconds: int = 86400, enabled: bool = True):
        self.directory = Path(directory)
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, namespace: str, params: Dict[str, Any]) -> Path:
        payload = json.dumps(params, sort_keys=True, default=str, ensure_ascii=False)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        return self.directory / f"{namespace}_{digest}.parquet"

    def get_or_set(
        self,
        namespace: str,
        params: Dict[str, Any],
        loader: Callable[[], pd.DataFrame],
    ) -> pd.DataFrame:
        if not self.enabled:
            return loader()

        path = self._path(namespace, params)
        if path.exists() and time.time() - path.stat().st_mtime <= self.ttl_seconds:
            return pd.read_parquet(path)

        data = loader()
        data.to_parquet(path, index=False)
        return data

