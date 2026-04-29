from __future__ import annotations

import pandas as pd

from rates_dashboard.data.cache import DataCache


def test_cache_hits_existing_parquet(tmp_path) -> None:
    cache = DataCache(tmp_path, ttl_seconds=3600, enabled=True)
    calls = {"count": 0}

    def loader() -> pd.DataFrame:
        calls["count"] += 1
        return pd.DataFrame({"date": [pd.Timestamp("2024-01-01").date()], "yield": [2.3]})

    first = cache.get_or_set("curve_daily", {"curve": "treasury"}, loader)
    second = cache.get_or_set("curve_daily", {"curve": "treasury"}, loader)

    assert calls["count"] == 1
    assert first.equals(second)

