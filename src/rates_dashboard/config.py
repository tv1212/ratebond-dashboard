from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_api_config() -> Dict[str, Any]:
    config = load_yaml(CONFIG_DIR / "api.yaml")
    if os.getenv("RATES_DATA_MODE"):
        config["mode"] = os.getenv("RATES_DATA_MODE")
    ths_config = config.setdefault("ths", {})
    if os.getenv("IFIND_BOND_CODES"):
        ths_config["bond_codes"] = _split_codes(os.getenv("IFIND_BOND_CODES", ""))
    if os.getenv("IFIND_CURVE_CODES"):
        ths_config["curve_codes"] = _parse_curve_codes(os.getenv("IFIND_CURVE_CODES", ""))
    return config


def load_instrument_config() -> Dict[str, Any]:
    return load_yaml(CONFIG_DIR / "instruments.yaml")


def _split_codes(raw: str) -> list[str]:
    return [code.strip() for code in raw.replace("\n", ",").split(",") if code.strip()]


def _parse_curve_codes(raw: str) -> Dict[str, Any]:
    curves: Dict[str, Any] = {}
    for line in raw.replace(",", "\n").splitlines():
        text = line.strip()
        if not text or "=" not in text:
            continue
        key, code = [part.strip() for part in text.split("=", 1)]
        if "." in key:
            curve_type, tenor = key.split(".", 1)
            curves.setdefault(curve_type, {})[tenor] = code
        else:
            curves[key] = code
    return curves
