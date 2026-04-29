from __future__ import annotations

from rates_dashboard.data.ths_client import parse_indicator_params, tables_to_frame


def test_tables_to_frame_expands_ifind_table_payload() -> None:
    payload = {
        "errorcode": 0,
        "tables": [
            {
                "thscode": "230026.IB",
                "time": ["2024-01-02", "2024-01-03"],
                "table": {
                    "yield": [2.45, 2.47],
                    "amount": [1000, 1200],
                },
            }
        ],
    }

    result = tables_to_frame(payload)

    assert result.to_dict("records") == [
        {"thscode": "230026.IB", "time": "2024-01-02", "yield": 2.45, "amount": 1000},
        {"thscode": "230026.IB", "time": "2024-01-03", "yield": 2.47, "amount": 1200},
    ]


def test_parse_indicator_params_from_super_command() -> None:
    result = parse_indicator_params(
        "ths_open_price_bond;ths_high_price_bond;ths_convexity_bond",
        "4;4;",
    )

    assert result == [
        {"indicator": "ths_open_price_bond", "indiparams": ["4"]},
        {"indicator": "ths_high_price_bond", "indiparams": ["4"]},
        {"indicator": "ths_convexity_bond", "indiparams": [""]},
    ]
