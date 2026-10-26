"""Draws every scene type, briefly and with a long hold, at low resolution. A broken scene fails the test run
(and so the daily workflow) instead of being silently replaced by a text card in a published video.
Regression for run #9: the hold push-in crashed every scene with a live counter."""
import pytest
from manim import tempconfig

from bot import data_sources, planner, scenes

FAKE = {
    "fred": lambda series, years=10: {
        "kind": "series", "label": "US inflation rate", "unit": "%", "freq": "m",
        "dates": [f"{2016 + i // 12}-{i % 12 + 1:02d}-01" for i in range(120)],
        "values": [2 + (i % 30) / 10 for i in range(120)], "source": "Source: test"},
    "sec": lambda company, metric, years=5: {
        "kind": "bars", "label": "Xyz net income", "unit": "$", "name": "Xyz", "labels": ["FY21", "FY22", "FY23"],
        "years": [2021, 2022, 2023], "values": [2.1e9, -0.8e9, 0.5e9], "source": "Source: test"},
    "sec_compare": lambda companies, metric: {
        "kind": "compare", "label": "Net profit margin", "unit": "%", "names": ["Apple", "Walmart"],
        "years": [2025, 2026], "values": [26.9, 2.8], "source": "Source: test"},
}

SPECS = [
    {"type": "hook", "text": "Is *$10,000* in 10 years a good deal?"},
    {"type": "point", "text": "Nominal ≠ real", "title": "Key idea"},
    {"type": "equation", "latex": r"A = P\left(1 + \frac{r}{n}\right)^{nt}", "legend": [["P", "start"], ["NI", "income"]]},
    {"type": "growth", "principal": 1000, "rate": 0.07, "years": 30, "monthly": 100},
    {"type": "compare_growth", "items": [{"label": "A", "principal": 1000, "rate": 0.07, "years": 30},
                                         {"label": "B", "principal": 1000, "rate": 0.03, "years": 30}]},
    {"type": "real_return", "principal": 10000, "nominal_rate": 0.07, "inflation": 0.03, "years": 20},
    {"type": "present_value", "amount": 10000, "rate": 0.08, "years": 10},
    {"type": "loan", "principal": 300000, "rate": 0.065, "years": 30},
    {"type": "rule72", "rate": 0.08},
    {"type": "inflation", "amount": 10000, "rate": 0.03, "years": 20},
    {"type": "fred_chart", "series": "CPIAUCSL"},
    {"type": "sec_chart", "ticker": "XYZ", "metric": "net_income"},
    {"type": "company_compare", "tickers": ["AAPL", "WMT"], "metric": "net_margin"},
    {"type": "ear", "stated_rate": 0.12, "periods": 12},
    {"type": "npv", "rate": 0.1, "cashflows": [-1000, 300, 400, 500]},
    {"type": "bond", "face": 1000, "coupon_rate": 0.05, "ytm": 0.06, "years": 10, "freq": 2},
    {"type": "capm", "rf": 0.03, "beta": 1.2, "market_return": 0.08},
    {"type": "portfolio", "label_1": "Stocks", "return_1": 0.08, "risk_1": 0.2, "label_2": "Bonds", "return_2": 0.04,
     "risk_2": 0.08, "correlation": -0.3, "weight_1": 0.6},
    {"type": "wacc", "equity_value": 600, "debt_value": 400, "cost_equity": 0.12, "cost_debt": 0.06, "tax_rate": 0.25},
    {"type": "ddm", "dividend": 1.5, "required_return": 0.09, "growth_rate": 0.085},
    {"type": "option", "kind": "put", "position": "short", "strike": 50, "premium": 3},
    {"type": "outro", "text": "One finance lesson a day. Follow."},
]


@pytest.mark.parametrize("dur", [1.5, 9.0], ids=["short", "long-hold"])
@pytest.mark.parametrize("continues", [False, True], ids=["fresh", "continuation"])
@pytest.mark.parametrize("spec", SPECS, ids=[s["type"] for s in SPECS])
def test_every_scene_draws(monkeypatch, tmp_path, spec, dur, continues):
    for name, fn in FAKE.items():
        monkeypatch.setattr(data_sources, name, fn)
    s = planner.enrich_scene({**spec, "narration": "x"})
    assert s["type"] == spec["type"], "scene could not be prepared"
    s["continues"] = continues
    dur = max(dur, scenes.min_duration(s))                 # the same rule main.py applies
    with tempconfig({"media_dir": str(tmp_path), "pixel_width": 180, "pixel_height": 320, "frame_rate": 6,
                     "frame_height": 8.0, "frame_width": 4.5, "disable_caching": True, "verbosity": "ERROR",
                     "progress_bar": "none", "write_to_movie": False}):
        sc = scenes.SpecScene(s, dur)
        sc.render()                                        # raises if the scene is broken
        assert abs(sc.renderer.time - dur) < 0.25          # fills its narration time, no more, no less
