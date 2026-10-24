"""Real-data fetchers. Every function returns a dict with the series to plot and
a source line for the screen, or raises; callers fall back to a text scene.

Only series that are free to republish are allowed. US government data (BLS, BEA,
Federal Reserve, Census) is public domain. Freddie Mac's mortgage rate may be used
with a citation. The S&P 500 index on FRED is deliberately NOT included: S&P Dow
Jones Indices prohibits reproduction without written permission."""
import datetime as dt
import functools

import requests

from . import config

# Curated list so the LLM can't invent series IDs. freq: m = monthly, a = annual.
FRED_SERIES = {
    "CPIAUCSL": {"label": "US inflation (CPI, yearly change)", "transform": "yoy", "unit": "%", "freq": "m",
                 "source": "US Bureau of Labor Statistics via FRED"},
    "FEDFUNDS": {"label": "US Fed funds rate", "transform": "level", "unit": "%", "freq": "m",
                 "source": "Federal Reserve via FRED"},
    "DGS10": {"label": "US 10-year Treasury yield", "transform": "level", "unit": "%", "freq": "m",
              "source": "Federal Reserve via FRED"},
    "MORTGAGE30US": {"label": "US 30-year mortgage rate", "transform": "level", "unit": "%", "freq": "m",
                     "source": "Freddie Mac via FRED"},
    "UNRATE": {"label": "US unemployment rate", "transform": "level", "unit": "%", "freq": "m",
               "source": "US Bureau of Labor Statistics via FRED"},
    "PSAVERT": {"label": "US personal saving rate", "transform": "level", "unit": "%", "freq": "m",
                "source": "US Bureau of Economic Analysis via FRED"},
    "MEHOINUSA672N": {"label": "US median household income (inflation-adjusted)", "transform": "level",
                      "unit": "$", "freq": "a", "source": "US Census Bureau via FRED"},
}

SEC_METRICS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "rnd": ["ResearchAndDevelopmentExpense"],
}
SEC_LABELS = {"revenue": "Revenue", "net_income": "Net income",
              "operating_income": "Operating income", "rnd": "R&D spending"}


def fred(series_id: str, years: int = 10) -> dict:
    if series_id not in FRED_SERIES:
        raise ValueError(f"series {series_id} not in allow-list")
    if not config.FRED_API_KEY:
        raise RuntimeError("FRED_API_KEY not set")
    meta = FRED_SERIES[series_id]
    extra_year = 1 if meta["transform"] == "yoy" else 0
    start = dt.date(dt.date.today().year - years - extra_year, 1, 1)
    params = {"series_id": series_id, "api_key": config.FRED_API_KEY, "file_type": "json",
              "observation_start": start.isoformat()}
    if meta["freq"] == "m":
        params.update(frequency="m", aggregation_method="avg")
    r = requests.get("https://api.stlouisfed.org/fred/series/observations", params=params, timeout=30)
    if not r.ok:  # don't let the URL (which contains the key) end up in logs
        raise RuntimeError(f"FRED returned HTTP {r.status_code}")
    obs = [(o["date"], float(o["value"])) for o in r.json()["observations"] if o["value"] not in (".", "")]
    if meta["transform"] == "yoy":
        obs = [(obs[i][0], (obs[i][1] / obs[i - 12][1] - 1) * 100) for i in range(12, len(obs))]
    if len(obs) < (12 if meta["freq"] == "m" else 5):
        raise RuntimeError("not enough observations")
    latest = obs[-1][0][:7] if meta["freq"] == "m" else obs[-1][0][:4]
    return {
        "kind": "series", "label": meta["label"], "unit": meta["unit"],
        "dates": [d for d, _ in obs], "values": [v for _, v in obs],
        "source": f"Source: {meta['source']} ({series_id}), latest {latest}",
    }


@functools.lru_cache(maxsize=1)
def _sec_tickers() -> dict:
    r = requests.get("https://www.sec.gov/files/company_tickers.json",
                     headers={"User-Agent": config.SEC_USER_AGENT}, timeout=30)
    r.raise_for_status()
    return {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in r.json().values()}


def _annual_by_fiscal_year(rows: list) -> dict:
    """Full-year values from 10-K filings, keyed by the year the fiscal year ENDS.
    Each period is reported again as a comparative in later filings; keep the latest-filed value."""
    best = {}
    for row in rows:
        if row.get("form") not in ("10-K", "10-K/A") or not row.get("start") or not row.get("end"):
            continue
        days = (dt.date.fromisoformat(row["end"]) - dt.date.fromisoformat(row["start"])).days
        if not 350 <= days <= 380:
            continue
        fy = int(row["end"][:4])
        if fy not in best or row.get("filed", "") > best[fy][1]:
            best[fy] = (float(row["val"]), row.get("filed", ""))
    return {k: v for k, (v, _) in best.items()}


def sec(ticker: str, metric: str, years: int = 5) -> dict:
    if metric not in SEC_METRICS:
        raise ValueError(f"metric {metric} not supported")
    key = ticker.upper().replace(".", "-").strip()
    tickers = _sec_tickers()
    if key not in tickers:
        raise ValueError(f"ticker {ticker} not found in SEC list")
    cik, name = tickers[key]
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                     headers={"User-Agent": config.SEC_USER_AGENT}, timeout=30)
    r.raise_for_status()
    facts = r.json().get("facts", {}).get("us-gaap", {})
    best = None
    for tag in SEC_METRICS[metric]:
        annual = _annual_by_fiscal_year(facts.get(tag, {}).get("units", {}).get("USD", []))
        if annual and (best is None or max(annual) > max(best) or
                       (max(annual) == max(best) and len(annual) > len(best))):
            best = annual
    if not best:
        raise RuntimeError(f"no annual {metric} data for {ticker}")
    if max(best) < dt.date.today().year - 2:
        raise RuntimeError(f"{ticker} {metric} data is stale (latest FY{max(best)})")
    yrs = sorted(best)[-years:]
    return {
        "kind": "bars",
        "label": f"{name.title()} {SEC_LABELS[metric].lower()}",
        "labels": [f"FY{str(y)[2:]}" for y in yrs],
        "values": [best[y] for y in yrs],
        "source": "Source: SEC EDGAR, company 10-K filings",
    }
