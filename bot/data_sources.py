"""Real-data fetchers. Every function returns a dict with the series to plot and
a source line for the screen, or raises; callers fall back to a text scene.

Only series that are free to republish are allowed. US government data (BLS, BEA,
Federal Reserve, Census) is public domain. Freddie Mac's mortgage rate may be used
with a citation. The S&P 500 index on FRED is deliberately NOT included: S&P Dow
Jones Indices prohibits reproduction without written permission."""
import datetime as dt
import functools
import re

import requests

from . import config

# Curated list so the LLM can't invent series IDs. freq: m = monthly, a = annual.
FRED_SERIES = {
    "CPIAUCSL": {"label": "US inflation rate (% change in prices over a year)", "transform": "yoy", "unit": "%",
                 "freq": "m", "source": "US Bureau of Labor Statistics via FRED",
                 "about": "the US inflation RATE: how much consumer prices rose compared with a year earlier, in %. "
                          "Not the price level itself."},
    "FEDFUNDS": {"label": "US Fed funds rate", "transform": "level", "unit": "%", "freq": "m",
                 "source": "Federal Reserve via FRED", "about": "the Federal Reserve's main short-term interest rate, in %"},
    "DGS10": {"label": "US 10-year Treasury yield", "transform": "level", "unit": "%", "freq": "m",
              "source": "Federal Reserve via FRED", "about": "the interest rate on 10-year US government bonds, in %"},
    "MORTGAGE30US": {"label": "US 30-year mortgage rate", "transform": "level", "unit": "%", "freq": "m",
                     "source": "Freddie Mac via FRED", "about": "the average 30-year fixed US mortgage rate, in %"},
    "UNRATE": {"label": "US unemployment rate", "transform": "level", "unit": "%", "freq": "m",
               "source": "US Bureau of Labor Statistics via FRED", "about": "the share of the US labour force out of work, in %"},
    "PSAVERT": {"label": "US personal saving rate", "transform": "level", "unit": "%", "freq": "m",
                "source": "US Bureau of Economic Analysis via FRED",
                "about": "the share of after-tax income US households save, in %"},
    "MEHOINUSA672N": {"label": "US median household income (inflation-adjusted)", "transform": "level",
                      "unit": "$", "freq": "a", "source": "US Census Bureau via FRED",
                      "about": "the middle US household's yearly income, adjusted for inflation, in dollars"},
}

SEC_METRICS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "rnd": ["ResearchAndDevelopmentExpense"],
}
# margins are computed from two reported figures for the same fiscal year
SEC_MARGINS = {"net_margin": "net_income", "operating_margin": "operating_income"}
SEC_LABELS = {"revenue": "Revenue", "net_income": "Net income", "operating_income": "Operating income",
              "rnd": "R&D spending", "net_margin": "Net profit margin", "operating_margin": "Operating margin"}
ALL_SEC_METRICS = list(SEC_METRICS) + list(SEC_MARGINS)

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
        "kind": "series", "label": meta["label"], "unit": meta["unit"], "freq": meta["freq"],
        "dates": [d for d, _ in obs], "values": [v for _, v in obs],
        "source": f"Source: {meta['source']} ({series_id}), latest {latest}",
    }


@functools.lru_cache(maxsize=1)
def _sec_tickers() -> dict:
    r = requests.get("https://www.sec.gov/files/company_tickers.json",
                     headers={"User-Agent": config.SEC_USER_AGENT}, timeout=30)
    r.raise_for_status()
    return {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in r.json().values()}


NAME_OVERRIDES = {"JPM": "JPMorgan Chase", "NVDA": "Nvidia", "AMD": "AMD", "IBM": "IBM", "META": "Meta",
                  "GOOGL": "Alphabet", "GOOG": "Alphabet", "KO": "Coca-Cola", "PG": "Procter & Gamble",
                  "BRK-B": "Berkshire Hathaway", "BRK-A": "Berkshire Hathaway", "HD": "Home Depot"}
_SUFFIX = re.compile(r"[,\s]+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|"
                     r"n\.?v|s\.?a|ag|se|lp|llc|the)\.?$", re.I)


def short_name(title: str, ticker: str = "") -> str:
    """'Apple Inc.' -> 'Apple', 'NVIDIA CORP' -> 'Nvidia', for on-screen labels and narration."""
    if ticker.upper() in NAME_OVERRIDES:
        return NAME_OVERRIDES[ticker.upper()]
    name = title.strip()
    if name.isupper():
        name = " ".join(w if len(w) <= 3 and w.isalpha() and w not in {"THE", "AND"} else w.title()
                        for w in name.split())
    prev = None
    while prev != name:
        prev, name = name, _SUFFIX.sub("", name).strip(" ,.")
    return name or title


def resolve_ticker(value: str) -> tuple[str, int, str]:
    """Accepts a ticker ('AAPL', 'brk.b') or a company name ('Apple', 'Walmart'). Returns (ticker, cik, title)."""
    tickers = _sec_tickers()
    key = str(value or "").upper().replace(".", "-").strip()
    if not key:
        raise ValueError("no ticker given")
    if key in tickers:
        return key, *tickers[key]
    wanted = short_name(str(value)).lower()
    exact = [(t, c, n) for t, (c, n) in tickers.items() if short_name(n, t).lower() == wanted]
    starts = [(t, c, n) for t, (c, n) in tickers.items() if short_name(n, t).lower().startswith(wanted)]
    for found in (exact, starts):
        if found:
            return min(found, key=lambda x: (len(x[0]), x[0]))   # shortest ticker = usually the main listing
    raise ValueError(f"company {value!r} not found in SEC list")


@functools.lru_cache(maxsize=16)
def _company_facts(cik: int) -> dict:
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                     headers={"User-Agent": config.SEC_USER_AGENT}, timeout=30)
    r.raise_for_status()
    return r.json().get("facts", {}).get("us-gaap", {})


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


def _reported(cik: int, metric: str) -> dict:
    facts = _company_facts(cik)
    best = None
    for tag in SEC_METRICS[metric]:
        annual = _annual_by_fiscal_year(facts.get(tag, {}).get("units", {}).get("USD", []))
        if annual and (best is None or max(annual) > max(best) or
                       (max(annual) == max(best) and len(annual) > len(best))):
            best = annual
    return best or {}


def company_series(company: str, metric: str) -> dict:
    """{fiscal_year: value} for one company. Money in dollars; margins in percent."""
    if metric not in ALL_SEC_METRICS:
        raise ValueError(f"metric {metric} not supported")
    ticker, cik, title = resolve_ticker(company)
    if metric in SEC_MARGINS:
        rev, inc = _reported(cik, "revenue"), _reported(cik, SEC_MARGINS[metric])
        series, unit = {y: inc[y] / rev[y] * 100 for y in set(rev) & set(inc) if rev[y]}, "%"
    else:
        series, unit = _reported(cik, metric), "$"
    if not series:
        raise RuntimeError(f"no annual {metric} data for {company}")
    if max(series) < dt.date.today().year - 2:
        raise RuntimeError(f"{company} {metric} data is stale (latest FY{max(series)})")
    return {"ticker": ticker, "name": short_name(title, ticker), "unit": unit, "series": series}


SEC_SOURCE = "Source: SEC EDGAR, company 10-K filings"


def sec(company: str, metric: str, years: int = 5) -> dict:
    c = company_series(company, metric)
    yrs = sorted(c["series"])[-years:]
    return {"kind": "bars", "label": f"{c['name']} {SEC_LABELS[metric].lower()}", "unit": c["unit"],
            "name": c["name"], "labels": [f"FY{str(y)[2:]}" for y in yrs], "years": yrs,
            "values": [c["series"][y] for y in yrs], "source": SEC_SOURCE}


def sec_compare(companies: list, metric: str) -> dict:
    """Each company's latest full fiscal year, side by side."""
    rows = [company_series(c, metric) for c in companies]
    if len({r["ticker"] for r in rows}) != len(rows):
        raise ValueError("compare needs different companies")
    latest = [max(r["series"]) for r in rows]
    return {"kind": "compare", "label": SEC_LABELS[metric], "unit": rows[0]["unit"],
            "names": [r["name"] for r in rows], "years": latest,
            "values": [r["series"][y] for r, y in zip(rows, latest)], "source": SEC_SOURCE}
