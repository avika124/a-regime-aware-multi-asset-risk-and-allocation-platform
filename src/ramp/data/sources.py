"""Download raw series from public sources.

A fetcher returns the series exactly as the source publishes it, indexed by
observation date. Nothing in this module decides when a value became known
to an investor. That is handled in ``ramp.data.panel``.
"""

from __future__ import annotations

import io
import time

import pandas as pd
import requests

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# Yahoo turns away the default client name. FRED turns away most others,
# so its requests go out with the library default.
_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, params: dict, headers: dict | None = None, retries: int = 4, timeout: int = 60) -> requests.Response:
    """GET with retries on rate limits and server errors."""
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
            continue
        if response.status_code == 200:
            return response
        if response.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(2**attempt)
            continue
        response.raise_for_status()
    raise RuntimeError(f"no response from {url}")


def parse_yahoo_chart(payload: dict) -> pd.DataFrame:
    """Turn a Yahoo chart response into a daily frame.

    Columns are ``close`` (split adjusted), ``adj_close`` (split and dividend
    adjusted, so its ratio between two days is a total return) and ``volume``.
    """
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo error: {chart['error']}")
    result = chart["result"][0]
    quote = result["indicators"]["quote"][0]
    adjusted = result["indicators"].get("adjclose", [{}])[0].get("adjclose", quote["close"])
    # Timestamps are the session open in UTC, which falls on the session date.
    dates = pd.to_datetime(result["timestamp"], unit="s").normalize()
    frame = pd.DataFrame(
        {"close": quote["close"], "adj_close": adjusted, "volume": quote["volume"]},
        index=pd.DatetimeIndex(dates, name="date"),
    )
    return frame.astype({"close": float, "adj_close": float, "volume": float})


def fetch_yahoo(symbol: str) -> pd.DataFrame:
    """Full daily history for one Yahoo Finance symbol."""
    params = {
        # Start well before any listed history so the full series comes back.
        "period1": -1_500_000_000,
        "period2": 9_999_999_999,
        "interval": "1d",
        "events": "div,split",
    }
    response = _get(YAHOO_URL.format(symbol=requests.utils.quote(symbol)), params, headers=_YAHOO_HEADERS)
    return parse_yahoo_chart(response.json())


def parse_fred_csv(text: str) -> pd.DataFrame:
    """Turn a FRED graph CSV into a one column frame named ``value``.

    FRED marks days without an observation with a dot or an empty cell.
    Those rows are kept as missing values so the quality checks can see them.
    """
    frame = pd.read_csv(io.StringIO(text), na_values=[".", ""])
    if frame.shape[1] != 2:
        raise ValueError("expected a date column and one value column")
    frame.columns = ["date", "value"]
    frame["date"] = pd.to_datetime(frame["date"])
    frame["value"] = frame["value"].astype(float)
    return frame.set_index("date")


def fetch_fred(series_id: str) -> pd.DataFrame:
    """Full history for one FRED series."""
    response = _get(FRED_URL, {"id": series_id})
    return parse_fred_csv(response.text)


FETCHERS = {"yahoo": fetch_yahoo, "fred": fetch_fred}
