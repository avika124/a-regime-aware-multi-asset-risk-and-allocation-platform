import numpy as np
import pandas as pd
import pytest

from ramp.data import quality
from ramp.data.panel import as_known, build, cash_return
from ramp.data.sources import parse_fred_csv, parse_yahoo_chart
from ramp.data.store import Store


def sessions(n, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


def test_parse_yahoo_chart():
    payload = {
        "chart": {
            "error": None,
            "result": [
                {
                    "timestamp": [1577975400, 1578061800],  # 2020-01-02 and 2020-01-03, 14:30 UTC
                    "indicators": {
                        "quote": [{"close": [100.0, 101.0], "volume": [10, 20]}],
                        "adjclose": [{"adjclose": [90.0, 90.9]}],
                    },
                }
            ],
        }
    }
    frame = parse_yahoo_chart(payload)
    assert list(frame.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert frame["adj_close"].tolist() == [90.0, 90.9]


def test_parse_yahoo_chart_raises_on_error():
    with pytest.raises(ValueError):
        parse_yahoo_chart({"chart": {"error": {"code": "Not Found"}, "result": None}})


def test_parse_fred_keeps_missing_days():
    frame = parse_fred_csv("observation_date,DTB3\n2020-01-01,.\n2020-01-02,1.5\n2020-01-03,\n")
    assert frame["value"].isna().tolist() == [True, False, True]
    assert frame["value"].iloc[1] == 1.5


def test_as_known_applies_the_publication_lag():
    cal = sessions(6)
    series = pd.Series(np.arange(6.0), index=cal)
    known = as_known(series, cal, lag=1)
    assert np.isnan(known.iloc[0])
    # On day t only the value from day t - 1 is visible.
    assert known.iloc[1:].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_as_known_never_reads_ahead():
    cal = sessions(30)
    series = pd.Series(np.random.default_rng(0).normal(size=30), index=cal)
    full = as_known(series, cal, lag=1)
    for cut in (5, 12, 29):
        part = as_known(series.iloc[: cut + 1], cal[: cut + 1], lag=1)
        pd.testing.assert_series_equal(part, full.iloc[: cut + 1])


def test_as_known_rejects_negative_lag():
    cal = sessions(3)
    with pytest.raises(ValueError):
        as_known(pd.Series(1.0, index=cal), cal, lag=-1)


def test_as_known_stops_carrying_stale_values():
    cal = sessions(10)
    series = pd.Series([1.0], index=cal[:1])
    known = as_known(series, cal, lag=0, max_stale=3)
    assert known.notna().sum() == 4


def test_build_uses_yesterdays_rate_for_todays_cash():
    cal = sessions(5)
    prices = {"A": pd.Series([100.0, 101, 102, 103, 104], index=cal)}
    rate = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=cal)
    panel = build(prices, rate, cash_lag=1)
    assert panel.cash.iloc[0] == 0.0
    assert panel.cash.iloc[2] == pytest.approx(cash_return(pd.Series([2.0])).iloc[0])
    assert panel.returns["A"].iloc[1] == pytest.approx(0.01)


def test_build_starts_when_every_asset_has_a_price():
    cal = sessions(6)
    prices = {
        "A": pd.Series(100.0, index=cal),
        "B": pd.Series(50.0, index=cal[2:]),
    }
    panel = build(prices, pd.Series(1.0, index=cal))
    assert panel.calendar[0] == cal[2]
    assert panel.truncate(cal[3]).calendar[-1] == cal[3]


def test_quality_flags_bad_prices():
    cal = sessions(40)
    clean = pd.Series(100.0 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, 40)), index=cal)
    assert quality.check_prices("X", clean, calendar=cal) == []

    jump = clean.copy()
    jump.iloc[20:] *= 2
    assert [i.check for i in quality.check_prices("X", jump)] == ["large_move"]

    stale = clean.copy()
    stale.iloc[10:20] = stale.iloc[10]
    assert "stale_price" in [i.check for i in quality.check_prices("X", stale)]

    holes = clean.drop(cal[5:8])
    assert "missing_sessions" in [i.check for i in quality.check_prices("X", holes, calendar=cal)]

    negative = clean.copy()
    negative.iloc[3] = -1
    issues = quality.check_prices("X", negative)
    assert issues[0].severity == "error"
    with pytest.raises(ValueError):
        quality.raise_on_errors(issues)

    doubled = pd.concat([clean, clean.iloc[:1]])
    assert quality.check_prices("X", doubled)[0].check == "duplicate_dates"


def test_quality_flags_old_data():
    cal = sessions(10)
    assert quality.check_freshness("X", cal, cal[-1]) == []
    assert quality.check_freshness("X", cal, cal[-1] + pd.Timedelta(days=30))[0].check == "stale_series"


def test_store_round_trip(tmp_path):
    store = Store(tmp_path)
    frame = pd.DataFrame({"value": [1.5, np.nan, 2.5]}, index=sessions(3))
    entry = store.save("R", frame, "fred", "R")
    assert entry["rows"] == 3 and len(entry["sha256"]) == 64
    back = store.load("R")
    assert back["value"].iloc[0] == 1.5 and np.isnan(back["value"].iloc[1])
    assert store.manifest()["R"]["first"] == "2020-01-01"
    with pytest.raises(FileNotFoundError):
        store.load("missing")
