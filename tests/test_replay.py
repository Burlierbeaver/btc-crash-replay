import numpy as np
import pandas as pd
import pytest

from crashreplay.surface import DAYS, Z, fit, replay, spread, track
from crashreplay.tape import demo, demo_shock, fetch, parse, prepare, to_ms, true_surface


@pytest.fixture(scope="module")
def trades():
    return prepare(demo(seed=2))


def test_parse_name():
    ms, strike, kind = parse("BTC-10OCT25-117000-C")
    assert pd.Timestamp(ms, unit="ms") == pd.Timestamp("2025-10-10 08:00")
    assert (strike, kind) == (117000, "C")
    assert parse("BTC-3JAN30-90000-P")[1] == 90000
    with pytest.raises(ValueError):
        parse("BTC-PERPETUAL")


def test_prepare_drops_bad_trades():
    row = lambda name, iv: {"timestamp": to_ms("2025-10-10 20:00"), "instrument_name": name, "iv": iv,
                            "index_price": 117000, "amount": 1}
    df = prepare(pd.DataFrame([row("BTC-17OCT25-117000-C", 50), row("BTC-17OCT25-117000-C", 0),
                               row("BTC-17OCT25-60000-C", 50), row("BTC-17OCT25-117000-C", None)]))
    assert len(df) == 1
    assert df.years[0] * 365 == pytest.approx(6.5)


@pytest.mark.parametrize("minute,limit", [(55, 1.0), (150, 3.0)])
def test_recovers_the_true_surface(trades, minute, limit):
    now = to_ms("2030-01-15 20:00") + minute * 60_000
    got = fit(trades, now)
    z, d = np.meshgrid(Z, DAYS, indexing="ij")
    err = np.abs(got - true_surface(z, d / 365, demo_shock(minute, d)))
    centre = np.abs(z) <= 1
    assert np.isfinite(got[centre]).mean() > 0.95
    assert np.nanmean(err[centre]) < limit


def test_fit_ignores_later_trades(trades):
    now = to_ms("2030-01-15 20:50")
    later = trades.copy()
    later.loc[later.timestamp > now, "iv"] = 400
    assert np.array_equal(fit(trades, now), fit(later, now), equal_nan=True)


def test_empty_regions_stay_empty(trades):
    short = trades[trades.years < 5 / 365]
    s = fit(short, to_ms("2030-01-15 20:50"))
    assert np.isnan(s[:, -1]).all() and np.isfinite(s[len(Z) // 2, 0])


def test_short_expiries_move_first_and_most(trades):
    table, high, low = spread(track(replay(trades, every=3)))
    assert table.rise.is_monotonic_decreasing
    assert table.minutes_to_half["1d"] < table.minutes_to_half["30d"]
    assert high < low


def test_fetch_pages_without_losing_or_repeating_trades():
    base = to_ms("2025-10-10 20:00")
    stamps = [0, 1, 2, 2, 2, 3, 9]  # several trades share a millisecond
    book = [{"trade_id": str(i), "timestamp": base + s, "instrument_name": "BTC-17OCT25-117000-C", "iv": 50.0,
             "index_price": 1.0, "amount": 1.0} for i, s in enumerate(stamps)]

    class Http:
        def get(self, url, params, timeout):
            hit = [t for t in book if params["start_timestamp"] <= t["timestamp"] <= params["end_timestamp"]]

            class R:
                raise_for_status = staticmethod(lambda: None)
                json = staticmethod(lambda: {"result": {"trades": hit[:4], "has_more": len(hit) > 4}})

            return R

    got = fetch("2025-10-10 20:00", "2025-10-10 20:01", session=Http())
    assert len(got) == len(book)
    assert got.timestamp.is_monotonic_increasing
