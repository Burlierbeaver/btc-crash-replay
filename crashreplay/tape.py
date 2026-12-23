"""Option trades: download from Deribit, or make a simulated crash."""
import re

import numpy as np
import pandas as pd

URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
YEAR_MS = 365 * 86_400_000
NAME = re.compile(r"^(?P<coin>[A-Z]+)-(?P<expiry>\d{1,2}[A-Z]{3}\d{2})-(?P<strike>\d+)-(?P<kind>[CP])$")


def parse(name):
    """'BTC-10OCT25-117000-C' -> (expiry in ms, strike, 'C'). Options expire at 08:00 UTC."""
    m = NAME.match(name)
    if not m:
        raise ValueError(f"not an option name: {name}")
    expiry = pd.to_datetime(m["expiry"].title(), format="%d%b%y") + pd.Timedelta(hours=8)
    return int(expiry.timestamp() * 1000), float(m["strike"]), m["kind"]


def to_ms(when):
    t = pd.Timestamp(when)
    return int((t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")).timestamp() * 1000)


def fetch(start, end, coin="BTC", session=None):
    """Every public option trade between two UTC times, oldest first."""
    import requests

    http = session or requests
    at, stop, seen = to_ms(start), to_ms(end), {}
    while at <= stop:
        r = http.get(URL, timeout=30, params={"currency": coin, "kind": "option", "start_timestamp": at,
                                              "end_timestamp": stop, "count": 1000, "sorting": "asc"})
        r.raise_for_status()
        page = r.json()["result"]
        before = len(seen)
        seen.update((t["trade_id"], t) for t in page["trades"])
        if not page["has_more"] or not page["trades"]:
            break
        last = max(t["timestamp"] for t in page["trades"])
        # Ask again from the last millisecond, since it may have been cut in half.
        at = last if len(seen) > before and last > at else last + 1
    if not seen:
        raise SystemExit("Deribit returned no trades for that window.")
    cols = ["timestamp", "instrument_name", "iv", "index_price", "amount"]
    return pd.DataFrame(seen.values()).reindex(columns=cols).sort_values("timestamp", ignore_index=True)


def prepare(tape):
    """Add time to expiry and strike distance, and drop unusable trades."""
    df = tape.dropna(subset=["iv", "index_price"]).copy()
    parsed = {n: parse(n) for n in df.instrument_name.unique()}
    df["expiry"] = df.instrument_name.map(lambda n: parsed[n][0])
    df["strike"] = df.instrument_name.map(lambda n: parsed[n][1])
    df["kind"] = df.instrument_name.map(lambda n: parsed[n][2])
    df["years"] = (df.expiry - df.timestamp) / YEAR_MS
    df = df[(df.years > 2 / 24 / 365) & df.iv.between(5, 500)]  # final hours and broken prints
    df["z"] = np.log(df.strike / df.index_price) / (0.5 * np.sqrt(df.years))
    # Deep in-the-money options barely depend on volatility, so their IV is mostly noise.
    itm = np.where(df.kind == "C", -df.z, df.z)
    return df[(itm < 0.75) & (df.z.abs() < 3.5)].reset_index(drop=True)


# ---- simulated crash -------------------------------------------------------

def true_surface(z, years, shock):
    """Volatility in percent. A shock hits short expiries hardest and lifts the put side."""
    days = years * 365
    hit = shock * np.exp(-np.log(np.maximum(days, 0.5)) / 1.6)
    return 38 + 1.5 * np.log(np.maximum(days, 0.5)) + 70 * hit - (1.2 + 9 * hit) * z + 1.6 * z**2


def demo_shock(minute, days=1.0):
    """0 before the crash, 1 at its peak. Longer expiries react later."""
    m = np.asarray(minute, float) - 60 - 5 * np.log(np.maximum(days, 1))
    return np.where(m < 0, 0, (1 - np.exp(-np.maximum(m, 0) / 7)) * np.exp(-np.maximum(m - 25, 0) / 90))


def demo(seed=0, trades=14_000, minutes=180):
    """An invented crash dated 2030, so it cannot be mistaken for a real one."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2030-01-15 20:00", tz="UTC")
    grid = np.arange(minutes + 1)
    drop = -0.11 * demo_shock(grid) * (1 - 0.35 * np.clip((grid - 90) / 90, 0, 1))
    price = 100_000 * np.exp(drop + np.cumsum(rng.normal(0, 0.0006, len(grid))))
    rate = 1 + 5 * demo_shock(grid)
    minute = np.sort(rng.choice(grid[:-1], trades, p=rate[:-1] / rate[:-1].sum()) + rng.random(trades))
    s = np.interp(minute, grid, price)
    d = np.array([1, 2, 3, 10, 17, 31, 45, 73, 164])
    expiries = [(t0.normalize() + pd.Timedelta(days=int(k), hours=8)) for k in d]
    pick = rng.choice(len(d), trades, p=np.array([20, 14, 10, 14, 10, 12, 7, 8, 5]) / 100)
    stamp = t0.value // 10**6 + (minute * 60_000).astype(np.int64)
    exp_ms = np.array([e.value // 10**6 for e in expiries])[pick]
    years = (exp_ms - stamp) / YEAR_MS
    z = rng.normal(-0.2, 1.0, trades).clip(-2.8, 2.8)
    strike = np.maximum(500, np.round(s * np.exp(z * 0.5 * np.sqrt(years)) / 500) * 500)
    z = np.log(strike / s) / (0.5 * np.sqrt(years))
    iv = true_surface(z, years, demo_shock(minute, years * 365)) + rng.normal(0, 1.2, trades)
    names = [f"BTC-{expiries[p]:%-d%b%y}-{k:.0f}-{'C' if x > 0 else 'P'}".upper() for p, k, x in zip(pick, strike, z)]
    return pd.DataFrame({"timestamp": stamp, "instrument_name": names, "iv": iv.round(2), "index_price": s.round(2),
                         "amount": rng.choice([0.1, 0.5, 1, 5], trades)})
