"""Fit a smooth volatility surface to scattered trades, using only past trades."""
import numpy as np
import pandas as pd

Z = np.linspace(-2, 2, 25)              # strike distance: 1 unit is a 50%-vol standard deviation
DAYS = np.geomspace(1, 90, 22)          # time to expiry
TENORS = (1, 3, 10, 30, 90)


def fit(trades, now, z=Z, days=DAYS, half_life=4.0, window=30.0, width_z=0.45, width_t=0.45):
    """IV on a z x days grid at time `now` (ms). NaN where too few trades are nearby.

    Each grid point is a small weighted regression: nearby strikes, nearby expiries
    and recent trades count most. half_life and window are in minutes.
    """
    age = (now - trades["timestamp"].to_numpy()) / 60_000
    use = (age >= 0) & (age <= window)
    tz, tl = trades["z"].to_numpy()[use], np.log(trades["years"].to_numpy()[use] * 365)
    iv, fresh = trades["iv"].to_numpy()[use], 0.5 ** (age[use] / half_life)
    out = np.full((len(z), len(days)), np.nan)
    if use.sum() < 20:
        return out
    for j, l in enumerate(np.log(days)):
        wt = fresh * np.exp(-0.5 * ((tl - l) / width_t) ** 2)
        for i, zi in enumerate(z):
            dz, dl = tz - zi, tl - l
            w = wt * np.exp(-0.5 * (dz / width_z) ** 2)
            total = w.sum()
            if total**2 / max((w**2).sum(), 1e-300) < 5 or total < 0.05:
                continue  # fewer than about five trades' worth of evidence
            x = np.column_stack([np.ones_like(dz), dz, dl, dz**2])
            a = x.T @ (x * w[:, None])
            a[[1, 2, 3], [1, 2, 3]] += total * np.array([1e-3, 1e-2, 1e-3])  # keep sparse spots stable
            b = np.linalg.solve(a, x.T @ (w * iv))
            near = w > w.max() * 0.05
            out[i, j] = np.clip(b[0], iv[near].min(), iv[near].max())
    return out


def replay(trades, every=2.0, warmup=20.0):
    """Yield (time in ms, price, surface) through the tape."""
    t = trades["timestamp"].to_numpy()
    p = trades["index_price"].to_numpy()
    for now in np.arange(t[0] + warmup * 60_000, t[-1] + 1, every * 60_000):
        yield int(now), float(p[np.searchsorted(t, now, "right") - 1]), fit(trades, now)


def track(frames):
    """At-the-money volatility per tenor and put skew over time."""
    mid = len(Z) // 2
    lo, hi = np.abs(Z + 1).argmin(), np.abs(Z - 1).argmin()
    rows = {}
    for now, price, s in frames:
        row = {"price": price, "skew_3d": np.nan}
        for d in TENORS:
            j = np.abs(np.log(DAYS / d)).argmin()
            row[f"{d}d"] = s[mid, j]
            if d == 3:
                row["skew_3d"] = s[lo, j] - s[hi, j]
        rows[pd.Timestamp(now, unit="ms")] = row
    return pd.DataFrame(rows).T


def spread(tracked):
    """How far and how fast each expiry reacted.

    minutes_to_half counts from the moment the price starts its largest fall.
    """
    price = tracked["price"]
    low = (price / price.cummax() - 1).idxmin()
    high = price[:low].idxmax()
    out = {}
    for d in TENORS:
        v = tracked[f"{d}d"].dropna()
        if v[:high].empty or v[high:].empty:
            continue
        calm = v[:high].median()
        peak = v[high:].max()
        half = v[high:][v[high:] >= calm + (peak - calm) / 2].index[0]
        out[f"{d}d"] = {"calm": calm, "peak": peak, "rise": peak - calm,
                        "minutes_to_half": (half - high).total_seconds() / 60}
    return pd.DataFrame(out).T, high, low
