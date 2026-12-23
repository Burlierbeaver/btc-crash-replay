import argparse
from pathlib import Path

import pandas as pd

from .surface import replay, spread, track
from .tape import demo, fetch, prepare


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay a Bitcoin options crash.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download real trades from Deribit (needs the 'live' extra)")
    f.add_argument("--start", default="2025-10-10 20:00", help="UTC")
    f.add_argument("--end", default="2025-10-10 23:00", help="UTC")
    f.add_argument("--coin", default="BTC")
    f.add_argument("--save", default="cache/tape.csv.gz")
    d = sub.add_parser("demo", help="replay a simulated crash, no download")
    r = sub.add_parser("replay", help="replay a downloaded tape")
    r.add_argument("--tape", default="cache/tape.csv.gz")
    for p in (d, r):
        p.add_argument("--every", type=float, default=2, help="minutes per frame")
        p.add_argument("--out", default="out")
        p.add_argument("--no-gif", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        tape = fetch(a.start, a.end, a.coin)
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        tape.to_csv(a.save, index=False)
        print(f"saved {len(tape):,} trades to {a.save}")
        return
    trades = prepare(demo() if a.cmd == "demo" else pd.read_csv(a.tape))
    label = "Implied volatility, simulated crash" if a.cmd == "demo" else "Implied volatility from Deribit trades"
    frames = list(replay(trades, a.every))
    if not frames:
        raise SystemExit("The tape is too short: it needs more than 20 minutes.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tracked = track(frames)
    tracked.rename_axis("time").to_csv(out / "volatility.csv")
    table, high, low = spread(tracked)
    fall = tracked.price[low] / tracked.price[high] - 1
    print(f"{len(trades):,} trades, {label.lower()}")
    print(f"price fell {-fall:.1%} between {high:%H:%M} and {low:%H:%M} UTC\n")
    print(table.to_string(float_format="{:.1f}".format))

    from .plot import animate, tenors

    tenors(tracked, out / "tenors.png")
    if not a.no_gif:
        animate(frames, out / "replay.gif", label, still=out / "peak.png")
    print(f"\nresults in {out}/")


if __name__ == "__main__":
    main()
