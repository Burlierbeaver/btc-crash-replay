# btc-crash-replay

Rebuilds the Bitcoin options volatility surface minute by minute through a crash, and measures how fear spreads from options expiring tomorrow to options expiring in months.

![Volatility surface during a simulated crash](docs/replay.gif)

> **The replay above is simulated** and dated 2030 so it cannot be mistaken for a real event. The downloader for real Deribit trades is included and tested against a mock server, but has not yet been run against the live service.

## Run it

```bash
pip install -e .
btc-crash-replay demo
```

To replay the real crash of 10 October 2025 (no account needed):

```bash
pip install -e ".[live]"
btc-crash-replay fetch --start "2025-10-10 20:00" --end "2025-10-10 23:00"
btc-crash-replay replay
```

## What it measures

For each time to expiry: volatility before the fall, its peak, and how many minutes after the price high it took to get halfway there. In the simulated crash:

| Expiry | Calm | Peak | Rise | Minutes to half |
|---|---|---|---|---|
| 1 day | 38.1 | 106.2 | 68.1 | 20 |
| 3 days | 39.6 | 74.8 | 35.2 | 26 |
| 10 days | 41.5 | 56.8 | 15.3 | 32 |
| 30 days | 43.2 | 51.1 | 7.8 | 38 |
| 90 days | 44.8 | 49.1 | 4.3 | 44 |

![Volatility by expiry](docs/tenors.png)

The simulation was built so that short expiries react first and most. The table shows the method recovers that pattern. It is not a finding about real markets.

## How it works

1. Every option trade carries an implied volatility: the size of price swings its price implies.
2. Drop broken prints, options in their final two hours, and deep in-the-money trades.
3. Measure strikes in standard deviations from the current price, so one-day and three-month options share an axis.
4. At each point, fit a small weighted regression where close strikes, close expiries and recent trades count most. Only past trades are used.
5. Leave a gap where there are too few trades, rather than guessing.

## Limits

- Long-dated options trade less often, so part of any measured delay can be a lack of trades rather than slow repricing.
- The fit does not enforce no-arbitrage rules. Use it to look and measure, not to price.

## Tests

`pip install -e ".[dev]" && pytest`. They check the fitted surface against the known true one.

Not investment advice.
