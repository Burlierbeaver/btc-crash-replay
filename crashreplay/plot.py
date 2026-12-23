import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

from .surface import DAYS, TENORS, Z

BG = "#05060f"


def animate(frames, path, label, still=None):
    x, y = np.meshgrid(Z, np.log(DAYS), indexing="ij")
    every = np.concatenate([f[2][np.isfinite(f[2])] for f in frames])
    lo, hi = np.quantile(every, 0.002), np.quantile(every, 0.998)
    prices = np.array([f[1] for f in frames])
    fig = plt.figure(figsize=(8, 6.6), facecolor=BG)
    ax = fig.add_axes([-0.06, 0.12, 1.12, 0.84], projection="3d", facecolor=BG)
    line = fig.add_axes([0.05, 0.03, 0.9, 0.11], facecolor=BG)
    line.axis("off")
    line.set(xlim=(0, len(frames) - 1), ylim=(prices.min(), prices.max()))
    trace = line.plot([], [], color="#ff4d5a", lw=2)[0]
    clock = fig.text(0.05, 0.935, "", color="white", fontsize=15, weight="bold")
    fig.text(0.05, 0.9, label, color="#93a0bd", fontsize=10)
    tag = fig.text(0.95, 0.93, "", color="white", fontsize=19, weight="bold", ha="right")
    fig.text(0.95, 0.9, "Bitcoin price", color="#93a0bd", fontsize=10, ha="right")
    norm = plt.Normalize(lo, hi)

    def draw(k):
        now, price, s = frames[k]
        ax.clear()
        ax.set_facecolor(BG)
        ax.plot_surface(x, y, np.ma.masked_invalid(s), facecolors=plt.get_cmap("turbo")(norm(np.nan_to_num(s, nan=lo))),
                        rstride=1, cstride=1, linewidth=0.2, edgecolor=(0, 0, 0, 0.25), shade=False)
        ax.set(xlim=(Z[0], Z[-1]), ylim=(0, np.log(DAYS[-1])), zlim=(lo, hi))
        ax.set_xticks([-2, 0, 2], ["low strikes", "at the money", "high strikes"], fontsize=8)
        ax.set_yticks(np.log([2, 7, 30, 90]), ["2 days", "1 week", "1 month", "3 months"], fontsize=8)
        ax.tick_params(colors="#93a0bd")
        ax.zaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((0.03, 0.05, 0.1, 1))
            a._axinfo["grid"].update(color="#17304a", linewidth=0.5)
        ax.view_init(24, -122 + 16 * k / len(frames))
        clock.set_text(f"{pd.Timestamp(now, unit='ms'):%-d %b %Y, %H:%M} UTC")
        tag.set_text(f"${price:,.0f}")
        tag.set_color("#ff4d5a" if price < prices[: k + 1].max() * 0.98 else "white")
        trace.set_data(np.arange(k + 1), prices[: k + 1])

    if still:
        draw(int(np.nanargmax([np.nanmax(f[2]) for f in frames])))
        fig.savefig(still, dpi=110, facecolor=BG)
    FuncAnimation(fig, draw, frames=len(frames)).save(path, writer="pillow", fps=10, dpi=68)
    plt.close(fig)


def tenors(tracked, path):
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[1, 2], facecolor=BG)
    a.plot(tracked.price, color="#ff4d5a", lw=1.8)
    a.set_title("Bitcoin price ($)", color="white", loc="left")
    for d, c in zip(TENORS, plt.get_cmap("plasma_r")(np.linspace(0.1, 0.8, len(TENORS)))):
        b.plot(tracked[f"{d}d"], color=c, lw=1.8, label=f"{d} day" + "s" * (d > 1))
    b.set_title("At-the-money volatility by time to expiry (%)", color="white", loc="left")
    b.legend(frameon=False, labelcolor="white", ncols=len(TENORS))
    for ax in (a, b):
        ax.set_facecolor(BG)
        ax.tick_params(colors="#93a0bd")
        ax.grid(alpha=0.12)
        for s in ax.spines.values():
            s.set_visible(False)
    b.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)
