"""Distribution and volatility report for one price series.

Usage:
    python examples/return_report.py prices.csv --date-col date --price-col close --out examples/output

The CSV only needs a date column and a price column. I don't ship market
data in this repo; point the script at whatever daily closes you have.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_toolkit import distribution as dist
from quant_toolkit import returns as rets
from quant_toolkit import volatility as vol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--date-col", default="date")
    ap.add_argument("--price-col", default="close")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--out", default="examples/output")
    args = ap.parse_args()

    raw = pd.read_csv(args.csv, comment="#", parse_dates=[args.date_col])
    prices = raw.set_index(args.date_col)[args.price_col].loc[args.start:args.end]
    r = rets.log_returns(prices)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    m = dist.moments(r)
    jb = dist.jarque_bera(r)
    fn, ft = dist.fit_normal(r), dist.fit_student_t(r)
    events = dist.sigma_event_table(r, t_fit=ft)
    ew = vol.ewma_variance(r)
    sigma_next = ew.attrs["next_sigma"]

    print(f"{r.index[0].date()} to {r.index[-1].date()}, {m.n:,} daily returns")
    print(f"daily std {m.std:.4%}, skew {m.skew:.3f}, excess kurtosis {m.excess_kurtosis:.2f}")
    print(f"Jarque-Bera {jb.statistic:,.0f} (skew part {jb.skew_part:,.0f}, kurtosis part {jb.kurtosis_part:,.0f})")
    print(f"AIC normal {fn.aic:,.1f} vs t {ft.aic:,.1f}, t df = {ft.params['df']:.2f}")
    print("\nk-sigma days (unconditional sigma):")
    print(events.round(3).to_string())
    cond = (ew["z"].abs() > 4).sum()
    print(f"\n4-sigma days measured with EWMA sigma instead: {cond}")
    print(f"next-day EWMA sigma {sigma_next:.2%} (long-run {m.std:.2%})")
    print(vol.move_ranges(float(prices.iloc[-1]), sigma_next).round(1).to_string())
    print(vol.downside_probabilities(sigma_next, ew["z"]).round(4).to_string())

    _plot_qq(r, ft, out / "qq.png")
    _plot_vol(ew, m.std, out / "ewma_vol.png")
    print(f"\ncharts written to {out}/")


def _plot_qq(r, ft, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    qn = dist.qq_points(r, "normal")
    axes[0].scatter(qn["theoretical"], qn["sample"], s=4, alpha=0.5)
    lim = [qn["theoretical"].min(), qn["theoretical"].max()]
    axes[0].plot(lim, lim, color="crimson")
    axes[0].set(title="vs normal (std units)", xlabel="theoretical", ylabel="sample")
    qt = dist.qq_points(r, "t", ft)
    axes[1].scatter(qt["theoretical"], qt["sample"], s=4, alpha=0.5)
    lim = [qt["sample"].min(), qt["sample"].max()]
    axes[1].plot(lim, lim, color="crimson")
    axes[1].set(title=f"vs Student t (df={ft.params['df']:.1f})", xlabel="theoretical", ylabel="sample")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_vol(ew, long_run, path):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    (ew["sigma"] * 100).plot(ax=ax, lw=0.8, label="EWMA daily sigma")
    ax.axhline(long_run * 100, color="crimson", ls="--", lw=1, label="full-sample std")
    ax.set(ylabel="% per day", xlabel="")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
