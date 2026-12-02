"""Conditional volatility (EWMA) and what it implies for tomorrow.

The one rule I care most about here: the volatility used to judge day t is
built only from returns up to day t-1. Otherwise every "4-sigma" count is
quietly peeking at the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

RISKMETRICS_LAMBDA = 0.94


def ewma_variance(returns: pd.Series, lam: float = RISKMETRICS_LAMBDA, warmup: int = 60) -> pd.DataFrame:
    """EWMA variance with no look-ahead.

    sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_{t-1}^2

    Returns a DataFrame indexed like `returns` with:
      sigma      - volatility forecast for that day (known before the day starts)
      z          - r_t / sigma_t
    plus the attribute `next_sigma` (forecast for the next, unseen day) stored
    in df.attrs. The first `warmup` days only seed the recursion and are
    dropped from the output.
    """
    if not 0 < lam < 1:
        raise ValueError("lam must be between 0 and 1")
    r = pd.Series(returns).dropna().astype(float)
    if len(r) <= warmup:
        raise ValueError(f"need more than {warmup} returns")
    x = r.to_numpy()
    var = np.empty(len(x) + 1)
    var[0] = x[:warmup].var()
    for i in range(1, len(x) + 1):
        var[i] = lam * var[i - 1] + (1 - lam) * x[i - 1] ** 2
    sigma = np.sqrt(var[:-1])
    out = pd.DataFrame({"r": x, "sigma": sigma, "z": x / sigma}, index=r.index).iloc[warmup:]
    out.attrs["next_sigma"] = float(np.sqrt(var[-1]))
    out.attrs["lam"] = lam
    return out


def half_life(lam: float = RISKMETRICS_LAMBDA) -> float:
    """Days until a shock's weight in the EWMA halves (about 11 for 0.94)."""
    return float(np.log(0.5) / np.log(lam))


def decay_path(current_sigma: float, long_run_sigma: float, days=(5, 10, 20, 40), lam: float = RISKMETRICS_LAMBDA) -> pd.Series:
    """Where the EWMA forecast drifts if every coming day is an ordinary day.

    The excess variance over the long-run level shrinks by lam each day.
    """
    excess = current_sigma**2 - long_run_sigma**2
    return pd.Series({d: float(np.sqrt(max(long_run_sigma**2 + excess * lam**d, 0.0))) for d in days}, name="sigma")


def move_ranges(price: float, sigma: float, ks=(1, 2)) -> pd.DataFrame:
    """Price levels k sigmas up and down from `price` (sigma is a log-return sigma)."""
    rows = [{"k": k, "down": price * np.exp(-k * sigma), "up": price * np.exp(k * sigma),
             "points": price * sigma * k} for k in ks]
    return pd.DataFrame(rows).set_index("k")


def downside_probabilities(sigma: float, std_residuals, ks=(1, 2, 3)) -> pd.DataFrame:
    """P(tomorrow's log return < -k * sigma) three ways.

    normal     - standard normal tail
    student_t  - t fitted to the standardised residuals z = r / sigma
    historical - filtered historical simulation: share of past z below -k

    `std_residuals` should be the `z` column from `ewma_variance`.
    """
    z = np.asarray(std_residuals, dtype=float)
    z = z[np.isfinite(z)]
    nu, loc, scale = stats.t.fit(z)
    rows = []
    for k in ks:
        rows.append({
            "k": k,
            "move": float(np.exp(-k * sigma) - 1),
            "normal": float(stats.norm.cdf(-k)),
            "student_t": float(stats.t.cdf((-k - loc) / scale, nu)),
            "historical": float((z < -k).mean()),
        })
    return pd.DataFrame(rows).set_index("k")
