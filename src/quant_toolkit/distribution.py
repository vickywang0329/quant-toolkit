"""How far are daily returns from a normal distribution?

Everything here works on a 1-D array or Series of returns (log returns in my
own use). Nothing is annualised; that is left to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Moments:
    n: int
    mean: float
    std: float          # sample standard deviation (ddof=1)
    skew: float         # bias-corrected
    excess_kurtosis: float  # bias-corrected, normal = 0


@dataclass(frozen=True)
class JarqueBera:
    statistic: float
    p_value: float
    skew_part: float      # n/6 * S^2
    kurtosis_part: float  # n/24 * (K-3)^2


@dataclass(frozen=True)
class Fit:
    name: str
    params: dict
    log_likelihood: float
    aic: float


def moments(x) -> Moments:
    x = _as_array(x)
    return Moments(
        n=len(x),
        mean=float(x.mean()),
        std=float(x.std(ddof=1)),
        skew=float(stats.skew(x, bias=False)),
        excess_kurtosis=float(stats.kurtosis(x, fisher=True, bias=False)),
    )


def jarque_bera(x) -> JarqueBera:
    """JB = n/6 * (S^2 + (K-3)^2 / 4), with the plain (biased) moments.

    Under normality it is chi-square with 2 degrees of freedom. I also return
    the two parts separately because the useful question is usually *which*
    one is rejecting normality (for daily equity returns it's the kurtosis).
    """
    x = _as_array(x)
    n = len(x)
    d = x - x.mean()
    m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
    s = m3 / m2**1.5
    k = m4 / m2**2
    skew_part = n / 6 * s**2
    kurt_part = n / 24 * (k - 3) ** 2
    jb = skew_part + kurt_part
    return JarqueBera(float(jb), float(stats.chi2.sf(jb, 2)), float(skew_part), float(kurt_part))


def fit_normal(x) -> Fit:
    x = _as_array(x)
    mu, sigma = x.mean(), x.std(ddof=0)  # MLE uses ddof=0
    ll = stats.norm.logpdf(x, mu, sigma).sum()
    return Fit("normal", {"loc": float(mu), "scale": float(sigma)}, float(ll), float(2 * 2 - 2 * ll))


def fit_student_t(x) -> Fit:
    """Location-scale Student t fitted by maximum likelihood (scipy does the search)."""
    x = _as_array(x)
    nu, loc, scale = stats.t.fit(x)
    ll = stats.t.logpdf(x, nu, loc, scale).sum()
    return Fit("student_t", {"df": float(nu), "loc": float(loc), "scale": float(scale)}, float(ll), float(2 * 3 - 2 * ll))


def sigma_event_table(x, ks=(3, 4, 5, 6), t_fit: Fit | None = None) -> pd.DataFrame:
    """Count days with |r - mean| > k * std and compare with what the models expect.

    The std here is the full-sample (unconditional) one. Columns:
    observed, expected_normal, expected_t, years_per_event_normal.
    """
    x = _as_array(x)
    n = len(x)
    mu, sd = x.mean(), x.std(ddof=1)
    z = (x - mu) / sd
    if t_fit is None:
        t_fit = fit_student_t(x)
    nu, loc, scale = (t_fit.params[k] for k in ("df", "loc", "scale"))
    rows = []
    for k in ks:
        p_norm = 2 * stats.norm.sf(k)
        up, dn = mu + k * sd, mu - k * sd
        p_t = stats.t.sf((up - loc) / scale, nu) + stats.t.cdf((dn - loc) / scale, nu)
        rows.append({
            "k": k,
            "observed": int((np.abs(z) > k).sum()),
            "expected_normal": n * p_norm,
            "expected_t": n * p_t,
            "years_per_event_normal": 1 / (p_norm * 252),
        })
    return pd.DataFrame(rows).set_index("k")


def qq_points(x, dist: str = "normal", t_fit: Fit | None = None) -> pd.DataFrame:
    """Theoretical vs sample quantiles with plotting positions p_i = (i - 0.5) / n.

    For dist="normal" both columns are in standard-deviation units; for
    dist="t" both are in return units, using the fitted t.
    """
    x = np.sort(_as_array(x))
    n = len(x)
    p = (np.arange(1, n + 1) - 0.5) / n
    if dist == "normal":
        theo = stats.norm.ppf(p)
        sample = (x - x.mean()) / x.std(ddof=1)
    elif dist == "t":
        t_fit = t_fit or fit_student_t(x)
        theo = stats.t.ppf(p, t_fit.params["df"], t_fit.params["loc"], t_fit.params["scale"])
        sample = x
    else:
        raise ValueError("dist must be 'normal' or 't'")
    return pd.DataFrame({"theoretical": theo, "sample": sample})


def _as_array(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if len(a) < 10:
        raise ValueError("need at least 10 finite observations")
    return a
