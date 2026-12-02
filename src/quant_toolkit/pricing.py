"""Black-Scholes pricing, Greeks, and an implied volatility solver that doesn't blow up.

Conventions: continuous rates, T in years, sigma as a decimal (0.35 = 35%).
Vega is per 1.00 of volatility; divide by 100 for "per vol point".
"""

from __future__ import annotations

import math

from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma, q=0.0):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S, K, T and sigma must be positive")
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    return d1, d1 - v


def bs_price(S, K, T, r, sigma, kind="call", q=0.0) -> float:
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    if kind == "put":
        return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)
    raise ValueError("kind must be 'call' or 'put'")


def greeks(S, K, T, r, sigma, kind="call", q=0.0) -> dict:
    """Delta, gamma, vega, theta (per year) from the closed form."""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_q, disc_r = math.exp(-q * T), math.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = disc_q * pdf / (S * sigma * math.sqrt(T))
    vega = S * disc_q * pdf * math.sqrt(T)
    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (-S * disc_q * pdf * sigma / (2 * math.sqrt(T))
                 - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1))
    elif kind == "put":
        delta = disc_q * (norm.cdf(d1) - 1)
        theta = (-S * disc_q * pdf * sigma / (2 * math.sqrt(T))
                 + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1))
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def central_difference(f, x: float, h: float = 1e-5) -> float:
    """f'(x) ~ (f(x+h) - f(x-h)) / 2h.

    h around 1e-5 is the sweet spot for smooth double-precision functions:
    much bigger and the approximation error dominates, much smaller and
    subtracting two nearly equal numbers wipes out the significant digits.
    """
    return (f(x + h) - f(x - h)) / (2 * h)


def implied_vol(price, S, K, T, r, kind="call", q=0.0, lo=1e-4, hi=5.0,
                tol=1e-10, max_iter=200) -> float:
    """Implied volatility: Newton steps, guarded by a bisection bracket.

    Plain Newton fails on deep out-of-the-money options because vega is
    almost zero and one step can jump to thousands of percent. Here every
    Newton step that would leave the current bracket [lo, hi] is replaced by
    a bisection step, and the bracket shrinks after every price evaluation,
    so the solver always converges if a solution exists in [lo, hi].
    """
    p_lo = bs_price(S, K, T, r, lo, kind, q) - price
    p_hi = bs_price(S, K, T, r, hi, kind, q) - price
    if p_lo > 0 or p_hi < 0:
        raise ValueError("price is outside the range reachable with sigma in [lo, hi]")
    sigma = 0.5 * (lo + hi) if not (lo < 0.2 < hi) else 0.2
    for _ in range(max_iter):
        diff = bs_price(S, K, T, r, sigma, kind, q) - price
        if abs(diff) < tol:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = greeks(S, K, T, r, sigma, kind, q)["vega"]
        step = sigma - diff / vega if vega > 1e-12 else None
        sigma = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-14:
            return sigma
    raise RuntimeError("implied_vol did not converge")
