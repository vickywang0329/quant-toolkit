"""Turning prices into returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns ln(P_t / P_{t-1}).

    I use log returns for anything that gets summed over time or fed into a
    statistical model. The first observation is dropped, not filled with 0,
    so it can't sneak into a mean or a standard deviation.
    """
    prices = _clean_prices(prices)
    return np.log(prices).diff().dropna().rename(prices.name)


def simple_returns(prices: pd.Series) -> pd.Series:
    """Daily simple returns P_t / P_{t-1} - 1 (what a portfolio actually earns)."""
    prices = _clean_prices(prices)
    return prices.pct_change().dropna().rename(prices.name)


def _clean_prices(prices: pd.Series) -> pd.Series:
    if not isinstance(prices, pd.Series):
        prices = pd.Series(prices)
    prices = prices.dropna()
    if prices.index.has_duplicates:
        prices = prices[~prices.index.duplicated(keep="last")]
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")
    return prices.sort_index().astype(float)
