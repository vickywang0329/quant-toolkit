import math

import pytest

from quant_toolkit.pricing import bs_price, central_difference, greeks, implied_vol

S, T, R = 100.0, 0.25, 0.02


def test_put_call_parity():
    for K, sigma in [(80, 0.2), (100, 0.35), (160, 0.5)]:
        c = bs_price(S, K, T, R, sigma, "call")
        p = bs_price(S, K, T, R, sigma, "put")
        assert c - p == pytest.approx(S - K * math.exp(-R * T), abs=1e-10)


def test_known_value():
    # the at-the-money example I used throughout F3
    assert bs_price(S, 100, T, R, 0.35) == pytest.approx(7.2074, abs=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    K, sigma = 105.0, 0.3
    g = greeks(S, K, T, R, sigma, kind)
    assert g["delta"] == pytest.approx(central_difference(lambda s: bs_price(s, K, T, R, sigma, kind), S), rel=1e-6)
    assert g["vega"] == pytest.approx(central_difference(lambda v: bs_price(S, K, T, R, v, kind), sigma), rel=1e-6)
    assert g["gamma"] == pytest.approx(central_difference(lambda s: greeks(s, K, T, R, sigma, kind)["delta"], S), rel=1e-5)
    # theta is the derivative with respect to calendar time, i.e. minus d/dT
    assert g["theta"] == pytest.approx(-central_difference(lambda t: bs_price(S, K, t, R, sigma, kind), T), rel=1e-5)


@pytest.mark.parametrize("K", [60, 100, 160, 200])
def test_implied_vol_round_trip(K):
    # K=160 and K=200 are the deep out-of-the-money cases where plain Newton blows up
    price = bs_price(S, K, T, R, 0.35)
    assert implied_vol(price, S, K, T, R) == pytest.approx(0.35, abs=1e-7)


def test_implied_vol_rejects_impossible_price():
    with pytest.raises(ValueError):
        implied_vol(150.0, S, 100, T, R)  # a call can't be worth more than the stock
