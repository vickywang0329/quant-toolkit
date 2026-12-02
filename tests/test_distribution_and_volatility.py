import numpy as np
import pandas as pd
import pytest

from quant_toolkit import distribution as dist
from quant_toolkit import returns as rets
from quant_toolkit import volatility as vol


@pytest.fixture(scope="module")
def normal_sample():
    return np.random.default_rng(1).normal(0, 0.01, 20_000)


@pytest.fixture(scope="module")
def t_sample():
    return np.random.default_rng(2).standard_t(4, 20_000) * 0.01


def test_log_returns_drop_first_row_and_reject_bad_prices():
    p = pd.Series([100, 110, 99], index=pd.date_range("2026-01-01", periods=3))
    r = rets.log_returns(p)
    assert len(r) == 2
    assert r.iloc[0] == pytest.approx(np.log(1.1))
    with pytest.raises(ValueError):
        rets.log_returns(pd.Series([100, 0, 99]))


def test_jarque_bera_accepts_normal_and_rejects_fat_tails(normal_sample, t_sample):
    assert dist.jarque_bera(normal_sample).p_value > 0.01
    jb = dist.jarque_bera(t_sample)
    assert jb.p_value < 1e-10
    assert jb.kurtosis_part > jb.skew_part  # fat tails, not asymmetry, drive the rejection


def test_t_fit_recovers_degrees_of_freedom(t_sample):
    fit = dist.fit_student_t(t_sample)
    assert 3.3 < fit.params["df"] < 4.8
    assert fit.aic < dist.fit_normal(t_sample).aic


def test_sigma_event_table_normal_matches_expectation(normal_sample):
    table = dist.sigma_event_table(normal_sample, ks=(2, 3))
    # 2-sigma: expected about 911 of 20,000 days
    assert table.loc[2, "observed"] == pytest.approx(table.loc[2, "expected_normal"], rel=0.1)
    assert table.loc[3, "years_per_event_normal"] == pytest.approx(1.47, abs=0.01)


def test_qq_points_shape(normal_sample):
    qq = dist.qq_points(normal_sample)
    assert len(qq) == len(normal_sample)
    assert qq["theoretical"].is_monotonic_increasing


def test_ewma_matches_hand_recursion_and_has_no_lookahead():
    r = pd.Series(np.random.default_rng(3).normal(0, 0.01, 200))
    out = vol.ewma_variance(r, lam=0.94, warmup=60)
    var = r.iloc[:60].var(ddof=0)
    for i in range(1, 61):
        var = 0.94 * var + 0.06 * r.iloc[i - 1] ** 2
    # sigma for day 60 must use returns up to day 59 only
    assert out["sigma"].iloc[0] == pytest.approx(np.sqrt(var))
    shocked = r.copy()
    shocked.iloc[100] = 0.5
    out2 = vol.ewma_variance(shocked, lam=0.94, warmup=60)
    assert out2.loc[100, "sigma"] == pytest.approx(out.loc[100, "sigma"])  # today's shock can't move today's sigma
    assert out2.loc[101, "sigma"] > out.loc[101, "sigma"]


def test_half_life_and_decay_path():
    assert vol.half_life(0.94) == pytest.approx(11.2, abs=0.05)
    path = vol.decay_path(0.036, 0.0135, days=(5, 40))
    assert 0.0135 < path[40] < path[5] < 0.036


def test_move_ranges_and_downside_probabilities():
    ranges = vol.move_ranges(39308.08, 0.0358)
    assert ranges.loc[1, "points"] == pytest.approx(1407, abs=1)
    z = np.random.default_rng(4).standard_t(5, 5000) / np.sqrt(5 / 3)
    probs = vol.downside_probabilities(0.0358, z)
    assert probs.loc[1, "normal"] == pytest.approx(0.1587, abs=1e-4)
    assert probs.loc[3, "historical"] > probs.loc[3, "normal"]  # fat tails show up at 3 sigma
