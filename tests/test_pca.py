import numpy as np
import pandas as pd
import pytest

from quant_toolkit import pca as pc


def test_contradictory_correlations_are_caught_and_repaired():
    # A~B 0.9, B~C 0.9 but A~C -0.9: arrows that can't exist
    bad = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    assert pc.min_eigenvalue(bad) == pytest.approx(-0.8)
    assert not pc.is_positive_definite(bad)
    fixed = pc.nearest_psd(bad)
    assert pc.min_eigenvalue(fixed) > -1e-12
    assert np.allclose(np.diag(fixed), 1.0)


def test_pca_two_assets_matches_hand_calculation():
    # covariance [[4, 1.25], [1.25, 6.25]] from the F2 lesson: lambda1 ~ 6.81, PC1 ~ (0.41, 0.91)
    rng = np.random.default_rng(5)
    L = np.linalg.cholesky([[4, 1.25], [1.25, 6.25]])
    data = pd.DataFrame(rng.standard_normal((200_000, 2)) @ L.T, columns=["TSMC", "MediaTek"])
    res = pc.pca(data)
    assert res.eigenvalues.sum() == pytest.approx(np.trace(np.cov(data, rowvar=False)))
    assert res.eigenvalues["PC1"] == pytest.approx(6.807, rel=0.02)
    assert res.loadings["PC1"].to_numpy() == pytest.approx([0.407, 0.914], abs=0.02)
    assert (res.loadings ** 2).sum().to_numpy() == pytest.approx([1, 1])
    assert res.explained_ratio.sum() == pytest.approx(1.0)
