"""Covariance sanity checks and principal component analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PCAResult:
    eigenvalues: pd.Series        # variance along each component, largest first
    explained_ratio: pd.Series    # eigenvalue / total variance
    loadings: pd.DataFrame        # columns = PC1..PCk, rows = assets, unit-length columns


def min_eigenvalue(matrix) -> float:
    return float(np.linalg.eigvalsh(_sym(matrix)).min())


def is_positive_definite(matrix, tol: float = 1e-12) -> bool:
    """True if every eigenvalue is above `tol`, i.e. no portfolio has zero or negative variance."""
    return min_eigenvalue(matrix) > tol


def nearest_psd(matrix, floor: float = 0.0) -> np.ndarray:
    """Clip negative eigenvalues to `floor` and rebuild the matrix.

    This is the blunt fix I reach for when correlations were estimated
    pairwise on different date ranges and the result is not a valid
    covariance matrix. If the input was a correlation matrix the diagonal is
    rescaled back to 1.
    """
    a = _sym(matrix)
    w, v = np.linalg.eigh(a)
    fixed = (v * np.maximum(w, floor)) @ v.T
    if np.allclose(np.diag(a), 1.0):
        d = np.sqrt(np.diag(fixed))
        fixed = fixed / np.outer(d, d)
    return _sym(fixed)


def pca(returns: pd.DataFrame, n_components: int | None = None) -> PCAResult:
    """PCA on the covariance of `returns` (rows = dates, columns = assets).

    Rows with any missing value are dropped first. Each loading vector has
    squared weights summing to 1, and I flip its sign so the weights sum to a
    positive number (the sign of an eigenvector is arbitrary).
    """
    data = returns.dropna()
    if len(data) < 2:
        raise ValueError("not enough complete rows")
    cov = np.cov(data.to_numpy(), rowvar=False)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    v = v * np.where(v.sum(axis=0) < 0, -1.0, 1.0)
    k = n_components or len(w)
    names = [f"PC{i + 1}" for i in range(k)]
    return PCAResult(
        eigenvalues=pd.Series(w[:k], index=names),
        explained_ratio=pd.Series(w[:k] / w.sum(), index=names),
        loadings=pd.DataFrame(v[:, :k], index=data.columns, columns=names),
    )


def _sym(matrix) -> np.ndarray:
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("expected a square matrix")
    return (a + a.T) / 2
