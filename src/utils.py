"""
Utility functions for Differentially Private Manifold Denoising.

Implementation of helpers from:
    Wu, J., Sun, Y., & Yao, Z. (2026). Differentially Private Manifold Denoising.
    arXiv:2604.00942
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def knn_indices(X: NDArray, query: NDArray, k: int) -> NDArray:
    """
    Find the k nearest neighbors of query in X by Euclidean distance.

    Parameters
    ----------
    X : ndarray of shape (n, D)
        Reference dataset.
    query : ndarray of shape (D,)
        Query point.
    k : int
        Number of neighbors to return.

    Returns
    -------
    indices : ndarray of shape (min(k, n),)
        Indices into X of the k nearest neighbors, sorted by distance.
    """
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n, D).")
    if query.ndim != 1:
        raise ValueError("query must be a 1-D array of shape (D,).")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    dists = np.linalg.norm(X - query, axis=1)
    k_eff = min(k, len(X))
    return np.argpartition(dists, k_eff - 1)[:k_eff]


def ball_indices(X: NDArray, query: NDArray, h: float) -> NDArray:
    """
    Find all points in X within Euclidean ball B(query, h).

    Parameters
    ----------
    X : ndarray of shape (n, D)
    query : ndarray of shape (D,)
    h : float
        Bandwidth (radius).

    Returns
    -------
    indices : ndarray of int
        Indices of points within the ball.
    """
    dists = np.linalg.norm(X - query, axis=1)
    return np.where(dists <= h)[0]


def kernel_weights(X: NDArray, query: NDArray, h: float, beta: int = 2) -> NDArray:
    """
    Compute compactly-supported kernel weights for points in X relative to query.

    Uses the weight function from Section 4 of the paper:
        alpha_tilde_i(x) = (1 - ||x - y_i||^2 / h^2)_+^beta,
    then normalized to sum to 1.

    Parameters
    ----------
    X : ndarray of shape (n, D)
    query : ndarray of shape (D,)
    h : float
        Bandwidth.
    beta : int
        Exponent (>= 2).

    Returns
    -------
    weights : ndarray of shape (n,)
        Normalized kernel weights (sum to 1, or all-zero if no point is within h).
    """
    sq_dists = np.sum((X - query) ** 2, axis=1)
    raw = np.maximum(1.0 - sq_dists / h**2, 0.0) ** beta
    total = raw.sum()
    if total == 0.0:
        return raw  # all-zero; caller must handle this
    return raw / total


def local_sensitivity(neighborhood: NDArray) -> float:
    """
    Compute the L2 sensitivity of the local (weighted) mean query.

    For the bounded replace-one adjacency model (Section 2), replacing one
    point y_i with another y_i' inside the ball of radius h changes the
    normalized weighted mean by at most 2h / n_z where n_z is the
    neighborhood size.  We bound this conservatively by the diameter of
    the neighborhood divided by the count:

        Delta = diameter(neighborhood) / n

    Parameters
    ----------
    neighborhood : ndarray of shape (k, D)
        Local neighborhood points.

    Returns
    -------
    sensitivity : float
    """
    if len(neighborhood) == 0:
        return 0.0
    if len(neighborhood) == 1:
        return 0.0
    # Pairwise distances; diameter = max pairwise distance
    # Use broadcasting for small k; for large k this is still fine.
    diff = neighborhood[:, None, :] - neighborhood[None, :, :]  # (k,k,D)
    dists = np.linalg.norm(diff, axis=-1)
    diameter = dists.max()
    return diameter / len(neighborhood)


def gaussian_mechanism_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """
    Compute the Gaussian mechanism noise scale sigma (Definition 2.3 / Section 2).

    The standard (eps, delta)-DP Gaussian mechanism uses:

        sigma >= sqrt(2 * ln(1.25 / delta)) * sensitivity / epsilon

    Parameters
    ----------
    sensitivity : float
        L2-sensitivity of the query.
    epsilon : float
        Privacy budget epsilon > 0.
    delta : float
        Privacy failure probability delta in (0, 1).

    Returns
    -------
    sigma : float
        Noise standard deviation.
    """
    validate_privacy_params(epsilon, delta)
    if sensitivity <= 0.0:
        return 0.0
    return np.sqrt(2.0 * np.log(1.25 / delta)) * sensitivity / epsilon


def zcdp_to_approx_dp(rho: float, delta: float) -> float:
    """
    Convert a zCDP parameter rho to an (epsilon, delta)-DP epsilon (Section 2).

    The conversion from Bun and Steinke (2016) is:
        epsilon = rho + 2 * sqrt(rho * ln(1/delta))

    Parameters
    ----------
    rho : float
        zCDP parameter.
    delta : float
        Target delta.

    Returns
    -------
    epsilon : float
    """
    if rho < 0:
        raise ValueError("rho must be non-negative.")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0, 1).")
    return rho + 2.0 * np.sqrt(rho * np.log(1.0 / delta))


def approx_dp_to_zcdp(epsilon: float, delta: float) -> float:
    """
    Solve for the zCDP budget rho given an (epsilon, delta)-DP target.

    We need rho + 2*sqrt(rho * ln(1/delta)) = epsilon.
    Let u = sqrt(rho), then u^2 + 2*sqrt(ln(1/delta))*u - epsilon = 0.
    Positive root: u = (-b + sqrt(b^2 + 4*epsilon)) / 2
    where b = 2*sqrt(ln(1/delta)).

    Parameters
    ----------
    epsilon : float
    delta : float

    Returns
    -------
    rho : float
    """
    validate_privacy_params(epsilon, delta)
    b = 2.0 * np.sqrt(np.log(1.0 / delta))
    u = (-b + np.sqrt(b**2 + 4.0 * epsilon)) / 2.0
    return u**2


def project_onto_subspace(
    point: NDArray, basis: NDArray, center: NDArray
) -> NDArray:
    """
    Project a point onto an affine subspace spanned by basis and passing through center.

    The projection is:
        proj = center + V V^T (point - center)

    where V is the (D x d) orthonormal basis matrix.

    Parameters
    ----------
    point : ndarray of shape (D,)
    basis : ndarray of shape (D, d)
        Orthonormal columns spanning the subspace.
    center : ndarray of shape (D,)
        A point on the affine subspace.

    Returns
    -------
    projected : ndarray of shape (D,)
    """
    diff = point - center
    coords = basis.T @ diff          # (d,)
    return center + basis @ coords   # (D,)


def dp_projector(
    projector: NDArray,
    sensitivity: float,
    epsilon: float,
    delta: float,
    n_components: int,
    rng: np.random.Generator,
) -> NDArray:
    """
    Apply Algorithm 1 (DP-Projector) from the paper (Section 3).

    1. Add symmetric Gaussian noise W to the rank-d projector P_hat.
    2. Re-extract the top-d eigenvectors of (P_hat + W).
    3. Return the restored rank-d projector V_tilde V_tilde^T.

    Noise scale (from Algorithm 1 in paper):
        zeta = sqrt(2 * ln(c1 / delta)) / (epsilon * n * h^d)
    Here we accept the pre-computed sensitivity and noise_sigma directly.

    Parameters
    ----------
    projector : ndarray of shape (D, D)
        Non-private rank-d projector P_hat.
    sensitivity : float
        Frobenius-norm sensitivity of projector (= 1/(n*h^d) per Lemma 1).
    epsilon : float
    delta : float
    n_components : int
        Intrinsic dimension d.
    rng : numpy Generator

    Returns
    -------
    private_projector : ndarray of shape (D, D)
        DP rank-d projector V_tilde V_tilde^T.
    """
    D = projector.shape[0]
    sigma = gaussian_mechanism_sigma(sensitivity, epsilon, delta)
    # Symmetric Gaussian noise matrix (W_jk = W_kj ~ N(0, sigma^2))
    noise_upper = rng.standard_normal((D, D)) * sigma
    W = (noise_upper + noise_upper.T) / np.sqrt(2.0)  # keep variance = sigma^2
    noisy = projector + W
    # Re-extract top-d eigenvectors (data-independent post-processing)
    eigvals, eigvecs = np.linalg.eigh(noisy)
    # eigh returns ascending order; take last n_components
    V_tilde = eigvecs[:, -n_components:]
    return V_tilde @ V_tilde.T


def validate_privacy_params(epsilon: float, delta: float) -> None:
    """
    Validate differential privacy parameters epsilon and delta.

    Parameters
    ----------
    epsilon : float
        Must be > 0.
    delta : float
        Must be in (0, 1).

    Raises
    ------
    ValueError
        If parameters are invalid.
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}.")
    if not (0 < delta < 1):
        raise ValueError(f"delta must be in (0, 1), got {delta}.")
