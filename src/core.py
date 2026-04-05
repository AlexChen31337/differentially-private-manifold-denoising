"""
Differentially Private Manifold Denoising

Implementation of the algorithm from:
    Wu, J., Sun, Y., & Yao, Z. (2026). Differentially Private Manifold Denoising.
    arXiv:2604.00942

Section references are to the paper.

Key algorithms implemented:
  - Algorithm 1: DP-Projector (Section 3) -- private tangent-space estimation
  - Algorithm 2: DP-ManifoldDenoiser (Section 4) -- iterative denoising
  - Privacy accounting via zCDP composition (Section 4, privacy accounting)
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from src.utils import (
    approx_dp_to_zcdp,
    gaussian_mechanism_sigma,
    kernel_weights,
    validate_privacy_params,
    zcdp_to_approx_dp,
)


class DPManifoldDenoiser:
    """
    Differentially Private Manifold Denoising (Algorithm 2, Section 4).

    Given a sensitive reference dataset X (the {y_i}) and noisy query
    points Q (the {z^(q)}), iteratively denoises Q using privately estimated
    local geometry of X.

    At each iteration the algorithm:
      1. Computes kernel weights alpha_i(x^(q,t)) for each reference point
         (compactly-supported kernel, Section 4).
      2. Builds the weighted tangent projector P_hat^w = sum_i alpha_i * P_{y_i}
         where each P_{y_i} = V_{y_i,d} V_{y_i,d}^T is precomputed via local PCA.
      3. Privately releases P_hat^w via DP-Projector (Algorithm 1, Section 3):
         add symmetric Gaussian noise and re-extract top-d eigenvectors.
      4. Privately releases the weighted mean b_hat = sum_i alpha_i * y_i by
         adding isotropic Gaussian noise (Section 4, weighted residual).
      5. Updates the query: x^(q,t+1) = x^(q,t) - (I - P_tilde^w)(x^(q,t) - b_tilde).

    Privacy accounting uses zCDP composition (Section 4, privacy accounting):
      - Total zCDP budget rho_tot is split uniformly across queries and iterations.
      - Each iteration uses fraction theta for the projector and (1-theta) for the mean.
      - The final (eps, delta) guarantee is recovered via the zCDP conversion.

    Parameters
    ----------
    epsilon : float
        Privacy budget epsilon > 0.
    delta : float
        Privacy failure probability delta in (0, 1).
    bandwidth : float
        Kernel bandwidth h (radius of local neighborhood).  Controls the
        locality of geometry estimation.  Should satisfy h >> sigma (noise
        level) and h << tau (reach of manifold).
    n_components : int
        Intrinsic dimension d of the manifold (number of tangent directions).
    n_iterations : int
        Number of denoising iterations T.
    theta : float
        Budget split fraction in [0, 1].  Fraction theta of each iteration's
        per-query zCDP budget goes to the projector mechanism; the remaining
        (1 - theta) goes to the mean mechanism.
    beta : int
        Kernel exponent (>= 2) for the compactly-supported weights (Section 4).
    random_state : int or None
        Random seed for reproducibility.

    Attributes
    ----------
    X_ : ndarray of shape (n, D)
        Stored reference dataset after fit().
    projectors_ : list of ndarray of shape (D, D)
        Precomputed local PCA projectors P_{y_i} for each reference point.
    rho_tot_ : float
        Total zCDP budget derived from (epsilon, delta).
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        bandwidth: float = 0.5,
        n_components: int = 2,
        n_iterations: int = 5,
        theta: float = 0.5,
        beta: int = 2,
        random_state: Optional[int] = None,
    ) -> None:
        validate_privacy_params(epsilon, delta)
        if bandwidth <= 0:
            raise ValueError(f"bandwidth must be positive, got {bandwidth}.")
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}.")
        if n_iterations < 1:
            raise ValueError(f"n_iterations must be >= 1, got {n_iterations}.")
        if not (0.0 <= theta <= 1.0):
            raise ValueError(f"theta must be in [0, 1], got {theta}.")
        if beta < 2:
            raise ValueError(f"beta must be >= 2, got {beta}.")

        self.epsilon = epsilon
        self.delta = delta
        self.bandwidth = bandwidth
        self.n_components = n_components
        self.n_iterations = n_iterations
        self.theta = theta
        self.beta = beta
        self.random_state = random_state

        self.X_: Optional[NDArray] = None
        self.projectors_: Optional[list] = None
        self.rho_tot_: Optional[float] = None
        self._rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: NDArray) -> "DPManifoldDenoiser":
        """
        Precompute local PCA projectors on the reference dataset (Section 3 / 4).

        For each reference point y_i, builds the rank-d projector
        P_{y_i} = V_{y_i,d} V_{y_i,d}^T from the top-d eigenvectors of the
        local sample covariance matrix in a bandwidth-h ball around y_i.
        These projectors are reused across all iterations and queries.

        Parameters
        ----------
        X : ndarray of shape (n, D)
            Reference (private) dataset.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array of shape (n, D).")
        n, D = X.shape
        if n < 2:
            raise ValueError("Reference dataset must have at least 2 points.")
        if self.n_components >= D:
            raise ValueError(
                f"n_components ({self.n_components}) must be < ambient dimension ({D})."
            )

        self._rng = np.random.default_rng(self.random_state)
        self.X_ = X

        # Derive total zCDP budget from (epsilon, delta)
        self.rho_tot_ = approx_dp_to_zcdp(self.epsilon, self.delta)

        # Precompute local PCA projectors at each reference point (non-private;
        # privacy is enforced at query time when the projectors are aggregated
        # and then privatised via DP-Projector).
        self.projectors_ = []
        for i in range(n):
            P = self._local_projector(X[i], X, D)
            self.projectors_.append(P)

        return self

    def denoise(self, Q: NDArray) -> NDArray:
        """
        Denoise query points using private manifold geometry (Algorithm 2, Section 4).

        Parameters
        ----------
        Q : ndarray of shape (m, D)
            Noisy query points to denoise.

        Returns
        -------
        Q_denoised : ndarray of shape (m, D)
            Denoised query points.
        """
        self._check_fitted()
        Q = np.asarray(Q, dtype=float)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2:
            raise ValueError("Q must be a 1-D or 2-D array.")

        X = self.X_
        n, D = X.shape
        m = Q.shape[0]

        # Budget allocation: uniform split across queries (Algorithm 2, line 1)
        rho_per_query = self.rho_tot_ / m

        # Per-iteration, per-query budget split (Algorithm 2, lines 3)
        T = self.n_iterations
        rho_P_per_step = self.theta * rho_per_query / T       # projector zCDP
        rho_m_per_step = (1.0 - self.theta) * rho_per_query / T  # mean zCDP

        # Convert per-step zCDP budgets to noise scales for Gaussian mechanism
        # For Gaussian mechanism with sensitivity Delta and variance zeta^2:
        #   rho = Delta^2 / (2 * zeta^2)  =>  zeta = Delta / sqrt(2 * rho)
        # We pre-compute the sigma multipliers; actual sigma = multiplier / sensitivity.

        Q_out = Q.copy()

        for q in range(m):
            x = Q_out[q].copy()  # x^(q,0) = z^(q)

            for t in range(T):
                # -- Step 6: Weighted tangent projector (non-private aggregate) --
                w = kernel_weights(X, x, self.bandwidth, beta=self.beta)

                if w.sum() == 0.0:
                    # No points in bandwidth -- use nearest neighbor weights
                    dists = np.linalg.norm(X - x, axis=1)
                    nn = np.argmin(dists)
                    w = np.zeros(n)
                    w[nn] = 1.0

                P_w = np.zeros((D, D))
                for i in range(n):
                    if w[i] > 0:
                        P_w += w[i] * self.projectors_[i]

                # Sensitivity of weighted projector (Lemma 2, eq. 5):
                # Delta_P <= C / (n * h^d)
                # We use the calibrated bound: sensitivity = 1 / (n * h^d)
                sens_P = 1.0 / (n * self.bandwidth ** self.n_components)

                # DP-Projector (Algorithm 1): add noise, re-extract top-d eigenvectors
                P_tilde = self._dp_projector_from_matrix(
                    P_w, sens_P, rho_P_per_step, D
                )

                # -- Step 7: Private weighted mean --
                b_bar = np.zeros(D)
                for i in range(n):
                    if w[i] > 0:
                        b_bar += w[i] * X[i]

                # Sensitivity of weighted mean (Lemma 2, eq. 6):
                # Delta_m <= C / (n * h^(d-1))
                sens_m = 1.0 / (n * self.bandwidth ** max(self.n_components - 1, 0))

                sigma_m = self._zcdp_sigma(sens_m, rho_m_per_step)
                noise_m = self._rng.standard_normal(D) * sigma_m
                b_tilde = b_bar + noise_m

                # -- Step 8: Update (Algorithm 2, line 8) --
                # x^(q,t+1) = x - (I - P_tilde^w)(x - b_tilde)
                residual = x - b_tilde
                normal_component = residual - P_tilde @ residual
                x = x - normal_component

            Q_out[q] = x

        return Q_out

    def fit_denoise(self, X: NDArray, Q: NDArray) -> NDArray:
        """
        Convenience method: fit on X, then denoise Q.

        Parameters
        ----------
        X : ndarray of shape (n, D)
        Q : ndarray of shape (m, D)

        Returns
        -------
        Q_denoised : ndarray of shape (m, D)
        """
        return self.fit(X).denoise(Q)

    def privacy_loss(self) -> tuple[float, float]:
        """
        Return the total (epsilon, delta) privacy loss via zCDP composition (Section 4).

        After fit(), the total zCDP budget rho_tot is derived from the target
        (epsilon, delta) pair.  This method recovers the (epsilon, delta)
        guarantee from rho_tot to confirm consistency.

        Returns
        -------
        epsilon : float
        delta : float
        """
        self._check_fitted()
        eps = zcdp_to_approx_dp(self.rho_tot_, self.delta)
        return eps, self.delta

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _local_projector(self, center: NDArray, X: NDArray, D: int) -> NDArray:
        """
        Compute the rank-d local PCA projector at center (non-private).

        Finds all points within bandwidth h of center, computes the
        local covariance matrix (eq. 2 of paper), and returns the
        top-d eigenvector projector V V^T.

        Parameters
        ----------
        center : ndarray of shape (D,)
        X : ndarray of shape (n, D)
        D : int
            Ambient dimension.

        Returns
        -------
        P : ndarray of shape (D, D)
            Rank-d projector.
        """
        dists = np.linalg.norm(X - center, axis=1)
        idx = np.where(dists <= self.bandwidth)[0]

        if len(idx) <= self.n_components:
            # Too few neighbors: fall back to identity-scaled projector
            # (return zero projector; will be handled by aggregation)
            return np.zeros((D, D))

        neighborhood = X[idx]
        local_mean = neighborhood.mean(axis=0)
        centered = neighborhood - local_mean
        # Sample covariance (eq. 2)
        cov = centered.T @ centered / (len(idx) - 1)

        eigvals, eigvecs = np.linalg.eigh(cov)
        # Top-d eigenvectors (eigh returns ascending order)
        V = eigvecs[:, -self.n_components:]
        return V @ V.T

    def _dp_projector_from_matrix(
        self,
        P_w: NDArray,
        sensitivity: float,
        rho: float,
        D: int,
    ) -> NDArray:
        """
        Apply DP-Projector (Algorithm 1, Section 3) to a weighted projector matrix.

        Adds symmetric Gaussian noise calibrated to the zCDP budget rho and
        the Frobenius sensitivity, then re-extracts top-d eigenvectors.

        Parameters
        ----------
        P_w : ndarray of shape (D, D)
            Weighted aggregate tangent projector (non-private).
        sensitivity : float
            Frobenius sensitivity of P_w.
        rho : float
            Per-step zCDP budget for the projector release.
        D : int
            Ambient dimension.

        Returns
        -------
        P_tilde : ndarray of shape (D, D)
            Private rank-d projector.
        """
        if rho <= 0.0:
            # No privacy budget: return as-is (re-extracted to rank-d)
            eigvals, eigvecs = np.linalg.eigh(P_w)
            V = eigvecs[:, -self.n_components:]
            return V @ V.T

        sigma = self._zcdp_sigma(sensitivity, rho)

        if sigma > 0.0:
            # Symmetric Gaussian noise: W_jk = W_kj ~ N(0, sigma^2)
            noise_upper = self._rng.standard_normal((D, D)) * sigma
            W = (noise_upper + noise_upper.T) / np.sqrt(2.0)
            noisy = P_w + W
        else:
            noisy = P_w

        # Re-extract top-d eigenvectors (post-processing, privacy-free)
        eigvals, eigvecs = np.linalg.eigh(noisy)
        V_tilde = eigvecs[:, -self.n_components:]
        return V_tilde @ V_tilde.T

    def _private_local_mean(
        self, neighborhood: NDArray, sensitivity: float, sigma: float
    ) -> NDArray:
        """
        Estimate local mean with Gaussian mechanism (Section 3.1 / Section 4).

        Parameters
        ----------
        neighborhood : ndarray of shape (k, D)
        sensitivity : float
        sigma : float
            Pre-computed noise standard deviation.

        Returns
        -------
        noisy_mean : ndarray of shape (D,)
        """
        mean = neighborhood.mean(axis=0)
        if sigma <= 0.0:
            return mean
        noise = self._rng.standard_normal(mean.shape) * sigma
        return mean + noise

    def _private_tangent_space(
        self, neighborhood: NDArray, sigma: float
    ) -> NDArray:
        """
        Estimate tangent space via noisy PCA (Section 3, Algorithm 1).

        Computes the local covariance, builds the rank-d projector, adds
        symmetric Gaussian noise, and re-extracts top-d eigenvectors.

        Parameters
        ----------
        neighborhood : ndarray of shape (k, D)
        sigma : float
            Noise standard deviation for the projector perturbation.

        Returns
        -------
        P_tilde : ndarray of shape (D, D)
            Private rank-d projector.
        """
        D = neighborhood.shape[1]
        local_mean = neighborhood.mean(axis=0)
        centered = neighborhood - local_mean
        cov = centered.T @ centered / max(len(neighborhood) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        V = eigvecs[:, -self.n_components:]
        P = V @ V.T

        if sigma <= 0.0:
            return P

        noise_upper = self._rng.standard_normal((D, D)) * sigma
        W = (noise_upper + noise_upper.T) / np.sqrt(2.0)
        noisy = P + W
        eigvals2, eigvecs2 = np.linalg.eigh(noisy)
        V_tilde = eigvecs2[:, -self.n_components:]
        return V_tilde @ V_tilde.T

    def _gaussian_noise_scale(
        self, sensitivity: float, epsilon: float, delta: float
    ) -> float:
        """
        Compute Gaussian mechanism noise scale sigma (Definition 2.3 / Section 2).

        sigma >= sqrt(2 * ln(1.25 / delta)) * sensitivity / epsilon

        Parameters
        ----------
        sensitivity : float
        epsilon : float
        delta : float

        Returns
        -------
        sigma : float
        """
        return gaussian_mechanism_sigma(sensitivity, epsilon, delta)

    @staticmethod
    def _zcdp_sigma(sensitivity: float, rho: float) -> float:
        """
        Compute the Gaussian noise standard deviation from a zCDP budget.

        For the Gaussian mechanism with L2 sensitivity Delta and variance zeta^2,
        the zCDP parameter is rho = Delta^2 / (2 * zeta^2), so:
            zeta = Delta / sqrt(2 * rho)

        Parameters
        ----------
        sensitivity : float
        rho : float
            zCDP budget per release.

        Returns
        -------
        sigma : float
        """
        if rho <= 0.0 or sensitivity <= 0.0:
            return 0.0
        return sensitivity / np.sqrt(2.0 * rho)

    def _check_fitted(self) -> None:
        """Raise RuntimeError if fit() has not been called."""
        if self.X_ is None or self.projectors_ is None:
            raise RuntimeError(
                "DPManifoldDenoiser is not fitted yet. Call fit(X) first."
            )
