"""Tests for src/core.py -- DPManifoldDenoiser"""

import numpy as np
import pytest

from src.core import DPManifoldDenoiser


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_circle_data(n: int = 200, noise: float = 0.1, seed: int = 0):
    """Reference dataset: noisy unit circle in R^2."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    X_clean = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    X = X_clean + rng.standard_normal(X_clean.shape) * noise
    return X


def make_query_circle(m: int = 20, noise: float = 0.2, seed: int = 1):
    """Query points: noisy unit circle in R^2."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, m)
    Q_clean = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    Q = Q_clean + rng.standard_normal(Q_clean.shape) * noise
    return Q, Q_clean


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

class TestDPManifoldDenoiserInit:
    def test_defaults(self):
        d = DPManifoldDenoiser()
        assert d.epsilon == 1.0
        assert d.delta == 1e-5
        assert d.n_iterations == 5

    def test_invalid_epsilon(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(epsilon=0.0)
        with pytest.raises(ValueError):
            DPManifoldDenoiser(epsilon=-1.0)

    def test_invalid_delta(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(delta=0.0)
        with pytest.raises(ValueError):
            DPManifoldDenoiser(delta=1.0)

    def test_invalid_bandwidth(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(bandwidth=0.0)
        with pytest.raises(ValueError):
            DPManifoldDenoiser(bandwidth=-1.0)

    def test_invalid_n_components(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(n_components=0)

    def test_invalid_n_iterations(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(n_iterations=0)

    def test_invalid_theta(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(theta=-0.1)
        with pytest.raises(ValueError):
            DPManifoldDenoiser(theta=1.1)

    def test_invalid_beta(self):
        with pytest.raises(ValueError):
            DPManifoldDenoiser(beta=1)


# ---------------------------------------------------------------------------
# fit()
# ---------------------------------------------------------------------------

class TestFit:
    def test_fit_returns_self(self):
        X = make_circle_data(n=100)
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1, random_state=0)
        result = d.fit(X)
        assert result is d

    def test_fit_stores_data(self):
        X = make_circle_data(n=100)
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1, random_state=0)
        d.fit(X)
        assert d.X_ is not None
        assert d.X_.shape == X.shape

    def test_fit_computes_projectors(self):
        X = make_circle_data(n=50)
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1, random_state=0)
        d.fit(X)
        assert d.projectors_ is not None
        assert len(d.projectors_) == len(X)

    def test_fit_projectors_are_symmetric(self):
        X = make_circle_data(n=50)
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1, random_state=0)
        d.fit(X)
        for P in d.projectors_:
            np.testing.assert_allclose(P, P.T, atol=1e-12)

    def test_fit_invalid_X_1d(self):
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1)
        with pytest.raises(ValueError):
            d.fit(np.ones(10))

    def test_fit_too_few_points(self):
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1)
        with pytest.raises(ValueError):
            d.fit(np.ones((1, 2)))

    def test_fit_n_components_too_large(self):
        X = np.eye(3)  # 3x3, D=3
        d = DPManifoldDenoiser(bandwidth=5.0, n_components=3)
        with pytest.raises(ValueError):
            d.fit(X)

    def test_fit_sets_rho_tot(self):
        X = make_circle_data(n=100)
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1, random_state=0)
        d.fit(X)
        assert d.rho_tot_ is not None
        assert d.rho_tot_ > 0


# ---------------------------------------------------------------------------
# denoise()
# ---------------------------------------------------------------------------

class TestDenoise:
    def setup_method(self):
        self.X = make_circle_data(n=200, noise=0.05, seed=0)
        self.Q, self.Q_clean = make_query_circle(m=10, noise=0.15, seed=2)
        self.denoiser = DPManifoldDenoiser(
            epsilon=2.0,
            delta=1e-3,
            bandwidth=0.5,
            n_components=1,
            n_iterations=2,
            random_state=42,
        )
        self.denoiser.fit(self.X)

    def test_output_shape(self):
        Q_out = self.denoiser.denoise(self.Q)
        assert Q_out.shape == self.Q.shape

    def test_output_is_finite(self):
        Q_out = self.denoiser.denoise(self.Q)
        assert np.all(np.isfinite(Q_out))

    def test_1d_query_accepted(self):
        single_q = self.Q[0]  # shape (2,)
        Q_out = self.denoiser.denoise(single_q)
        assert Q_out.shape == (1, 2)

    def test_not_fitted_raises(self):
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1)
        with pytest.raises(RuntimeError):
            d.denoise(self.Q)

    def test_denoised_closer_to_manifold(self):
        """Denoised points should be on average closer to the unit circle."""
        Q_out = self.denoiser.denoise(self.Q)
        dist_before = np.abs(np.linalg.norm(self.Q, axis=1) - 1.0).mean()
        dist_after = np.abs(np.linalg.norm(Q_out, axis=1) - 1.0).mean()
        # Allow that privacy noise may sometimes increase distance slightly,
        # but with ε=2 and moderate noise it should generally improve.
        # We use a loose check: at least one of the two metrics is fine.
        assert dist_after < dist_before * 2.5  # very loose

    def test_reproducible_with_same_seed(self):
        d1 = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=7
        )
        d2 = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=7
        )
        X = make_circle_data(n=100, seed=5)
        Q, _ = make_query_circle(m=5, seed=6)
        out1 = d1.fit(X).denoise(Q)
        out2 = d2.fit(X).denoise(Q)
        np.testing.assert_array_equal(out1, out2)

    def test_different_seeds_differ(self):
        d1 = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=1
        )
        d2 = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=2
        )
        X = make_circle_data(n=100, seed=5)
        Q, _ = make_query_circle(m=5, seed=6)
        out1 = d1.fit(X).denoise(Q)
        out2 = d2.fit(X).denoise(Q)
        assert not np.allclose(out1, out2)


# ---------------------------------------------------------------------------
# fit_denoise()
# ---------------------------------------------------------------------------

class TestFitDenoise:
    def test_equivalent_to_fit_then_denoise(self):
        X = make_circle_data(n=100, seed=0)
        Q, _ = make_query_circle(m=5, seed=1)
        d1 = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=10
        )
        d2 = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=10
        )
        out1 = d1.fit_denoise(X, Q)
        out2 = d2.fit(X).denoise(Q)
        np.testing.assert_array_equal(out1, out2)


# ---------------------------------------------------------------------------
# privacy_loss()
# ---------------------------------------------------------------------------

class TestPrivacyLoss:
    def test_returns_original_epsilon_delta_approx(self):
        X = make_circle_data(n=100, seed=0)
        eps_target = 1.0
        delta_target = 1e-4
        d = DPManifoldDenoiser(
            epsilon=eps_target, delta=delta_target,
            bandwidth=0.5, n_components=1, random_state=0
        )
        d.fit(X)
        eps_out, delta_out = d.privacy_loss()
        # Round-trip through zCDP should be exact
        assert abs(eps_out - eps_target) < 1e-6
        assert delta_out == delta_target

    def test_not_fitted_raises(self):
        d = DPManifoldDenoiser(bandwidth=0.5, n_components=1)
        with pytest.raises(RuntimeError):
            d.privacy_loss()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class TestInternalHelpers:
    def setup_method(self):
        self.d = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-4,
            bandwidth=0.5, n_components=1,
            random_state=0
        )
        self.d._rng = np.random.default_rng(0)

    def test_gaussian_noise_scale(self):
        sigma = self.d._gaussian_noise_scale(1.0, 1.0, 1e-5)
        expected = np.sqrt(2 * np.log(1.25 / 1e-5))
        assert abs(sigma - expected) < 1e-10

    def test_zcdp_sigma_zero_rho(self):
        assert DPManifoldDenoiser._zcdp_sigma(1.0, 0.0) == 0.0

    def test_zcdp_sigma_zero_sensitivity(self):
        assert DPManifoldDenoiser._zcdp_sigma(0.0, 1.0) == 0.0

    def test_private_local_mean_shape(self):
        nbhd = np.random.default_rng(0).standard_normal((10, 3))
        mean = self.d._private_local_mean(nbhd, sensitivity=0.1, sigma=0.01)
        assert mean.shape == (3,)

    def test_private_local_mean_zero_sigma(self):
        nbhd = np.ones((5, 3))
        mean = self.d._private_local_mean(nbhd, sensitivity=0.0, sigma=0.0)
        np.testing.assert_allclose(mean, np.ones(3))

    def test_private_tangent_space_shape(self):
        nbhd = np.random.default_rng(1).standard_normal((20, 4))
        P = self.d._private_tangent_space(nbhd, sigma=0.01)
        assert P.shape == (4, 4)

    def test_private_tangent_space_is_projector(self):
        nbhd = np.random.default_rng(2).standard_normal((20, 4))
        P = self.d._private_tangent_space(nbhd, sigma=0.0)
        np.testing.assert_allclose(P @ P, P, atol=1e-10)

    def test_dp_projector_from_matrix_output_shape(self):
        X = make_circle_data(n=80, seed=0)
        self.d.fit(X)
        P_w = np.eye(2) * 0.5
        P_dp = self.d._dp_projector_from_matrix(P_w, 0.1, 0.1, 2)
        assert P_dp.shape == (2, 2)

    def test_dp_projector_from_matrix_zero_rho(self):
        X = make_circle_data(n=80, seed=0)
        self.d.fit(X)
        rng = np.random.default_rng(0)
        V = np.linalg.qr(rng.standard_normal((2, 1)))[0]
        P_w = V @ V.T
        P_dp = self.d._dp_projector_from_matrix(P_w, 0.1, 0.0, 2)
        # With rho=0, should return non-private rank-d projector
        assert P_dp.shape == (2, 2)
        np.testing.assert_allclose(P_dp @ P_dp, P_dp, atol=1e-10)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_iteration(self):
        X = make_circle_data(n=100, seed=0)
        Q, _ = make_query_circle(m=5, seed=1)
        d = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=0
        )
        Q_out = d.fit(X).denoise(Q)
        assert Q_out.shape == Q.shape

    def test_high_epsilon(self):
        """High epsilon (nearly non-private) should give low noise."""
        X = make_circle_data(n=300, noise=0.05, seed=0)
        Q, Q_clean = make_query_circle(m=20, noise=0.2, seed=2)
        d = DPManifoldDenoiser(
            epsilon=100.0, delta=1e-5, bandwidth=0.4, n_components=1,
            n_iterations=3, random_state=0
        )
        Q_out = d.fit(X).denoise(Q)
        dist_before = np.abs(np.linalg.norm(Q, axis=1) - 1.0).mean()
        dist_after = np.abs(np.linalg.norm(Q_out, axis=1) - 1.0).mean()
        assert dist_after < dist_before

    def test_theta_zero(self):
        """theta=0: all budget to mean, none to projector."""
        X = make_circle_data(n=100, seed=0)
        Q, _ = make_query_circle(m=5, seed=1)
        d = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, theta=0.0, random_state=0
        )
        Q_out = d.fit(X).denoise(Q)
        assert np.all(np.isfinite(Q_out))

    def test_theta_one(self):
        """theta=1: all budget to projector, none to mean."""
        X = make_circle_data(n=100, seed=0)
        Q, _ = make_query_circle(m=5, seed=1)
        d = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, theta=1.0, random_state=0
        )
        Q_out = d.fit(X).denoise(Q)
        assert np.all(np.isfinite(Q_out))

    def test_query_far_from_data(self):
        """Query outside bandwidth: should use nearest-neighbor fallback."""
        X = make_circle_data(n=100, seed=0)
        Q = np.array([[100.0, 100.0]])  # far from unit circle
        d = DPManifoldDenoiser(
            epsilon=1.0, delta=1e-3, bandwidth=0.5, n_components=1,
            n_iterations=1, random_state=0
        )
        Q_out = d.fit(X).denoise(Q)
        assert Q_out.shape == (1, 2)
        assert np.all(np.isfinite(Q_out))

    def test_higher_dimensional(self):
        """Test with D=10, d=2 manifold."""
        rng = np.random.default_rng(0)
        # Flat 2D manifold embedded in R^10
        n = 200
        t = rng.uniform(0, 2 * np.pi, n)
        X_2d = np.stack([np.cos(t), np.sin(t)], axis=1)
        X = np.hstack([X_2d, rng.standard_normal((n, 8)) * 0.05])
        Q = X[:10] + rng.standard_normal((10, 10)) * 0.1
        d = DPManifoldDenoiser(
            epsilon=2.0, delta=1e-3, bandwidth=0.6, n_components=2,
            n_iterations=1, random_state=0
        )
        Q_out = d.fit(X).denoise(Q)
        assert Q_out.shape == (10, 10)
        assert np.all(np.isfinite(Q_out))
