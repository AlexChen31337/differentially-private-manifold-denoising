"""Tests for src/utils.py"""

import numpy as np
import pytest

from src.utils import (
    ball_indices,
    dp_projector,
    gaussian_mechanism_sigma,
    kernel_weights,
    knn_indices,
    local_sensitivity,
    project_onto_subspace,
    validate_privacy_params,
    zcdp_to_approx_dp,
    approx_dp_to_zcdp,
)


# ---------------------------------------------------------------------------
# knn_indices
# ---------------------------------------------------------------------------

class TestKnnIndices:
    def test_basic(self):
        X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
        q = np.array([0.1, 0.0])
        idx = knn_indices(X, q, k=2)
        assert set(idx) == {0, 1}

    def test_k_larger_than_n(self):
        X = np.eye(3)
        q = np.zeros(3)
        idx = knn_indices(X, q, k=100)
        assert len(idx) == 3

    def test_invalid_X_dim(self):
        with pytest.raises(ValueError):
            knn_indices(np.ones(5), np.zeros(5), k=2)

    def test_invalid_query_dim(self):
        with pytest.raises(ValueError):
            knn_indices(np.ones((5, 2)), np.zeros((2, 2)), k=2)

    def test_invalid_k(self):
        with pytest.raises(ValueError):
            knn_indices(np.ones((5, 2)), np.zeros(2), k=0)

    def test_returns_indices_in_X(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 5))
        q = rng.standard_normal(5)
        idx = knn_indices(X, q, k=10)
        assert len(idx) == 10
        assert all(0 <= i < 50 for i in idx)


# ---------------------------------------------------------------------------
# ball_indices
# ---------------------------------------------------------------------------

class TestBallIndices:
    def test_basic(self):
        X = np.array([[0.0], [1.0], [2.0], [5.0]])
        q = np.array([0.0])
        idx = ball_indices(X, q, h=1.5)
        assert set(idx) == {0, 1}

    def test_empty_ball(self):
        X = np.array([[5.0], [6.0]])
        q = np.array([0.0])
        idx = ball_indices(X, q, h=1.0)
        assert len(idx) == 0

    def test_boundary_included(self):
        X = np.array([[1.0]])
        q = np.array([0.0])
        idx = ball_indices(X, q, h=1.0)
        assert len(idx) == 1


# ---------------------------------------------------------------------------
# kernel_weights
# ---------------------------------------------------------------------------

class TestKernelWeights:
    def test_sums_to_one(self):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((20, 3))
        q = rng.standard_normal(3)
        w = kernel_weights(X, q, h=5.0)
        assert abs(w.sum() - 1.0) < 1e-10

    def test_zero_outside_bandwidth(self):
        X = np.array([[10.0, 0.0], [0.1, 0.0]])
        q = np.array([0.0, 0.0])
        w = kernel_weights(X, q, h=1.0)
        assert w[0] == 0.0
        assert w[1] > 0.0

    def test_all_zero_if_no_point_in_bandwidth(self):
        X = np.array([[10.0, 0.0], [20.0, 0.0]])
        q = np.array([0.0, 0.0])
        w = kernel_weights(X, q, h=1.0)
        assert w.sum() == 0.0

    def test_nonnegativity(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((30, 4))
        q = rng.standard_normal(4)
        w = kernel_weights(X, q, h=2.0)
        assert np.all(w >= 0)


# ---------------------------------------------------------------------------
# local_sensitivity
# ---------------------------------------------------------------------------

class TestLocalSensitivity:
    def test_empty(self):
        assert local_sensitivity(np.zeros((0, 3))) == 0.0

    def test_single_point(self):
        assert local_sensitivity(np.ones((1, 3))) == 0.0

    def test_two_points(self):
        pts = np.array([[0.0, 0.0], [3.0, 4.0]])
        s = local_sensitivity(pts)
        # diameter = 5, n = 2
        assert abs(s - 5.0 / 2) < 1e-10

    def test_positive(self):
        rng = np.random.default_rng(1)
        pts = rng.standard_normal((10, 5))
        s = local_sensitivity(pts)
        assert s >= 0.0


# ---------------------------------------------------------------------------
# gaussian_mechanism_sigma
# ---------------------------------------------------------------------------

class TestGaussianMechanismSigma:
    def test_formula(self):
        sens, eps, delta = 1.0, 1.0, 1e-5
        expected = np.sqrt(2 * np.log(1.25 / delta)) * sens / eps
        assert abs(gaussian_mechanism_sigma(sens, eps, delta) - expected) < 1e-12

    def test_zero_sensitivity(self):
        assert gaussian_mechanism_sigma(0.0, 1.0, 1e-5) == 0.0

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            gaussian_mechanism_sigma(1.0, -1.0, 1e-5)
        with pytest.raises(ValueError):
            gaussian_mechanism_sigma(1.0, 1.0, 0.0)

    def test_larger_epsilon_smaller_noise(self):
        s1 = gaussian_mechanism_sigma(1.0, 0.5, 1e-5)
        s2 = gaussian_mechanism_sigma(1.0, 2.0, 1e-5)
        assert s1 > s2


# ---------------------------------------------------------------------------
# zcdp_to_approx_dp / approx_dp_to_zcdp
# ---------------------------------------------------------------------------

class TestZCDPConversion:
    def test_roundtrip(self):
        eps_target = 1.0
        delta = 1e-5
        rho = approx_dp_to_zcdp(eps_target, delta)
        eps_recovered = zcdp_to_approx_dp(rho, delta)
        assert abs(eps_recovered - eps_target) < 1e-8

    def test_rho_non_negative(self):
        rho = approx_dp_to_zcdp(0.5, 1e-3)
        assert rho >= 0

    def test_invalid_rho(self):
        with pytest.raises(ValueError):
            zcdp_to_approx_dp(-1.0, 1e-5)

    def test_invalid_delta_zcdp(self):
        with pytest.raises(ValueError):
            zcdp_to_approx_dp(1.0, 0.0)

    def test_invalid_approx_dp(self):
        with pytest.raises(ValueError):
            approx_dp_to_zcdp(-1.0, 1e-5)


# ---------------------------------------------------------------------------
# project_onto_subspace
# ---------------------------------------------------------------------------

class TestProjectOntoSubspace:
    def test_point_on_subspace_unchanged(self):
        # Subspace: x-axis in R^3, center at origin
        basis = np.array([[1.0], [0.0], [0.0]])
        center = np.zeros(3)
        point = np.array([3.0, 0.0, 0.0])
        proj = project_onto_subspace(point, basis, center)
        np.testing.assert_allclose(proj, point, atol=1e-12)

    def test_normal_component_removed(self):
        basis = np.array([[1.0], [0.0], [0.0]])
        center = np.zeros(3)
        point = np.array([3.0, 2.0, 1.0])
        proj = project_onto_subspace(point, basis, center)
        np.testing.assert_allclose(proj, np.array([3.0, 0.0, 0.0]), atol=1e-12)

    def test_with_offset_center(self):
        basis = np.array([[1.0], [0.0]])
        center = np.array([0.0, 1.0])
        point = np.array([5.0, 3.0])
        proj = project_onto_subspace(point, basis, center)
        # Should project to (5, 1) -- x-axis shifted by 1 in y
        np.testing.assert_allclose(proj, np.array([5.0, 1.0]), atol=1e-12)

    def test_2d_subspace_in_3d(self):
        # XY-plane basis
        basis = np.eye(3, 2)  # columns = e1, e2
        center = np.zeros(3)
        point = np.array([1.0, 2.0, 5.0])
        proj = project_onto_subspace(point, basis, center)
        np.testing.assert_allclose(proj, np.array([1.0, 2.0, 0.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# dp_projector
# ---------------------------------------------------------------------------

class TestDpProjector:
    def setup_method(self):
        rng_np = np.random.default_rng(7)
        D, d = 5, 2
        V = np.linalg.qr(rng_np.standard_normal((D, d)))[0]
        self.P = V @ V.T
        self.D = D
        self.d = d
        self.rng = np.random.default_rng(42)

    def test_output_shape(self):
        P_dp = dp_projector(self.P, 0.1, 1.0, 1e-5, self.d, self.rng)
        assert P_dp.shape == (self.D, self.D)

    def test_output_is_rank_d_projector(self):
        P_dp = dp_projector(self.P, 0.1, 1.0, 1e-5, self.d, self.rng)
        # Check idempotency P^2 = P (rank-d projector)
        np.testing.assert_allclose(P_dp @ P_dp, P_dp, atol=1e-10)
        # Check trace = d
        assert abs(np.trace(P_dp) - self.d) < 1e-8

    def test_output_is_symmetric(self):
        P_dp = dp_projector(self.P, 0.1, 1.0, 1e-5, self.d, self.rng)
        np.testing.assert_allclose(P_dp, P_dp.T, atol=1e-12)

    def test_zero_sensitivity(self):
        P_dp = dp_projector(self.P, 0.0, 1.0, 1e-5, self.d, self.rng)
        assert P_dp.shape == (self.D, self.D)


# ---------------------------------------------------------------------------
# validate_privacy_params
# ---------------------------------------------------------------------------

class TestValidatePrivacyParams:
    def test_valid(self):
        validate_privacy_params(1.0, 1e-5)  # should not raise

    def test_invalid_epsilon_zero(self):
        with pytest.raises(ValueError):
            validate_privacy_params(0.0, 1e-5)

    def test_invalid_epsilon_negative(self):
        with pytest.raises(ValueError):
            validate_privacy_params(-1.0, 1e-5)

    def test_invalid_delta_zero(self):
        with pytest.raises(ValueError):
            validate_privacy_params(1.0, 0.0)

    def test_invalid_delta_one(self):
        with pytest.raises(ValueError):
            validate_privacy_params(1.0, 1.0)

    def test_invalid_delta_negative(self):
        with pytest.raises(ValueError):
            validate_privacy_params(1.0, -0.1)
