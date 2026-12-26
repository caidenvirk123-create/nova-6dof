"""
Unit tests: SO(3) / unit-quaternion Lie-group helpers (Milestone 1).

Covers nova.frames.transforms: hat_map, quaternion_multiply,
quaternion_conjugate, exp_map_q.

Independent references used (nothing here validates the code against itself):
  * Rodrigues' rotation formula, written out in this file
  * the pre-existing Ξ(q) kinematic matrix and R(q) DCM from transforms.py
  * the closed-form cos/sin expression evaluated directly in float64
"""

import math

import numpy as np
import pytest

from nova.frames.transforms import (
    EXP_MAP_SMALL_ANGLE,
    T_ENU_to_body,
    exp_map_q,
    hat_map,
    quaternion_conjugate,
    quaternion_multiply,
    xi_matrix,
)

EPS = np.finfo(np.float64).eps
IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def rodrigues(phi: np.ndarray) -> np.ndarray:
    """Independent rotation matrix exp(φ̂) via Rodrigues' formula."""
    theta = float(np.linalg.norm(phi))
    if theta == 0.0:
        return np.eye(3)
    K = hat_map(phi / theta)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def closed_form_dq(phi: np.ndarray) -> np.ndarray:
    """Direct cos/sin evaluation (valid for any φ ≠ 0), used as a reference."""
    theta = float(np.linalg.norm(phi))
    return np.concatenate([[math.cos(theta / 2.0)],
                           (phi / theta) * math.sin(theta / 2.0)])


def random_unit_quaternion(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


@pytest.fixture
def rng():
    return np.random.default_rng(20260203)


# ---------------------------------------------------------------------------
# hat_map
# ---------------------------------------------------------------------------

class TestHatMap:
    def test_matches_roadmap_definition(self):
        w = np.array([1.0, 2.0, 3.0])
        expected = np.array([[0.0, -3.0, 2.0],
                             [3.0, 0.0, -1.0],
                             [-2.0, 1.0, 0.0]])
        np.testing.assert_array_equal(hat_map(w), expected)

    def test_represents_cross_product(self, rng):
        for _ in range(50):
            a, b = rng.normal(size=3), rng.normal(size=3)
            np.testing.assert_allclose(hat_map(a) @ b, np.cross(a, b), atol=1e-14)

    def test_skew_symmetric_and_dtype(self, rng):
        H = hat_map(rng.normal(size=3))
        assert H.dtype == np.float64 and H.shape == (3, 3)
        np.testing.assert_array_equal(H, -H.T)

    @pytest.mark.parametrize("bad", [np.zeros(4), np.zeros((3, 1)), np.zeros(())])
    def test_rejects_bad_shape(self, bad):
        with pytest.raises(ValueError):
            hat_map(bad)


# ---------------------------------------------------------------------------
# quaternion_multiply / quaternion_conjugate
# ---------------------------------------------------------------------------

class TestQuaternionMultiply:
    def test_identity_is_two_sided_unit(self, rng):
        q = random_unit_quaternion(rng)
        np.testing.assert_allclose(quaternion_multiply(IDENTITY_Q, q), q, atol=EPS)
        np.testing.assert_allclose(quaternion_multiply(q, IDENTITY_Q), q, atol=EPS)

    def test_q_times_conjugate_is_identity(self, rng):
        """Roadmap check: q ⊗ q* ≈ [1, 0, 0, 0]."""
        for _ in range(100):
            q = random_unit_quaternion(rng)
            np.testing.assert_allclose(
                quaternion_multiply(q, quaternion_conjugate(q)), IDENTITY_Q, atol=4 * EPS)
            np.testing.assert_allclose(
                quaternion_multiply(quaternion_conjugate(q), q), IDENTITY_Q, atol=4 * EPS)

    def test_basis_products(self):
        i, j, k = np.eye(4)[1], np.eye(4)[2], np.eye(4)[3]
        np.testing.assert_array_equal(quaternion_multiply(i, j), k)
        np.testing.assert_array_equal(quaternion_multiply(j, k), i)
        np.testing.assert_array_equal(quaternion_multiply(k, i), j)
        np.testing.assert_array_equal(quaternion_multiply(j, i), -k)       # non-commutative
        np.testing.assert_array_equal(quaternion_multiply(i, i), -IDENTITY_Q)

    def test_associative(self, rng):
        p, q, r = (random_unit_quaternion(rng) for _ in range(3))
        lhs = quaternion_multiply(quaternion_multiply(p, q), r)
        rhs = quaternion_multiply(p, quaternion_multiply(q, r))
        np.testing.assert_allclose(lhs, rhs, atol=4 * EPS)

    def test_norm_is_multiplicative(self, rng):
        p, q = rng.normal(size=4), rng.normal(size=4)
        assert np.linalg.norm(quaternion_multiply(p, q)) == pytest.approx(
            np.linalg.norm(p) * np.linalg.norm(q), rel=1e-14)

    def test_consistent_with_existing_xi_matrix(self, rng):
        """q ⊗ (0, ω) == Ξ(q) ω — pins the kinematic convention q̇ = ½ q ⊗ ω."""
        for _ in range(50):
            q, w = random_unit_quaternion(rng), rng.normal(size=3)
            np.testing.assert_allclose(
                quaternion_multiply(q, np.concatenate([[0.0], w])),
                xi_matrix(q) @ w, atol=4 * EPS)

    def test_dcm_is_a_homomorphism(self, rng):
        """R(p ⊗ q) = R(p) R(q), using the existing DCM routine."""
        p, q = random_unit_quaternion(rng), random_unit_quaternion(rng)
        np.testing.assert_allclose(
            T_ENU_to_body(quaternion_multiply(p, q)),
            T_ENU_to_body(p) @ T_ENU_to_body(q), atol=1e-14)

    @pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((4, 1))])
    def test_rejects_bad_shape(self, bad):
        with pytest.raises(ValueError):
            quaternion_multiply(bad, IDENTITY_Q)
        with pytest.raises(ValueError):
            quaternion_multiply(IDENTITY_Q, bad)
        with pytest.raises(ValueError):
            quaternion_conjugate(bad)


# ---------------------------------------------------------------------------
# exp_map_q
# ---------------------------------------------------------------------------

class TestExpMapQ:
    def test_zero_rotation_is_exact_identity(self):
        np.testing.assert_array_equal(exp_map_q(np.zeros(3)), IDENTITY_Q)

    def test_known_angles(self):
        s = math.sqrt(0.5)
        np.testing.assert_allclose(
            exp_map_q(np.array([0.0, 0.0, math.pi / 2])), [s, 0.0, 0.0, s], atol=EPS)
        np.testing.assert_allclose(
            exp_map_q(np.array([math.pi, 0.0, 0.0])), [0.0, 1.0, 0.0, 0.0], atol=EPS)

    def test_matches_rodrigues_rotation_matrix(self, rng):
        """R(exp_map_q(φ)) must equal exp(φ̂) from an independent derivation."""
        for scale in (1e-9, 1e-6, 1e-3, 0.1, 1.0, 3.0):
            for _ in range(20):
                phi = rng.normal(size=3)
                phi *= scale / np.linalg.norm(phi)
                np.testing.assert_allclose(
                    T_ENU_to_body(exp_map_q(phi)), rodrigues(phi), atol=4 * EPS)

    def test_unit_norm_across_all_scales(self):
        """Sweep 12 decades, including both sides of the Taylor threshold."""
        axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm(np.array([1.0, -2.0, 0.5]))
        for theta in np.logspace(-14, 0.5, 400):
            assert abs(np.linalg.norm(exp_map_q(theta * axis)) - 1.0) <= 2 * EPS

    def test_taylor_branch_is_continuous_with_closed_form(self):
        """
        Roadmap check: smooth transition at the threshold. Both branches must
        agree with the direct closed form to ~machine precision on either
        side of the switch (so there is no step discontinuity at EPS).
        """
        axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
        for rel in (1.0 - 1e-6, 1.0 - 1e-9, 1.0, 1.0 + 1e-9, 1.0 + 1e-6):
            phi = EXP_MAP_SMALL_ANGLE * rel * axis
            np.testing.assert_allclose(exp_map_q(phi), closed_form_dq(phi), atol=2 * EPS, rtol=0)

    def test_taylor_branch_beats_leading_order_form(self):
        """Documents why the sinc correction is kept: relative error of the
        vector part stays ≪ θ²/24 inside the series region."""
        theta = EXP_MAP_SMALL_ANGLE
        phi = np.array([0.0, theta, 0.0])
        vec = exp_map_q(phi)[1:]
        exact = math.sin(theta / 2.0)
        assert abs(vec[1] - exact) / exact < 1e-15      # leading-order form would be ~4e-12

    def test_inverse_is_conjugate(self, rng):
        for scale in (1e-8, 1e-3, 1.0, 2.5):
            phi = rng.normal(size=3)
            phi *= scale / np.linalg.norm(phi)
            np.testing.assert_allclose(
                exp_map_q(-phi), quaternion_conjugate(exp_map_q(phi)), atol=2 * EPS)

    def test_one_parameter_subgroup(self, rng):
        """exp(aφ) ⊗ exp(bφ) = exp((a+b)φ) for a shared axis."""
        phi = rng.normal(size=3)
        a, b = 0.37, 1.21
        np.testing.assert_allclose(
            quaternion_multiply(exp_map_q(a * phi), exp_map_q(b * phi)),
            exp_map_q((a + b) * phi), atol=8 * EPS)

    def test_many_small_steps_compose_to_one_big_rotation(self):
        """100 000 composed increments = exp(ωT) with no renormalisation.

        Norm drift here is bounded by a per-step RATE, not an absolute 1e-12:
        a steady rate repeats the same rounding every step, so drift is
        linear in n (measured ≈ 1e-17/step). The bound is ε/10 per step.
        """
        w = np.array([0.3, -0.2, 0.9])
        dt, n = 1e-4, 100_000
        q = IDENTITY_Q.copy()
        dq = exp_map_q(w * dt)
        for _ in range(n):
            q = quaternion_multiply(q, dq)
        np.testing.assert_allclose(q, exp_map_q(w * dt * n), atol=1e-11)
        assert abs(np.linalg.norm(q) - 1.0) <= 0.1 * EPS * n

    def test_double_cover_is_continuous_not_wrapped(self):
        """A full turn lands on −1 (same attitude, other sheet) — no wrapping."""
        np.testing.assert_allclose(
            exp_map_q(np.array([0.0, 0.0, 2 * math.pi])), [-1.0, 0.0, 0.0, 0.0], atol=4 * EPS)
        # ...and both sheets give the same rotation matrix
        np.testing.assert_allclose(
            T_ENU_to_body(exp_map_q(np.array([0.0, 0.0, 2 * math.pi]))), np.eye(3), atol=4 * EPS)

    def test_dcm_is_proper_orthogonal(self, rng):
        """Roadmap check: DCM from exp(φ) is orthogonal with det = +1.
        ('exactly 1.0' is unattainable in float64; a few ulp is the real bar.)"""
        for _ in range(200):
            phi = rng.normal(size=3) * rng.uniform(1e-8, 3.0)
            R = T_ENU_to_body(exp_map_q(phi))
            assert abs(np.linalg.det(R) - 1.0) <= 8 * EPS
            assert np.linalg.norm(R @ R.T - np.eye(3), "fro") <= 16 * EPS

    @pytest.mark.parametrize("bad", [np.zeros(4), np.zeros((3, 1)), np.zeros(2)])
    def test_rejects_bad_shape(self, bad):
        with pytest.raises(ValueError):
            exp_map_q(bad)