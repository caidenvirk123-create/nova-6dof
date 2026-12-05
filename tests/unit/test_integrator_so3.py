"""
Unit tests: 9D RK4 integrator + SO(3) Lie-group attitude update (Milestone 2).

Covers nova.physics.integrator: build_deriv_fn, integrate_state, propagate.

What these tests are (and why the orbital h = r × v test is not enough):
the specific orbital angular momentum depends only on [r, v] under a central
field, so it is bit-for-bit blind to the attitude update — see
``test_translation_is_independent_of_attitude``. Attitude is verified here
against an EXACT closed-form solution and against rotational invariants.

Exact reference (axisymmetric torque-free body, I = diag(Ix, Ix, Iz)):

    q(t) = exp(t·L_ref/Ix) ⊗ q0 ⊗ exp(−t·λ·ω_z0·ẑ),   λ = (Iz − Ix)/Ix

with L_ref = R(q0)·(I·ω0) the (constant) inertial angular momentum. This
follows from R(t) = E(t) R0 B(t), E = exp(t L̂_ref/Ix), B = exp(−t λ ω_z ẑ̂),
and holds because ω_z is constant for an axisymmetric body. It uses
R(q) as the BODY→reference rotation, which is what the kinematics
q̇ = ½ q ⊗ (0, ω_body) requires.
"""

import math

import numpy as np
import pytest

from nova.core.constants import EARTH_MU, EARTH_RADIUS_EQ
from nova.core.state_vector import VehicleState
from nova.frames.transforms import (
    T_body_to_ENU,
    exp_map_q,
    quaternion_conjugate,
    quaternion_multiply,
)
from nova.physics.integrator import (
    N_STATE,
    build_deriv_fn,
    integrate_state,
    propagate,
)

ZERO3 = np.zeros(3)
Q_ID = np.array([1.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_state(q=Q_ID, omega=ZERO3, r=ZERO3, v=ZERO3, mass=1.0, time=0.0):
    return VehicleState(
        position_eci=np.array(r, dtype=np.float64),
        velocity_eci=np.array(v, dtype=np.float64),
        quaternion=np.array(q, dtype=np.float64),
        omega_body=np.array(omega, dtype=np.float64),
        mass=mass,
        time=time,
    )


def unit(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def attitude_error_rad(qa, qb):
    """Geodesic angle between two attitudes (sign-of-q agnostic)."""
    d = quaternion_multiply(quaternion_conjugate(qa), qb)
    return 2.0 * math.atan2(float(np.linalg.norm(d[1:])), abs(float(d[0])))


def free_body_run(state, inertia, dt, duration, record=None):
    """Torque-free, force-free propagation; optionally call record(state)."""
    fn = build_deriv_fn(ZERO3, ZERO3, inertia, state.mass)
    for _ in range(int(round(duration / dt))):
        state = integrate_state(fn, state, dt)
        if record is not None:
            record(state)
    return state


# Axisymmetric body used for the exact solution.
IX, IZ = 100.0, 20.0
I_AXI = np.diag([IX, IX, IZ])
W0_AXI = np.array([0.8, -0.4, 1.2])                # rad/s — deliberately large
Q0_AXI = unit([0.3, -0.5, 0.7, 0.4])


def analytic_axisymmetric(q0, omega0, t):
    L_ref = T_body_to_ENU(q0) @ (I_AXI @ omega0)   # R(q0): body → reference
    lam = (IZ - IX) / IX
    e_ref = exp_map_q(t * L_ref / IX)
    b_body = exp_map_q(np.array([0.0, 0.0, -t * lam * omega0[2]]))
    return quaternion_multiply(quaternion_multiply(e_ref, q0), b_body)


# ---------------------------------------------------------------------------
# State layout / API contract
# ---------------------------------------------------------------------------

class TestDerivativeContract:
    def test_state_is_nine_dimensional(self):
        assert N_STATE == 9
        fn = build_deriv_fn(ZERO3, ZERO3, np.eye(3), 1.0)
        assert fn(np.zeros(9), 0.0).shape == (9,)

    def test_derivative_has_no_attitude_term_and_matches_physics(self):
        F = np.array([10.0, -20.0, 30.0])
        tau = np.array([0.5, 1.0, -2.0])
        I = np.diag([100.0, 150.0, 40.0])
        m = 5.0
        fn = build_deriv_fn(F, tau, I, m)

        v = np.array([1.0, 2.0, 3.0])
        w = np.array([0.3, -0.2, 0.9])
        d = fn(np.concatenate([[7.0, 8.0, 9.0], v, w]), 0.0)

        np.testing.assert_array_equal(d[0:3], v)                       # ṙ = v
        np.testing.assert_allclose(d[3:6], F / m, atol=1e-15)          # v̇ = F/m
        np.testing.assert_allclose(                                    # Euler's equations
            d[6:9], np.linalg.solve(I, tau - np.cross(w, I @ w)), atol=1e-14)

    def test_accel_fn_is_evaluated_at_the_position_slice(self):
        seen = []

        def accel(r):
            seen.append(np.array(r))
            return -r

        fn = build_deriv_fn(ZERO3, ZERO3, np.eye(3), 1.0, accel_fn=accel)
        y = np.array([1.0, 2.0, 3.0, 0, 0, 0, 0, 0, 0])
        d = fn(y, 0.0)
        np.testing.assert_array_equal(seen[0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(d[3:6], [-1.0, -2.0, -3.0])

    def test_legacy_13d_derivative_is_rejected_with_clear_error(self):
        def legacy(y, t):
            return np.zeros(13)

        with pytest.raises(ValueError, match="shape \\(9,\\)"):
            integrate_state(legacy, make_state(), 0.01)

    @pytest.mark.parametrize("dt", [0.0, -0.01])
    def test_non_positive_dt_rejected(self, dt):
        fn = build_deriv_fn(ZERO3, ZERO3, np.eye(3), 1.0)
        with pytest.raises(ValueError):
            integrate_state(fn, make_state(), dt)

    def test_mass_and_time_bookkeeping(self):
        fn = build_deriv_fn(ZERO3, ZERO3, np.eye(3), 10.0)
        s = integrate_state(fn, make_state(mass=10.0, time=3.0), 0.01, new_mass=9.5)
        assert s.mass == 9.5
        assert s.time == pytest.approx(3.01, abs=1e-15)
        s2 = integrate_state(fn, make_state(mass=10.0), 0.01)
        assert s2.mass == 10.0


# ---------------------------------------------------------------------------
# Attitude: exactness in the cases where it should be exact
# ---------------------------------------------------------------------------

class TestAttitudeExactCases:
    def test_zero_rate_leaves_attitude_bit_identical(self):
        q0 = unit([0.9, 0.1, -0.3, 0.2])
        s = free_body_run(make_state(q=q0, omega=ZERO3), np.eye(3), 0.01, 1.0)
        np.testing.assert_array_equal(s.quaternion, q0)
        np.testing.assert_array_equal(s.omega_body, ZERO3)

    def test_constant_rate_matches_exp_map(self):
        """Isotropic inertia ⇒ ω̇ = 0 ⇒ q(T) = q0 ⊗ exp(ωT) exactly."""
        q0 = unit([0.9, 0.1, -0.3, 0.2])
        w = np.array([0.3, -0.2, 0.9])
        T, dt = 10.0, 0.01
        s = free_body_run(make_state(q=q0, omega=w), 50.0 * np.eye(3), dt, T)
        expected = quaternion_multiply(q0, exp_map_q(w * T))
        assert attitude_error_rad(s.quaternion, expected) < 1e-12
        np.testing.assert_allclose(s.omega_body, w, atol=1e-14)

    def test_spin_about_principal_axis_is_exact(self):
        # 2 rad/s about body z for 1.5 s (a whole number of 0.01 s steps) = 3 rad
        s = free_body_run(make_state(omega=[0.0, 0.0, 2.0]), I_AXI, 0.01, 1.5)
        np.testing.assert_allclose(
            s.quaternion, [math.cos(1.5), 0.0, 0.0, math.sin(1.5)], atol=1e-12)


# ---------------------------------------------------------------------------
# Attitude: accuracy against an exact solution with REAL gyroscopic coupling
# ---------------------------------------------------------------------------

class TestAttitudeAccuracy:
    T = 10.0

    def _err(self, dt):
        s = free_body_run(make_state(q=Q0_AXI, omega=W0_AXI), I_AXI, dt, self.T)
        return attitude_error_rad(s.quaternion, analytic_axisymmetric(Q0_AXI, W0_AXI, self.T))

    def test_matches_closed_form_at_pipeline_timestep(self):
        # Measured ≈ 1.8e-9 rad at dt = 0.01 (ω ≈ 1.5 rad/s, nonconstant in body).
        assert self._err(0.01) < 1e-8

    def test_attitude_error_converges_at_fourth_order(self):
        """
        Halving dt must cut the error ≈ 16×. A first-order update —
        q ⊗ exp(ω·dt) with ω taken at either end of the step — fails this
        (measured: ×2 per halving, 9e-3 rad at dt = 0.01 vs 1.8e-9 here).
        """
        e = [self._err(dt) for dt in (0.08, 0.04, 0.02)]
        for coarse, fine in zip(e, e[1:]):
            assert coarse / fine > 14.0, f"observed order < 3.8: errors {e}"


# ---------------------------------------------------------------------------
# Attitude: rotational invariants (asymmetric top — no closed form needed)
# ---------------------------------------------------------------------------

class TestRotationalInvariants:
    I_TOP = np.diag([100.0, 150.0, 40.0])

    def _run(self, dt=0.01, T=20.0):
        s0 = make_state(q=unit([0.8, 0.2, -0.4, 0.3]), omega=[0.5, 1.2, -0.7])
        L0 = T_body_to_ENU(s0.quaternion) @ (self.I_TOP @ s0.omega_body)
        E0 = 0.5 * s0.omega_body @ self.I_TOP @ s0.omega_body
        worst = {"L": 0.0, "E": 0.0}

        def record(s):
            L = T_body_to_ENU(s.quaternion) @ (self.I_TOP @ s.omega_body)
            E = 0.5 * s.omega_body @ self.I_TOP @ s.omega_body
            worst["L"] = max(worst["L"], np.linalg.norm(L - L0) / np.linalg.norm(L0))
            worst["E"] = max(worst["E"], abs(E - E0) / E0)

        free_body_run(s0, self.I_TOP, dt, T, record)
        return worst

    def test_inertial_angular_momentum_and_energy_conserved(self):
        """
        L_ref = R(q)·I·ω is constant ONLY if q is propagated consistently with
        ω̇ (gyroscopic term) and the R(q) body→reference convention. This is
        the real attitude analogue of the orbital h-conservation test.
        """
        worst = self._run()
        assert worst["L"] < 1e-8, worst
        assert worst["E"] < 1e-8, worst

    def test_conservation_improves_with_smaller_dt(self):
        coarse, fine = self._run(dt=0.04), self._run(dt=0.02)
        assert fine["L"] < coarse["L"] / 8.0


# ---------------------------------------------------------------------------
# Norm behaviour without renormalisation
# ---------------------------------------------------------------------------

class TestNormWithoutRenormalisation:
    def test_unit_norm_over_long_run_with_time_varying_rates(self):
        """20 000 steps (200 s) of a tumbling asymmetric body under torque;
        no renormalisation anywhere in the integrator."""
        I = np.diag([100.0, 150.0, 40.0])
        tau = np.array([2.0, -1.0, 0.5])
        fn = build_deriv_fn(ZERO3, tau, I, 1.0)
        s = make_state(q=unit([0.8, 0.2, -0.4, 0.3]), omega=[0.5, 1.2, -0.7])
        for _ in range(20_000):
            s = integrate_state(fn, s, 0.01)
        assert abs(np.linalg.norm(s.quaternion) - 1.0) < 1e-12

    def test_steady_spin_norm_drift_rate_is_bounded(self):
        """Steady rate = worst case (same rounding every step ⇒ linear drift).
        Bound: ≤ ε/10 per step, measured ≈ 5e-18."""
        n = 20_000
        fn = build_deriv_fn(ZERO3, ZERO3, 50.0 * np.eye(3), 1.0)
        s = make_state(omega=[0.0, 0.0, 0.5])
        for _ in range(n):
            s = integrate_state(fn, s, 0.01)
        assert abs(np.linalg.norm(s.quaternion) - 1.0) <= 0.1 * np.finfo(float).eps * n


# ---------------------------------------------------------------------------
# Translation is untouched by the attitude change
# ---------------------------------------------------------------------------

class TestTranslation:
    @staticmethod
    def _gravity(r):
        return -EARTH_MU * r / np.linalg.norm(r) ** 3

    def _orbit(self, q, omega, steps, dt=0.01):
        r0 = EARTH_RADIUS_EQ + 2_000_000.0
        v0 = math.sqrt(EARTH_MU / r0)
        inc = math.radians(45.0)
        s = make_state(q=q, omega=omega, r=[r0, 0, 0],
                       v=[0, v0 * math.cos(inc), v0 * math.sin(inc)], mass=3000.0)
        fn = build_deriv_fn(ZERO3, ZERO3, np.diag([800.0, 800.0, 60.0]), 3000.0,
                            accel_fn=self._gravity)
        for _ in range(steps):
            s = integrate_state(fn, s, dt)
        return s

    def test_translation_is_independent_of_attitude(self):
        """
        r, v must be BIT-IDENTICAL whatever the attitude/rate. This is why the
        orbital h = r × v test cannot validate (or be broken by) the SO(3)
        change: it never reads the quaternion.
        """
        a = self._orbit(Q_ID, ZERO3, 1000)
        b = self._orbit(unit([0.5, 0.5, -0.5, 0.5]), [0.3, -0.4, 0.5], 1000)
        np.testing.assert_array_equal(a.position_eci, b.position_eci)
        np.testing.assert_array_equal(a.velocity_eci, b.velocity_eci)

    def test_two_body_energy_and_angular_momentum_conserved(self):
        s0 = self._orbit(Q_ID, ZERO3, 0)
        s1 = self._orbit(Q_ID, ZERO3, 5000)

        def energy(s):
            return 0.5 * s.velocity_eci @ s.velocity_eci - EARTH_MU / np.linalg.norm(s.position_eci)

        h0 = np.cross(s0.position_eci, s0.velocity_eci)
        h1 = np.cross(s1.position_eci, s1.velocity_eci)
        assert np.linalg.norm(h1 - h0) / np.linalg.norm(h0) < 1e-12
        assert abs(energy(s1) - energy(s0)) / abs(energy(s0)) < 1e-12


# ---------------------------------------------------------------------------
# propagate() still works end-to-end on the new state layout
# ---------------------------------------------------------------------------

def test_propagate_end_to_end():
    w = np.array([0.0, 0.0, 1.0])
    I = 50.0 * np.eye(3)
    traj = propagate(lambda s: build_deriv_fn(ZERO3, ZERO3, I, s.mass),
                     make_state(omega=w), duration=1.0, dt=0.01)
    assert len(traj) == 101
    np.testing.assert_allclose(
        traj[-1].quaternion, [math.cos(0.5), 0.0, 0.0, math.sin(0.5)], atol=1e-12)