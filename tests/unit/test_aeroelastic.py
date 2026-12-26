"""
v3.0.0 Stage 3 — aeroelastic / TVC / IMU / notch / stress coupling tests.

Layout
------
  A. backward compatibility (M = 0, coupling off, zero load)
  B. modal force projection Q_i vs analytic / independent quadrature
  C. two-way coupling (slope -> aero and TVC loads; eta responds dynamically)
  D. IMU flex-rate pickup and the 2nd-order notch filter (+ SAS integration, TVC sign)
  E. bending stress / margin along the beam

Independent references are used on purpose: fine trapezoid quadrature on the full-beam
``BendingModes`` (not the Gauss tables under test), a hand-written RK4, and the closed-form
free-free beam mode shape.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from nova.core.pipeline import ControlInput
from nova.core.state_vector import make_state
from nova.frames.transforms import exp_map_q, quaternion_multiply
from nova.guidance.notch_filter import (NotchFilter, NotchFilterConfig, NotchFilterError,
                                        notch_coefficients)
from nova.guidance.sas import (SASAxisConfig, SASConfig, SASTVCConfig,
                               StabilityAugmentationSystem)
from nova.physics.integrator import ModalParams, build_deriv_fn, integrate_state, rk4_step
from nova.physics.propulsion import _gimbal_direction
from nova.structural.aeroelastic import (
    AeroelasticConfig, AeroelasticError, AeroLoadModel, FlexCoupler, FlexModeTable,
    FlightCondition, StructuralLimits, StructuralSections, ThrustCondition, TickCoupling,
    evaluate_bending_stress, flex_fields, imu_sensed_rates)
from nova.structural.beam_model import FreeFreeBeam, ModeSchedule

L = 50.0
N_MODES = 3
EYE3 = np.eye(3)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

def uniform_beam(zeta=0.015) -> FreeFreeBeam:
    return FreeFreeBeam.uniform(L, 5.0e9, 2000.0, 40, mu_prop_kg_m=6000.0, x_imu_m=40.0,
                                x_nozzle_m=0.0, damping_ratio=zeta)


def nonuniform_beam() -> FreeFreeBeam:
    x = np.linspace(0.0, L, 41)
    k = np.arange(40)
    ei = np.where(k < 10, 3.0e9, 6.0e9)
    mu_dry = np.linspace(1500.0, 3500.0, 40)
    mu_prop = np.where((k >= 8) & (k < 30), 5000.0, 0.0)
    return FreeFreeBeam(x, ei, mu_dry, mu_prop, x_imu_m=38.0, x_nozzle_m=0.0, damping_ratio=0.015)


def trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def make_coupling(beam, f=0.5, *, aero=None, flight=None, thrust=None, mass=None, inertia=None,
                  rot=None, r_noz=(-20.0, 0.0, 0.0), **cfg_kwargs):
    table = FlexModeTable(beam, N_MODES, 9)
    cfg = AeroelasticConfig(table, aero_load=aero, couple_aero=aero is not None, **cfg_kwargs)
    shapes = table.at(f)
    inertia = np.diag([1.0e6, 1.0e9, 1.0e9]) if inertia is None else inertia
    tc = TickCoupling(shapes, cfg, flight, thrust, shapes.mass_kg if mass is None else mass,
                      np.linalg.inv(inertia), EYE3 if rot is None else rot, np.array(r_noz), None)
    return table, cfg, shapes, tc


def rigid_state(eta=None, eta_dot=None, omega=(0.0, 0.0, 0.0), mass=2.0e5):
    return make_state(position_eci=[7.0e6, 0.0, 0.0], velocity_eci=[0.0, 7.0e3, 0.0],
                      quaternion=[1.0, 0.0, 0.0, 0.0], omega_body=omega, mass=mass,
                      eta=eta, eta_dot=eta_dot)


def propagate(state, n_steps, dt, deriv, modal):
    for _ in range(n_steps):
        state = integrate_state(deriv, state, dt, modal=modal)
    return state


# ---------------------------------------------------------------------------
# A. backward compatibility
# ---------------------------------------------------------------------------

def test_m0_integrator_matches_independent_reference_rk4():
    """M = 0 path: r, v, omega, q equal a hand-written RK4 + RKMK4 reference."""
    inertia = np.diag([2.0e5, 9.0e6, 9.0e6])
    tau = np.array([1.0e3, -5.0e3, 2.0e3])
    deriv = build_deriv_fn(np.array([1e4, 0.0, -2e3]), tau, inertia, 2.0e5)
    s0 = rigid_state(omega=(0.01, 0.03, -0.02))
    dt = 0.01
    s1 = integrate_state(deriv, s0, dt)

    def aug(z, t):
        d = deriv(z[:9], t)
        th, w = z[9:12], z[6:9]
        txw = np.cross(th, w)
        return np.concatenate([d, w + 0.5 * txw + np.cross(th, txw) / 12.0])

    z0 = np.concatenate([s0.position_eci, s0.velocity_eci, s0.omega_body, np.zeros(3)])
    k1 = aug(z0, 0.0)
    k2 = aug(z0 + 0.5 * dt * k1, 0.5 * dt)
    k3 = aug(z0 + 0.5 * dt * k2, 0.5 * dt)
    k4 = aug(z0 + dt * k3, dt)
    z1 = z0 + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    np.testing.assert_allclose(s1.position_eci, z1[0:3], rtol=1e-13, atol=0)
    np.testing.assert_allclose(s1.velocity_eci, z1[3:6], rtol=1e-13, atol=0)
    np.testing.assert_allclose(s1.omega_body, z1[6:9], rtol=1e-13, atol=0)
    np.testing.assert_allclose(s1.quaternion, quaternion_multiply(s0.quaternion, exp_map_q(z1[9:12])),
                               rtol=1e-13, atol=1e-16)
    assert s1.n_modes == 0


def test_coupling_disabled_is_exactly_stage2_and_rigid_is_bit_identical():
    beam = uniform_beam()
    table = FlexModeTable(beam, N_MODES, 9)
    cfg = AeroelasticConfig(table, aero_load=AeroLoadModel.uniform(L, 30.0), coupling_enabled=False)
    shapes = table.at(0.5)
    modal = FlexCoupler(cfg).prepare_tick(
        shapes, flight=FlightCondition(3e4, 0.02, 400.0), thrust=ThrustCondition(5e6, 0.01),
        mass_kg=2e5, inertia_inv_body=np.linalg.inv(np.diag([1e6, 1e9, 1e9])), r_body_to_eci=EYE3,
        r_nozzle_body=np.array([-20.0, 0, 0]))
    assert modal.generalized_force is None and modal.rigid_coupling is None

    inertia = np.diag([1e6, 1e9, 1e9])
    deriv = build_deriv_fn(np.zeros(3), np.zeros(3), inertia, 2e5)
    eta0 = np.array([1e-2, -2e-3, 5e-4])
    s_flex = propagate(rigid_state(eta0, np.zeros(3), omega=(0, 0.01, 0)), 1000, 0.002, deriv, modal)
    s_rigid = propagate(rigid_state(omega=(0, 0.01, 0)), 1000, 0.002, deriv, None)
    for name in ("position_eci", "velocity_eci", "quaternion", "omega_body"):
        np.testing.assert_array_equal(getattr(s_flex, name), getattr(s_rigid, name))

    # modal block = free damped oscillator (Stage-2 behaviour)
    t = 200 * 0.01
    w, z = shapes.omega_rad_s, beam.damping_ratio
    wd = w * math.sqrt(1.0 - z * z)
    exact = np.exp(-z * w * t) * eta0 * (np.cos(wd * t) + z * w / wd * np.sin(wd * t))
    np.testing.assert_allclose(s_flex.eta, exact, rtol=2e-4, atol=1e-9)


def test_zero_load_coupling_has_no_effect_on_rigid_trajectory():
    """Coupling ON but no flight loads, no thrust, eta = 0 -> hooks absent, rigid bit-identical."""
    beam = uniform_beam()
    _, _, shapes, tc = make_coupling(beam, aero=AeroLoadModel.uniform(L, 30.0))   # flight=None, thrust=None
    assert not tc.active
    modal = tc.modal_params()
    deriv = build_deriv_fn(np.array([1e4, 0, 0]), np.zeros(3), np.diag([1e6, 1e9, 1e9]), 2e5)
    a = propagate(rigid_state(np.zeros(3), np.zeros(3)), 100, 0.01, deriv, modal)
    b = propagate(rigid_state(), 100, 0.01, deriv, None)
    np.testing.assert_array_equal(a.velocity_eci, b.velocity_eci)
    np.testing.assert_array_equal(a.omega_body, b.omega_body)
    np.testing.assert_array_equal(a.eta, np.zeros(3))


def test_hooks_vanish_at_zero_state_and_zero_incidence():
    """eta = eta_dot = 0, alpha_0 = 0, no pitch rate, gimbal = 0 => Q = 0 and no rigid increment."""
    beam = uniform_beam()
    _, _, _, tc = make_coupling(beam, aero=AeroLoadModel.linear_from_totals(L, 30.0, 0.55 * L),
                                flight=FlightCondition(3e4, 0.0, 400.0), thrust=ThrustCondition(5e6, 0.0))
    z3 = np.zeros(3)
    np.testing.assert_array_equal(tc.generalized_force(0.0, np.zeros(9), z3, z3), z3)
    np.testing.assert_array_equal(tc.rigid_increment(0.0, np.zeros(9), z3, z3), np.zeros(9))


def test_integrator_hook_validation():
    with pytest.raises(TypeError):
        ModalParams(np.array([10.0]), rigid_coupling=42)
    bad = ModalParams(np.array([10.0]), rigid_coupling=lambda t, y, e, ed: np.zeros(3))
    deriv = build_deriv_fn(np.zeros(3), np.zeros(3), np.eye(3), 1.0)
    with pytest.raises(ValueError, match="rigid_coupling"):
        integrate_state(deriv, rigid_state(np.zeros(1), np.zeros(1), mass=1.0), 0.01, modal=bad)


# ---------------------------------------------------------------------------
# B. modal force projection
# ---------------------------------------------------------------------------

def test_mode_table_agrees_with_mode_schedule():
    beam = nonuniform_beam()
    table, sched = FlexModeTable(beam, N_MODES, 17), ModeSchedule(beam, N_MODES, 17)
    for f in (0.0, 0.13, 0.5, 0.97, 1.0):
        a, s = table.at(f), sched.at(f)
        np.testing.assert_allclose(a.omega_rad_s, s.omega_rad_s, rtol=1e-12)
        np.testing.assert_allclose(a.dphi_imu, s.dphi_imu, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(a.dphi_nozzle, s.dphi_nozzle, rtol=1e-10, atol=1e-15)


def _analytic_free_free_tip_values(n: int, mu: float):
    """Closed-form uniform free-free shapes phi_i(L), mass-normalised by quadrature."""
    out = []
    x = np.linspace(0.0, L, 20001)
    for bl in (4.7300407449, 7.8532046241, 10.9956078380)[:n]:
        b = bl / L
        sig = (math.cosh(bl) - math.cos(bl)) / (math.sinh(bl) - math.sin(bl))
        shape = lambda xx: (np.cosh(b * xx) + np.cos(b * xx) - sig * (np.sinh(b * xx) + np.sin(b * xx)))
        norm = 1.0 / math.sqrt(mu * trapz(shape(x) ** 2, x))
        sign = 1.0 if float(shape(np.array(L))) > 0.0 else -1.0
        out.append((sign * norm * float(shape(np.array(L))), sign * norm * float(shape(np.array(0.0)))))
    return np.array(out)


def test_point_load_projection_matches_analytic_mode_shape_and_sign():
    """Thrust at the nozzle: Q_i = phi_i(x_noz) * T sin(g), positive gimbal pitch = UP force."""
    beam = uniform_beam()
    T, g = 4.0e6, 0.03
    _, _, shapes, tc = make_coupling(beam, f=0.5, thrust=ThrustCondition(T, g))
    mu = 2000.0 + 0.5 * 6000.0
    q = tc.generalized_force(0.0, np.zeros(9), np.zeros(3), np.zeros(3))
    # (1) against the full-beam solve (same mesh): essentially exact
    ref = beam.solve(N_MODES, 0.5).shape(0.0) * T * math.sin(g)
    np.testing.assert_allclose(q, ref, rtol=1e-8)
    # (2) against the closed-form free-free shape (40-element FE vs analytic: ~1e-3)
    analytic = _analytic_free_free_tip_values(N_MODES, mu)[:, 1] * T * math.sin(g)
    np.testing.assert_allclose(q, analytic, rtol=5e-3)
    # sign: mode 1 has the same sign at both ends, so an up-force at the nozzle gives Q_1 > 0
    assert q[0] > 0.0 and np.all(np.sign(q) == np.sign(analytic))
    # tip force check of the shape convention w(L) > 0
    assert np.all(beam.solve(N_MODES, 0.5).shape(L) > 0.0)


def test_distributed_projection_matches_fine_quadrature_nonuniform_beam():
    beam = nonuniform_beam()
    f_grid = float(FlexModeTable(beam, N_MODES, 9).fractions[4])
    aero = AeroLoadModel(np.array([0.0, 12.5, 30.0, 43.75, L]), np.array([0.1, 0.8, 0.3, 1.2, 0.0]))
    q_inf, a0, V = 3.0e4, 0.02, 400.0
    _, _, shapes, tc = make_coupling(beam, f=f_grid, aero=aero, flight=FlightCondition(q_inf, a0, V))
    q = tc.generalized_force(0.0, np.zeros(9), np.zeros(3), np.zeros(3))
    modes = beam.solve(N_MODES, f_grid)
    x = np.linspace(0.0, L, 80001)
    ph = modes.shape(x)
    ref = np.array([q_inf * a0 * trapz(aero.evaluate(x) * ph[:, i], x) for i in range(N_MODES)])
    np.testing.assert_allclose(q, ref, rtol=2e-6)


@pytest.mark.parametrize("density", [(1.0, 1.0), (0.2, 2.2)])
def test_rigid_mode_orthogonality_uniform_and_linear_load_excite_nothing(density):
    """Uniform beam: ∫φ dx = ∫xφ dx = 0, so uniform or linear c'(x) cannot excite elastic modes."""
    beam = uniform_beam()
    aero = AeroLoadModel(np.array([0.0, L]), np.array(density))
    _, _, shapes, tc = make_coupling(beam, aero=aero, flight=FlightCondition(3e4, 0.05, 400.0))
    q = tc.generalized_force(0.0, np.zeros(9), np.zeros(3), np.zeros(3))
    scale = 3e4 * 0.05 * trapz(aero.evaluate(shapes.x_q_m) * np.abs(shapes.phi_q[:, 0]), shapes.x_q_m)
    assert np.max(np.abs(q)) < 1e-8 * abs(scale)


def test_aero_load_model_calibration_and_validation():
    m = AeroLoadModel.linear_from_totals(L, 30.0, 0.55 * L)
    assert m.cn_alpha_area_m2 == pytest.approx(30.0, rel=1e-12)
    assert m.x_cp_m == pytest.approx(0.55 * L, rel=1e-12)
    with pytest.raises(AeroelasticError):
        AeroLoadModel.linear_from_totals(L, 30.0, 0.9 * L)          # needs negative density
    with pytest.raises(AeroelasticError):
        AeroLoadModel(np.array([0.0, 1.0]), np.array([-1.0, 1.0]))


# ---------------------------------------------------------------------------
# C. two-way coupling
# ---------------------------------------------------------------------------

def _fine_matrices(beam, f, aero, x_cg, n=80001):
    modes = beam.solve(N_MODES, f)
    x = np.linspace(0.0, L, n)
    ph, dph, c = modes.shape(x), modes.slope(x), aero.evaluate(x)
    m = N_MODES
    A = np.array([[trapz(c * ph[:, i] * dph[:, j], x) for j in range(m)] for i in range(m)])
    B = np.array([[trapz(c * ph[:, i] * ph[:, j], x) for j in range(m)] for i in range(m)])
    g = np.array([trapz(c * ph[:, i], x) for i in range(m)])
    h = np.array([trapz(c * (x - x_cg) * ph[:, i], x) for i in range(m)])
    s = np.array([trapz(c * dph[:, i], x) for i in range(m)])
    r = np.array([trapz(c * (x - x_cg) * dph[:, i], x) for i in range(m)])
    return modes, A, B, g, h, s, r


def test_flex_slope_feeds_back_into_aero_modal_force_and_rigid_body():
    beam = nonuniform_beam()
    aero = AeroLoadModel(np.array([0.0, 20.0, 40.0, L]), np.array([0.2, 0.9, 0.6, 0.1]))
    q_inf, a0, V = 3.0e4, 0.01, 400.0
    f_grid = float(FlexModeTable(beam, N_MODES, 9).fractions[6])
    _, _, shapes, tc = make_coupling(beam, f=f_grid, aero=aero, flight=FlightCondition(q_inf, a0, V),
                                     mass=1.0, inertia=np.eye(3))
    modes, A, B, g, h, s, r = _fine_matrices(beam, f_grid, aero, shapes.x_cg_m)
    eta = np.array([2.0e-2, -1.0e-2, 4.0e-3])
    z = np.zeros(3)
    q0 = tc.generalized_force(0.0, np.zeros(9), z, z)
    q1 = tc.generalized_force(0.0, np.zeros(9), eta, z)
    np.testing.assert_allclose(q1 - q0, q_inf * A @ eta, rtol=1e-5, atol=1e-9)

    # rigid reaction: Delta N = q ∫ c' theta_flex dx, force along -Z (UP positive normal load)
    x = np.linspace(0.0, L, 80001)
    _, theta, _ = flex_fields(modes, eta, x)
    d_n = q_inf * trapz(aero.evaluate(x) * theta, x)
    d_my = q_inf * trapz(aero.evaluate(x) * (x - shapes.x_cg_m) * theta, x)
    inc = tc.rigid_increment(0.0, np.zeros(9), eta, z)       # m = 1, I = 1, R = I
    assert inc[5] == pytest.approx(-d_n, rel=1e-5)             # a_z = -ΔN
    assert inc[7] == pytest.approx(d_my, rel=1e-5)             # nose-up positive
    np.testing.assert_array_equal(inc[:3], np.zeros(3))
    assert inc[3] == 0.0 and inc[4] == 0.0 and inc[6] == 0.0 and inc[8] == 0.0
    # the slope genuinely changes the load (nonzero effect)
    assert abs(d_n) > 0.0 and np.linalg.norm(q1 - q0) > 0.0


def test_flex_plunge_rate_gives_aerodynamic_damping_terms_and_flag_removes_them():
    beam = uniform_beam()
    aero = AeroLoadModel(np.array([0.0, 0.75 * L, L]), np.array([0.2, 0.2, 2.0]))
    q_inf, V = 3.0e4, 400.0
    flight = FlightCondition(q_inf, 0.0, V)
    ed = np.array([1.0e-2, 0.0, 0.0])
    z = np.zeros(3)
    _, _, shapes, tc_on = make_coupling(beam, aero=aero, flight=flight, mass=1.0, inertia=np.eye(3))
    _, _, _, tc_off = make_coupling(beam, aero=aero, flight=flight, mass=1.0, inertia=np.eye(3),
                                    include_aero_damping=False)
    q_on = tc_on.generalized_force(0.0, np.zeros(9), z, ed)
    np.testing.assert_array_equal(tc_off.generalized_force(0.0, np.zeros(9), z, ed), z)
    modes, A, B, g, h, s, r = _fine_matrices(beam, 0.5, aero, shapes.x_cg_m)
    np.testing.assert_allclose(q_on, -q_inf * B @ ed / V, rtol=1e-5, atol=1e-12)
    assert q_on[0] < 0.0                                   # opposes the modal velocity
    # up-moving structure => reduced incidence => downward reaction on the rigid body
    inc = tc_on.rigid_increment(0.0, np.zeros(9), z, ed)
    assert inc[5] > 0.0                                    # a_z (down) > 0 because ΔN < 0


def test_slope_at_nozzle_adds_to_gimbal_angle_in_thrust_and_moment():
    beam = uniform_beam()
    T, g_cmd = 4.0e6, 0.01
    r_noz = np.array([-20.0, 0.0, 0.0])
    _, _, shapes, tc = make_coupling(beam, thrust=ThrustCondition(T, g_cmd, 0.0), mass=1.0,
                                     inertia=np.eye(3), r_noz=tuple(r_noz))
    eta = np.array([3.0e-3, 1.0e-3, -2.0e-3])
    theta = float(shapes.dphi_nozzle @ eta)
    w = float(shapes.phi_nozzle @ eta)
    inc = tc.rigid_increment(0.0, np.zeros(9), eta, np.zeros(3))
    n = np.array([1.0, 0.0, 0.0])
    f1 = T * _gimbal_direction(n, g_cmd + theta, 0.0)
    f0 = T * _gimbal_direction(n, g_cmd, 0.0)
    np.testing.assert_allclose(inc[3:6], f1 - f0, rtol=1e-12, atol=1e-6)
    d_m = np.cross(r_noz + np.array([0.0, 0.0, -w]), f1) - np.cross(r_noz, f0)
    np.testing.assert_allclose(inc[6:9], d_m, rtol=1e-12, atol=1e-6)
    # small-angle sanity: ΔF_z ≈ -T cos(g) θ (UP force for nose-up slope), ΔM_y < 0 (nose-down)
    assert inc[5] == pytest.approx(-T * math.cos(g_cmd) * theta, rel=5e-3)
    assert (theta > 0.0) == (inc[7] < 0.0) or abs(theta) < 1e-12 or abs(w) > 20.0 * abs(theta)
    # modal force sees the same lateral force
    q = tc.generalized_force(0.0, np.zeros(9), eta, np.zeros(3))
    np.testing.assert_allclose(q, shapes.phi_nozzle * (-f1[2]), rtol=1e-12)

    # nozzle-displacement flag removes exactly the δ term
    _, _, _, tc_nd = make_coupling(beam, thrust=ThrustCondition(T, g_cmd, 0.0), mass=1.0,
                                   inertia=np.eye(3), r_noz=tuple(r_noz), include_nozzle_displacement=False)
    inc_nd = tc_nd.rigid_increment(0.0, np.zeros(9), eta, np.zeros(3))
    np.testing.assert_allclose(inc_nd[6:9], np.cross(r_noz, f1) - np.cross(r_noz, f0), rtol=1e-12, atol=1e-6)


def test_eta_responds_dynamically_and_matches_independent_ode():
    """
    Integrator + coupler vs an independent RK4 of the SAME linear modal ODE built from fine
    quadrature on the full beam. The rigid body is made ~immovable (huge m, I) so the modal
    equation decouples from rigid motion.
    """
    beam = uniform_beam()
    aero = AeroLoadModel(np.array([0.0, 20.0, 35.0, L]), np.array([1.0, 2.0, 12.0, 0.0]))
    q_inf, a0, V = 5.0e4, 0.03, 400.0
    table, cfg, shapes, tc = make_coupling(beam, f=0.5, aero=aero, flight=FlightCondition(q_inf, a0, V),
                                           mass=1.0e12, inertia=np.diag([1e15, 1e15, 1e15]))
    modes, A, B, g, h, s, r = _fine_matrices(beam, 0.5, aero, shapes.x_cg_m)
    w, zeta = shapes.omega_rad_s, beam.damping_ratio
    dt, n = 0.005, 800

    state = rigid_state(np.zeros(3), np.zeros(3), mass=1.0e12)
    deriv = build_deriv_fn(np.zeros(3), np.zeros(3), np.diag([1e15, 1e15, 1e15]), 1.0e12)
    out = propagate(state, n, dt, deriv, tc.modal_params())

    def f(x):
        e, ed = x[:3], x[3:]
        return np.concatenate([ed, -2 * zeta * w * ed - w ** 2 * e + q_inf * (g * a0 + A @ e - B @ ed / V)])
    x = np.zeros(6)
    sub = 10
    for _ in range(n * sub):
        h_ = dt / sub
        k1 = f(x); k2 = f(x + 0.5 * h_ * k1); k3 = f(x + 0.5 * h_ * k2); k4 = f(x + h_ * k3)
        x = x + h_ / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    np.testing.assert_allclose(out.eta, x[:3], rtol=2e-3, atol=1e-9)
    np.testing.assert_allclose(out.eta_dot, x[3:], rtol=2e-3, atol=1e-8)
    assert np.max(np.abs(out.eta)) > 1e-3                      # eta really moved
    # with aero coupling switched off the same flight condition excites nothing
    _, _, _, tc_off = make_coupling(beam, aero=None, flight=FlightCondition(q_inf, a0, V), mass=1e12,
                                    inertia=np.diag([1e15] * 3))
    out_off = propagate(state, 50, dt, deriv, tc_off.modal_params())
    np.testing.assert_array_equal(out_off.eta, np.zeros(3))


def test_flex_reaction_reaches_the_rigid_body():
    """Once eta != 0 the flex-induced aero moment must change the rigid pitch rate (two-way)."""
    beam = uniform_beam()
    aero = AeroLoadModel.linear_from_totals(L, 300.0, 0.45 * L)
    table, cfg, shapes, tc = make_coupling(beam, aero=aero, flight=FlightCondition(5e4, 0.03, 400.0))
    inertia = np.diag([1e6, 1e9, 1e9])
    deriv = build_deriv_fn(np.zeros(3), np.zeros(3), inertia, shapes.mass_kg)
    s0 = rigid_state(np.zeros(3), np.zeros(3), mass=shapes.mass_kg)
    s1 = propagate(s0, 300, 0.01, deriv, tc.modal_params())
    assert np.max(np.abs(s1.eta)) > 0.0
    assert abs(s1.omega_body[1]) > 0.0 and s1.omega_body[0] == 0.0 and s1.omega_body[2] == 0.0
    assert np.all(np.isfinite(s1.to_flat()))


def test_aero_damping_decay_rate_matches_prediction():
    beam = uniform_beam(zeta=None)
    aero = AeroLoadModel.uniform(L, 300.0)                     # uniform c' & mu -> B diagonal
    q_inf, V = 1.0e5, 400.0
    flight = FlightCondition(q_inf, 0.0, V)
    big = dict(mass=1.0e12, inertia=np.diag([1e15] * 3))
    results = {}
    for flag in (True, False):
        table, cfg, shapes, tc = make_coupling(beam, aero=aero, flight=flight,
                                               include_aero_damping=flag, **big)
        deriv = build_deriv_fn(np.zeros(3), np.zeros(3), np.diag([1e15] * 3), 1.0e12)
        s = propagate(rigid_state(np.zeros(3), np.array([1e-2, 0, 0]), mass=1e12), 1000, 0.01, deriv,
                      tc.modal_params())
        w = shapes.omega_rad_s
        results[flag] = 0.5 * (s.eta_dot[0] ** 2 + (w[0] * s.eta[0]) ** 2)
    e0 = 0.5 * 1e-4
    assert results[False] == pytest.approx(e0, rel=2e-3)       # undamped beam, no aero damping: conserved
    modes, A, B, g, h, s_, r = _fine_matrices(beam, 0.5, aero, shapes.x_cg_m)
    dzeta = q_inf * B[0, 0] / (2.0 * shapes.omega_rad_s[0] * V)
    predicted = e0 * math.exp(-2.0 * dzeta * shapes.omega_rad_s[0] * 10.0)
    assert results[True] < results[False]
    assert results[True] == pytest.approx(predicted, rel=0.05)


# ---------------------------------------------------------------------------
# D. IMU pickup, notch filter, SAS
# ---------------------------------------------------------------------------

def test_imu_flex_rate_pickup_at_x_imu():
    beam = nonuniform_beam()
    table = FlexModeTable(beam, N_MODES, 9)
    f_grid = float(table.fractions[3])
    shapes = table.at(f_grid)
    eta_dot = np.array([2.0e-3, -1.0e-3, 5.0e-4])
    omega = np.array([0.02, 0.05, -0.01])
    sensed = imu_sensed_rates(omega, shapes.dphi_imu, eta_dot)
    ref = beam.solve(N_MODES, f_grid).slope(beam.x_imu_m) @ eta_dot         # Σ φ'_i(x_IMU) η̇_i
    assert sensed[1] - omega[1] == pytest.approx(ref, rel=1e-6)
    assert sensed[0] == omega[0] and sensed[2] == omega[2]                    # pitch plane only
    np.testing.assert_array_equal(imu_sensed_rates(omega, shapes.dphi_imu, np.zeros(3)), omega)
    # the input must not be modified
    assert omega[1] == 0.05
    # diagnose() reports the same pickup
    cfg = AeroelasticConfig(table, couple_aero=False)
    d = FlexCoupler(cfg).diagnose(shapes, np.zeros(3), eta_dot, omega)
    assert d.theta_dot_imu_rad_s == pytest.approx(ref, rel=1e-6)
    np.testing.assert_allclose(d.sensed_rates_rad_s, sensed, rtol=0, atol=1e-15)


def test_notch_frequency_response_depth_passband_and_prewarping():
    dt = 0.01
    cfg = NotchFilterConfig(freq_hz=2.0, q_factor=2.0, depth_db=40.0)
    flt = NotchFilter(cfg, dt)
    wn = cfg.omega_rad_s
    assert flt.gain(wn) == pytest.approx(cfg.zeta_zero / cfg.zeta_pole, rel=1e-9)      # = 0.01
    assert flt.attenuation_db(wn) == pytest.approx(40.0, abs=1e-6)
    assert flt.gain(1e-9) == pytest.approx(1.0, abs=1e-9)                                # DC
    assert flt.gain(math.pi / dt) == pytest.approx(1.0, abs=1e-9)                        # Nyquist
    assert flt.gain(0.1 * wn) > 0.998 and flt.gain(10 * wn) > 0.99
    # centre is exactly where requested: no lower gain anywhere on a fine scan
    ws = np.linspace(0.5 * wn, 1.5 * wn, 20001)
    assert abs(ws[int(np.argmin([flt.gain(w_) for w_ in ws]))] - wn) < 1e-3 * wn
    # pre-warping keeps the centre exact even when w_n·dt is large (plain Tustin would not)
    big = NotchFilter(NotchFilterConfig(freq_hz=10.0, q_factor=2.0, depth_db=40.0), 0.02)
    assert big.gain(2 * math.pi * 10.0) == pytest.approx(0.01, rel=1e-9)
    # coefficients: poles inside the unit circle
    b0, b1, b2, a1, a2 = flt.coefficients
    assert np.all(np.abs(np.roots([1.0, a1, a2])) < 1.0)
    # disabled filter is a pass-through
    off = NotchFilter(NotchFilterConfig(freq_hz=2.0, enabled=False), dt)
    assert off.step(0.123) == 0.123 and off.gain(wn) == 1.0


def test_notch_time_domain_attenuation_matches_frequency_response():
    dt = 0.01
    cfg = NotchFilterConfig(freq_hz=1.8, q_factor=2.0, depth_db=40.0)
    for freq_hz, tol in ((1.8, None), (0.2, None), (8.0, None)):
        flt = NotchFilter(cfg, dt)
        w = 2 * math.pi * freq_hz
        t = np.arange(int(40.0 / dt)) * dt
        y = np.array([flt.step(math.sin(w * tk)) for tk in t])
        amp = np.max(np.abs(y[int(30.0 / dt):]))                 # after the transient
        assert amp == pytest.approx(flt.gain(w), rel=2e-2, abs=2e-4)
    # determinism
    a = NotchFilter(cfg, dt); b = NotchFilter(cfg, dt)
    xs = np.sin(np.arange(500) * 0.37)
    assert [a.step(v) for v in xs] == [b.step(v) for v in xs]


def test_notch_prime_has_no_startup_kick_and_retune_moves_the_centre():
    dt = 0.01
    flt = NotchFilter(NotchFilterConfig(freq_hz=2.0), dt)
    flt.prime(0.5)
    assert all(abs(flt.step(0.5) - 0.5) < 1e-12 for _ in range(50))
    wn_old = flt.omega_rad_s
    flt.retune(1.2)
    assert flt.freq_hz == pytest.approx(1.2)
    assert flt.gain(2 * math.pi * 1.2) == pytest.approx(0.01, rel=1e-9)
    assert flt.gain(wn_old) > 0.3
    with pytest.raises(NotchFilterError):
        NotchFilter(NotchFilterConfig(freq_hz=60.0), 0.01)       # at Nyquist
    with pytest.raises(NotchFilterError):
        NotchFilterConfig(freq_hz=-1.0)
    with pytest.raises(NotchFilterError):
        notch_coefficients(10.0, 0.01, 0.2, 0.0)


def _sas_state(omega=(0.0, 0.0, 0.0)):
    return make_state(position_eci=[7e6, 0, 0], velocity_eci=[0, 7e3, 0], quaternion=[1, 0, 0, 0],
                      omega_body=omega, mass=1e5)


def test_sas_default_path_is_unchanged_without_notch_or_sensed_rates():
    dt = 0.01
    gains = SASAxisConfig(kp=0.5, ki=0.02, kd=0.01, max_authority=1.0)
    a = StabilityAugmentationSystem(SASConfig(roll=gains, pitch=gains, yaw=gains))
    b = StabilityAugmentationSystem(SASConfig(roll=gains, pitch=gains, yaw=gains, notch=None, tvc=None))
    for k in range(50):
        om = (0.01 * k, 0.02 * math.sin(0.1 * k), -0.01)
        ca, da = a.step(_sas_state(om), ControlInput(gimbal_pitch=0.001), dt)
        cb, db = b.step(_sas_state((0, 0, 0)), ControlInput(gimbal_pitch=0.001), dt, sensed_rates=np.array(om))
        assert (ca.elevator, ca.aileron, ca.rudder) == (cb.elevator, cb.aileron, cb.rudder)
        assert ca.gimbal_pitch == 0.001 and ca.gimbal_yaw == 0.0          # no TVC routing by default
        assert da.notch_active is False and da.notch_freq_hz == 0.0


def test_sas_notch_blocks_bending_tone_but_passes_rigid_rate():
    dt, f_mode = 0.01, 1.8
    gains = SASAxisConfig(kp=1.0, ki=0.0, kd=0.0, max_authority=1.0)
    plain = StabilityAugmentationSystem(SASConfig(roll=gains, pitch=gains, yaw=gains))
    notched = StabilityAugmentationSystem(SASConfig(roll=gains, pitch=gains, yaw=gains,
                                                    notch=NotchFilterConfig(freq_hz=f_mode, q_factor=2.0)))
    rigid_q = 0.02
    amp_flex = 0.01
    corr_plain, corr_notch = [], []
    for k in range(4000):
        t = k * dt
        sensed = np.array([0.0, rigid_q + amp_flex * math.sin(2 * math.pi * f_mode * t), 0.0])
        _, dp = plain.step(_sas_state(), ControlInput(), dt, sensed_rates=sensed)
        _, dn = notched.step(_sas_state(), ControlInput(), dt, sensed_rates=sensed)
        corr_plain.append(dp.pitch_correction); corr_notch.append(dn.pitch_correction)
    tail = slice(3000, None)
    ac = lambda c: 0.5 * (max(c[tail]) - min(c[tail]))
    mean = lambda c: float(np.mean(c[tail]))
    assert ac(corr_plain) == pytest.approx(amp_flex, rel=0.02)              # plain SAS chases the tone
    assert ac(corr_notch) < 0.02 * ac(corr_plain)                            # notch removes it
    assert mean(corr_notch) == pytest.approx(mean(corr_plain), rel=1e-3)     # rigid rate still damped
    assert mean(corr_notch) == pytest.approx(-rigid_q, rel=1e-3)
    # scheduling the centre moves the notch
    notched.set_notch_frequency_hz(1.2)
    _, d = notched.step(_sas_state(), ControlInput(), dt, sensed_rates=np.zeros(3))
    assert d.notch_freq_hz == pytest.approx(1.2)
    assert d.sensed_pitch_rate == 0.0


def test_gimbal_sign_convention_and_tvc_routing_damps_rigid_pitch():
    """
    Pins the sign chain: propulsion's R_y(+g) on an aft nozzle gives a NEGATIVE (nose-down) pitch
    moment and R_z(+g) a NEGATIVE yaw moment, hence SASTVCConfig's default signs of -1.
    """
    r_noz = np.array([-20.0, 0.0, 0.0])
    n = np.array([1.0, 0.0, 0.0])
    T = 1.0e6
    m_pitch = np.cross(r_noz, T * _gimbal_direction(n, 0.02, 0.0))
    m_yaw = np.cross(r_noz, T * _gimbal_direction(n, 0.0, 0.02))
    assert m_pitch[1] < 0.0 and m_yaw[2] < 0.0

    def run(sign):
        sas = StabilityAugmentationSystem(SASConfig(
            pitch=SASAxisConfig(kp=10.0, ki=0.0, kd=0.0, max_authority=1.0),
            tvc=SASTVCConfig(pitch_gain_rad=0.05, pitch_sign=sign)))
        iyy = 5.0e7
        deriv_state = rigid_state(omega=(0.0, 0.05, 0.0), mass=1.0e5)
        dt = 0.01
        q0 = deriv_state.omega_body[1]
        state = deriv_state
        for _ in range(2000):
            cmd, _ = sas.step(state, ControlInput(), dt)
            f = T * _gimbal_direction(n, cmd.gimbal_pitch, 0.0)
            tau = np.cross(r_noz, f)
            deriv = build_deriv_fn(np.zeros(3), tau, np.diag([1e6, iyy, iyy]), state.mass)
            state = integrate_state(deriv, state, dt)
        return abs(state.omega_body[1]) / abs(q0)

    assert run(-1.0) < 0.05          # default sign: restoring, rate decays
    assert run(+1.0) > 1.0           # wrong sign: grows (pins that the default is not arbitrary)


# ---------------------------------------------------------------------------
# E. bending stress / margin
# ---------------------------------------------------------------------------

def _stress_setup(sections=None):
    beam = uniform_beam()
    table = FlexModeTable(beam, N_MODES, 9)
    sections = sections or StructuralSections.uniform(beam, 70.0e9, 1.9)
    cfg = AeroelasticConfig(table, couple_aero=False, sections=sections,
                            limits=StructuralLimits(yield_stress_pa=3.0e8, safety_factor=1.25))
    return beam, table, cfg, table.at(0.5), FlexCoupler(cfg)


def test_stress_equals_E_ymax_abs_curvature_along_stations():
    beam, table, cfg, shapes, coupler = _stress_setup()
    eta = np.array([4.0e-1, -1.0e-1, 5.0e-2])
    rep = coupler.diagnose(shapes, eta, np.zeros(3), np.zeros(3)).stress
    modes = beam.solve(N_MODES, 0.5)
    _, _, kappa = flex_fields(modes, eta, rep.x_m)
    np.testing.assert_allclose(rep.curvature_per_m, kappa, rtol=1e-8, atol=1e-18)
    np.testing.assert_allclose(rep.sigma_pa, 70.0e9 * 1.9 * np.abs(kappa), rtol=1e-8, atol=1e-6)
    assert rep.x_m.size == 2 * beam.n_elements
    # mode 1 alone: bending moment peaks near mid-span
    rep1 = coupler.diagnose(shapes, np.array([0.4, 0, 0]), np.zeros(3), np.zeros(3)).stress
    assert abs(rep1.worst_x_m - 0.5 * L) < 0.1 * L


def test_margin_of_safety_and_exceedance_detection():
    beam, table, cfg, shapes, coupler = _stress_setup()
    unit = coupler.diagnose(shapes, np.array([1.0, 0.0, 0.0]), np.zeros(3), np.zeros(3)).stress
    allow = cfg.limits.allowable_pa
    assert allow == pytest.approx(2.4e8)
    a_crit = allow / unit.peak_sigma_pa                     # eta_1 at which peak stress = allowable
    half = coupler.diagnose(shapes, np.array([0.5 * a_crit, 0, 0]), np.zeros(3), np.zeros(3)).stress
    assert half.min_margin == pytest.approx(1.0, rel=1e-9) and not half.exceeded
    over = coupler.diagnose(shapes, np.array([1.5 * a_crit, 0, 0]), np.zeros(3), np.zeros(3)).stress
    assert over.min_margin == pytest.approx(1.0 / 1.5 - 1.0, rel=1e-9) and over.exceeded
    assert over.peak_sigma_pa == pytest.approx(1.5 * allow, rel=1e-9)
    zero = coupler.diagnose(shapes, np.zeros(3), np.zeros(3), np.zeros(3)).stress
    assert zero.peak_sigma_pa == 0.0 and np.isinf(zero.min_margin) and not zero.exceeded


def test_stress_uses_local_section_properties_and_extra_moment():
    beam = uniform_beam()
    n = beam.n_elements
    y = np.full(n, 1.0); y[10:15] = 2.5                    # a fat section
    sec = StructuralSections(np.full(n, 70e9), y)
    beam_, table, cfg, shapes, coupler = _stress_setup(sec)
    eta = np.array([0.3, 0.0, 0.0])
    rep = coupler.diagnose(shapes, eta, np.zeros(3), np.zeros(3)).stress
    el = np.arange(rep.x_m.size) // 2
    np.testing.assert_allclose(rep.sigma_pa, 70e9 * y[el] * np.abs(rep.curvature_per_m), rtol=1e-12)
    # extra (quasi-static) moment: sigma = y |EI kappa + M| / I = E y |kappa + M/EI|
    m_extra = np.full(rep.x_m.size, 2.0e8)
    rep2 = coupler.diagnose(shapes, eta, np.zeros(3), np.zeros(3), extra_moment_nm=m_extra).stress
    ei = beam.ei_n_m2[el]
    np.testing.assert_allclose(rep2.sigma_pa, 70e9 * y[el] * np.abs(rep.curvature_per_m + m_extra / ei), rtol=1e-12)
    with pytest.raises(AeroelasticError):
        evaluate_bending_stress(np.zeros(2), np.zeros(2), np.ones(2), np.ones(2), StructuralLimits(),
                                extra_moment_nm=np.zeros(2))


def test_sections_from_spec_checks_ei_consistency():
    beam = uniform_beam()
    ei = float(beam.ei_n_m2[0])
    seg = SimpleNamespace(ei_n_m2=ei, youngs_modulus_pa=70e9, outer_radius_m=1.9)
    spec = SimpleNamespace(segment_at=lambda x: seg)
    sec = StructuralSections.from_spec(spec, beam)
    assert sec.e_pa.shape == (beam.n_elements,) and np.all(sec.y_max_m == 1.9)
    bad = SimpleNamespace(segment_at=lambda x: SimpleNamespace(ei_n_m2=2 * ei, youngs_modulus_pa=70e9,
                                                               outer_radius_m=1.9))
    with pytest.raises(AeroelasticError):
        StructuralSections.from_spec(bad, beam)


def test_config_validation():
    beam = uniform_beam()
    table = FlexModeTable(beam, N_MODES, 5)
    with pytest.raises(AeroelasticError):
        AeroelasticConfig(table)                                         # couple_aero without a load model
    with pytest.raises(AeroelasticError):
        AeroelasticConfig(table, couple_aero=False,
                          sections=StructuralSections(np.ones(3) * 7e10, np.ones(3)))
    with pytest.raises(AeroelasticError):
        FlexModeTable(FreeFreeBeam.uniform(L, 5e9, 2000.0, 10), N_MODES, 5)   # no stations