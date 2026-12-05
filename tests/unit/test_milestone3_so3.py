"""
tests/unit/test_milestone3_so3.py
=================================
Milestone 3 — v2.0.0 integration and boundary suite for the SO(3) manifold
refactor of Project NOVA.

Run with:  PYTHONPATH=. python3 -m pytest tests/unit/test_milestone3_so3.py -v

Sections
--------
1. Quaternion double cover (q vs -q): DCM, Euler display, attitude error,
   propagation, integrator, SAS, PFD, renderer.
2. Frame direction and inverse consistency (ENU / body / ECEF / ECI) with
   concrete vector mappings anchored to the documented kinematics.
3. Boundary Euler conversion (gimbal lock, zero/small/huge angles).
4. Guidance / PFD / render integration smoke and invariant checks.

Convention anchors (taken from the source, not assumed)
-------------------------------------------------------
* Hamilton, scalar-first.  R(p (x) q) = R(p) R(q)          (transforms.py §8)
* q_dot = 1/2 q (x) (0, w_body);  q <- q (x) exp(w dt)      (transforms.py §8)
* euler_to_quaternion is the ZYX 3-2-1 sequence, R = Rz(yaw) Ry(pitch) Rx(roll)
  (transforms.py §6)

From these, R(q) maps BODY vectors to the reference frame.  Tests tagged
FINDING-1 pin that down; they fail if a function's direction label disagrees.

VehicleState / RenderFrame are built by signature introspection because their
constructors are not part of the attached excerpts.  If a required field is
unknown the helper fails with a message naming it; extend the candidate dicts
in make_state() / make_frame() accordingly.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import math
import re
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from nova.core.constants import EARTH_OMEGA, STD_GRAVITY
from nova.core.pipeline import ControlInput
from nova.core.state_vector import VehicleState
from nova.frames.transforms import (
    EXP_MAP_SMALL_ANGLE,
    T_ECEF_to_ECI,
    T_ECEF_to_ENU,
    T_ECI_to_ECEF,
    T_ECI_to_body,
    T_ENU_to_ECEF,
    T_ENU_to_body,
    T_body_to_ECI,
    T_body_to_ENU,
    assert_dcm_orthogonal,
    euler_to_quaternion,
    exp_map_q,
    hat_map,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_euler,
    xi_matrix,
)
from nova.guidance import controller as controller_mod
from nova.guidance import sas as sas_mod
from nova.guidance.controller import (
    ControllerConfig,
    ControllerOutput,
    VehicleController,
)
from nova.guidance.sas import (
    SASAxisConfig,
    SASConfig,
    SASDiagnostic,
    StabilityAugmentationSystem,
)
from nova.physics.aerodynamics import ControlDeflections
from nova.physics.integrator import build_deriv_fn, integrate_state
from nova.rendering import vehicle_render as vr_mod
from nova.rendering.vehicle_render import (
    VehicleRenderConfig,
    VehicleRenderer,
    VehicleScene,
    VehicleSegmentConfig,
    _body_camera_basis,
    _project_body,
    default_rocket_config,
)
from nova.rendering.viewport import RenderFrame
from nova.ui import pfd as pfd_mod
from nova.ui.pfd import PFDState, PrimaryFlightDisplay, _navball_angles

# ---------------------------------------------------------------------------
# Shared constants and helpers
# ---------------------------------------------------------------------------

PI = math.pi
IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0])
R0_ECI = np.array([6.571e6, 0.0, 0.0])
V0_ECI = np.array([0.0, 7784.0, 0.0])

FINDING_1 = (
    "FINDING-1: T_ENU_to_body(q) returns R(q). Under the documented kinematics "
    "(q_dot = 1/2 q (x) w_body, q <- q (x) exp(w dt), ZYX Euler) R(q) is the "
    "BODY->reference rotation, but the name/docstring and the consumers "
    "(pipeline.py Stage 3/9, pfd.py _body_direction) treat it as reference->body."
)


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _R_zyx(roll, pitch, yaw):
    """Active ZYX rotation matrix Rz(yaw) Ry(pitch) Rx(roll) (body -> reference)."""
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)


def _wrap(a):
    return (a + PI) % (2.0 * PI) - PI


def _random_quats(n=25, seed=20260704):
    rng = np.random.default_rng(seed)
    out = []
    for v in rng.normal(size=(n, 4)):
        out.append(v / np.linalg.norm(v))
    return out


# Orientations away from gimbal lock (used for round-trip comparisons).
SAMPLE_EULERS = [
    (0.0, 0.0, 0.0),
    (0.3, 0.2, 0.1),
    (-1.2, 0.7, 2.5),
    (3.0, -0.9, -2.8),
    (PI / 2, 0.1, PI / 2),
    (PI - 1e-3, 0.5, -PI + 1e-3),
    (0.0, 1.2, 0.5),
    (-0.4, -1.3, 1.0),
]
SAMPLE_QUATS = [euler_to_quaternion(*e) for e in SAMPLE_EULERS] + _random_quats()
Q_IDS = [f"q{i:02d}" for i in range(len(SAMPLE_QUATS))]


def _same_attitude(qa, qb, atol=1e-12):
    assert_allclose(T_ENU_to_body(qa), T_ENU_to_body(qb), atol=atol)


def _q_err(q_target, q):
    """Attitude error quaternion q_target* (x) q."""
    return quaternion_multiply(quaternion_conjugate(q_target), q)


def _rot_angle(qe):
    """Rotation angle [0, pi] encoded by a (possibly non-canonical) quaternion."""
    return 2.0 * math.atan2(float(np.linalg.norm(qe[1:])), abs(float(qe[0])))


def _shortest(qe):
    """Canonical shortest-path representative (scalar part >= 0)."""
    return qe if qe[0] >= 0.0 else -qe


def _construct(cls, candidates):
    """Build a dataclass-like object by matching constructor parameter names."""
    sig = inspect.signature(cls)
    kwargs, missing = {}, []
    for name, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if name in candidates:
            v = candidates[name]
            kwargs[name] = v.copy() if isinstance(v, np.ndarray) else v
        elif p.default is inspect.Parameter.empty:
            missing.append(name)
    if missing:
        pytest.fail(
            f"Cannot construct {cls.__name__}: required fields {missing} are not "
            f"provided by the test helper. Add them to the candidate dict."
        )
    return cls(**kwargs)


def make_state(q=None, omega=(0.0, 0.0, 0.0), r=R0_ECI, v=V0_ECI, mass=1000.0, t=0.0):
    q = IDENTITY_Q if q is None else q
    return _construct(VehicleState, dict(
        position_eci=np.array(r, dtype=np.float64),
        velocity_eci=np.array(v, dtype=np.float64),
        quaternion=np.array(q, dtype=np.float64),
        omega_body=np.array(omega, dtype=np.float64),
        mass=float(mass), time=t, mission_time=t, t=t,
    ))


def make_frame(q=None, omega=(0.0, 0.0, 0.0), r=R0_ECI, v=V0_ECI, throttle=0.0,
               thrust=0.0, mass=1000.0, mach=0.0, alpha=0.0, q_dyn=0.0, failure=False,
               t=0.0, altitude=None):
    q = IDENTITY_Q if q is None else q
    r = np.array(r, dtype=np.float64)
    v = np.array(v, dtype=np.float64)
    if altitude is None:
        altitude = float(np.linalg.norm(r)) - 6.378137e6
    return _construct(RenderFrame, dict(
        mission_time=t, time=t,
        position_eci=r, velocity_eci=v,
        quaternion=np.array(q, dtype=np.float64),
        omega_body=np.array(omega, dtype=np.float64),
        speed=float(np.linalg.norm(v)), altitude=float(altitude),
        mach=mach, alpha=alpha, dynamic_pressure=q_dyn,
        throttle=throttle, thrust_magnitude=thrust, mass=mass,
        semi_major_axis=float(np.linalg.norm(r)),
        eccentricity=0.0, inclination=0.0,
        apoapsis=float(altitude), periapsis=float(altitude),
        any_structural_failure=failure,
        alpha_blend=1.0, earlier_snap_time=float(t), later_snap_time=float(t),
    ))


def _raises_or_nonfinite(call, extract):
    """Acceptable NaN handling: fail fast, or propagate. Never fabricate a number."""
    try:
        out = call()
    except (ValueError, FloatingPointError):
        return
    val = extract(out)
    assert not math.isfinite(val), (
        f"NaN input was silently converted to the finite command {val!r}"
    )


# ===========================================================================
# 1. Quaternion double cover  (q vs -q)
# ===========================================================================

class TestDoubleCover:

    @pytest.mark.parametrize("q", SAMPLE_QUATS, ids=Q_IDS)
    def test_dcm_identical_for_q_and_minus_q(self, q):
        assert_allclose(T_ENU_to_body(q), T_ENU_to_body(-q), atol=0.0)
        assert_allclose(T_body_to_ENU(q), T_body_to_ENU(-q), atol=0.0)

    @pytest.mark.parametrize("q", SAMPLE_QUATS, ids=Q_IDS)
    def test_euler_display_identical_for_q_and_minus_q(self, q):
        a = np.array(quaternion_to_euler(q))
        b = np.array(quaternion_to_euler(-q))
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
        assert_allclose(a, b, atol=0.0)

    def test_attitude_error_is_sign_invariant(self):
        for a, b in itertools.product(SAMPLE_QUATS, repeat=2):
            e = _q_err(a, b)
            angles, canon = [], []
            for sa, sb in itertools.product((1.0, -1.0), repeat=2):
                eq = _q_err(sa * a, sb * b)
                angles.append(_rot_angle(eq))
                canon.append(_shortest(eq))
                # The error DCM is a physical quantity: R(a)^T R(b)
                assert_allclose(T_body_to_ENU(eq),
                                T_body_to_ENU(a).T @ T_body_to_ENU(b), atol=1e-12)
            assert max(angles) - min(angles) < 1e-12
            assert -1e-15 <= angles[0] <= PI + 1e-12
            if abs(e[0]) > 1e-9:
                for c in canon[1:]:
                    assert_allclose(c, canon[0], atol=1e-12)
                assert canon[0][0] >= 0.0

    def test_error_angle_continuous_through_double_cover(self):
        """Sweep rotation 0 -> 4 pi about a tilted axis: angle is a triangle wave, no jumps."""
        axis = np.array([1.0, 2.0, -0.5])
        axis /= np.linalg.norm(axis)
        step = 0.01
        prev = None
        for k in range(int(4.0 * PI / step) + 1):
            theta = k * step
            ang = _rot_angle(_q_err(IDENTITY_Q, exp_map_q(axis * theta)))
            expected = min(theta % (2 * PI), 2 * PI - theta % (2 * PI))
            assert ang == pytest.approx(expected, abs=1e-9)
            if prev is not None:
                assert abs(ang - prev) <= step * 1.5
            prev = ang

    @pytest.mark.parametrize("axis", [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                                      np.array([0, 0, 1.0]),
                                      np.array([1.0, -2.0, 3.0]) / math.sqrt(14.0)])
    def test_full_turn_is_minus_q_same_attitude(self, axis):
        q = SAMPLE_QUATS[2]
        dq = exp_map_q(axis * 2.0 * PI)
        assert_allclose(dq, [-1.0, 0.0, 0.0, 0.0], atol=1e-12)
        q2 = quaternion_multiply(q, dq)
        assert_allclose(q2, -q, atol=1e-12)
        _same_attitude(q, q2)

    def test_constant_rate_propagation_is_sign_symmetric(self):
        omega = np.array([0.7, -0.4, 0.25])
        dt = 0.01
        qa = SAMPLE_QUATS[3].copy()
        qb = -qa.copy()
        for _ in range(2000):
            d = exp_map_q(omega * dt)
            qa_new = quaternion_multiply(qa, d)
            qb_new = quaternion_multiply(qb, d)
            assert float(np.dot(qa_new, qa)) > 0.0      # no sheet hop, ever
            assert float(np.dot(qb_new, qb)) > 0.0
            assert_allclose(qb_new, -qa_new, atol=1e-12)
            qa, qb = qa_new, qb_new
        assert abs(np.linalg.norm(qa) - 1.0) < 1e-12

    # -- integrator level ---------------------------------------------------

    @staticmethod
    def _free_rotation(state, dt, inertia):
        deriv = build_deriv_fn(np.zeros(3), np.zeros(3), inertia, state.mass,
                               accel_fn=lambda r: np.zeros(3))
        return integrate_state(deriv, state, dt, new_mass=state.mass)

    @pytest.mark.parametrize("q", SAMPLE_QUATS[:8], ids=Q_IDS[:8])
    def test_integrator_q_and_minus_q_equivalent_and_on_own_sheet(self, q):
        inertia = np.diag([120.0, 340.0, 410.0])
        omega = (0.3, 0.5, -0.2)
        sa = make_state(q=q, omega=omega)
        sb = make_state(q=-q, omega=omega)
        for _ in range(200):
            na = self._free_rotation(sa, 0.005, inertia)
            nb = self._free_rotation(sb, 0.005, inertia)
            _same_attitude(na.quaternion, nb.quaternion, atol=1e-10)
            assert_allclose(na.omega_body, nb.omega_body, atol=1e-10)
            # each trajectory stays on its own sheet: no sign flip / jump
            assert float(np.dot(na.quaternion, sa.quaternion)) > 0.0
            assert float(np.dot(nb.quaternion, sb.quaternion)) > 0.0
            sa, sb = na, nb
        assert_allclose(sb.quaternion, -sa.quaternion, atol=1e-9)

    def test_integrator_principal_axis_rate_matches_exp_map(self):
        """Constant principal-axis rate: q_N must equal q_0 (x) exp(w N dt)."""
        inertia = np.diag([120.0, 340.0, 410.0])
        w = np.array([0.4, 0.0, 0.0])
        q0 = SAMPLE_QUATS[1]
        s = make_state(q=q0, omega=w)
        n, dt = 100, 0.01
        for _ in range(n):
            s = self._free_rotation(s, dt, inertia)
        expected = quaternion_multiply(q0, exp_map_q(w * n * dt))
        _same_attitude(s.quaternion, expected, atol=1e-9)
        assert float(np.dot(s.quaternion, expected)) > 0.0
        assert_allclose(s.omega_body, w, atol=1e-12)
        assert_allclose(s.position_eci, R0_ECI + V0_ECI * n * dt, atol=1e-6)
        assert abs(np.linalg.norm(s.quaternion) - 1.0) < 1e-12

    def test_torque_free_angular_momentum_conserved_in_reference_frame(self):
        """
        Direction-sensitive check of the attitude update: with zero torque the
        reference-frame angular momentum R(q) I w is constant. Left- vs
        right-composition or a transposed R breaks this.
        """
        inertia = np.diag([120.0, 340.0, 410.0])
        s = make_state(q=SAMPLE_QUATS[2], omega=(0.3, 0.5, -0.2))
        L0 = T_body_to_ENU(s.quaternion) @ (inertia @ s.omega_body)
        T0 = 0.5 * s.omega_body @ inertia @ s.omega_body
        for _ in range(1000):
            s = self._free_rotation(s, 0.005, inertia)
        L1 = T_body_to_ENU(s.quaternion) @ (inertia @ s.omega_body)
        T1 = 0.5 * s.omega_body @ inertia @ s.omega_body
        assert_allclose(L1, L0, rtol=0, atol=1e-7 * np.linalg.norm(L0))
        assert T1 == pytest.approx(T0, rel=1e-8)

    # -- downstream consumers -----------------------------------------------

    @pytest.mark.parametrize("q", SAMPLE_QUATS[:8], ids=Q_IDS[:8])
    def test_sas_ignores_quaternion_sign(self, q):
        omega = (0.2, -0.3, 0.1)
        cmd = ControlInput(elevator=0.1, aileron=-0.2, rudder=0.05)
        sa, sb = StabilityAugmentationSystem(), StabilityAugmentationSystem()
        for _ in range(20):
            oa, da = sa.step(make_state(q=q, omega=omega), cmd, 0.01)
            ob, db = sb.step(make_state(q=-q, omega=omega), cmd, 0.01)
            assert (oa.elevator, oa.aileron, oa.rudder) == (ob.elevator, ob.aileron, ob.rudder)
            assert da == db

    @pytest.mark.parametrize("q", SAMPLE_QUATS, ids=Q_IDS)
    def test_pfd_display_identical_for_q_and_minus_q(self, q):
        pfd = PrimaryFlightDisplay()
        a = pfd.build(make_frame(q=q))
        b = pfd.build(make_frame(q=-q))
        for attr in ("roll_rad", "pitch_rad", "yaw_rad", "roll_deg", "pitch_deg", "yaw_deg"):
            assert getattr(a, attr) == getattr(b, attr)
        assert [v.label for v in a.navball_vectors] == [v.label for v in b.navball_vectors]
        for va, vb in zip(a.navball_vectors, b.navball_vectors):
            assert_allclose(va.direction_body, vb.direction_body, atol=1e-12)
            assert va.azimuth_rad == pytest.approx(vb.azimuth_rad, abs=1e-12)
            assert va.elevation_rad == pytest.approx(vb.elevation_rad, abs=1e-12)
            assert va.is_visible == vb.is_visible
        assert_allclose(b.quaternion, -a.quaternion, atol=0.0)   # stored as given

    def test_renderer_independent_of_quaternion_sign(self):
        r = VehicleRenderer(default_rocket_config())
        a = r.build(make_frame(q=SAMPLE_QUATS[2], throttle=0.7))
        b = r.build(make_frame(q=-SAMPLE_QUATS[2], throttle=0.7))
        for sa, sb in zip(a.segments, b.segments):
            assert sa.outline_px == sb.outline_px
        assert a.plume.outline_px == b.plume.outline_px


# ===========================================================================
# 2. Frame direction and inverse consistency
# ===========================================================================

class TestFrameConsistency:

    @pytest.mark.parametrize("q", SAMPLE_QUATS, ids=Q_IDS)
    def test_dcm_orthogonal_and_proper(self, q):
        R = T_ENU_to_body(q)
        assert_dcm_orthogonal(R, "T_ENU_to_body")
        assert_dcm_orthogonal(T_body_to_ENU(q), "T_body_to_ENU")
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("q", SAMPLE_QUATS, ids=Q_IDS)
    def test_inverse_is_transpose_and_conjugate(self, q):
        assert_allclose(T_body_to_ENU(q), T_ENU_to_body(q).T, atol=0.0)
        assert_allclose(T_body_to_ENU(q) @ T_ENU_to_body(q), np.eye(3), atol=1e-12)
        assert_allclose(T_body_to_ENU(q), T_ENU_to_body(quaternion_conjugate(q)), atol=1e-12)

    # -- FINDING-1: direction pinned to the documented kinematics ----------

    @pytest.mark.parametrize("euler", SAMPLE_EULERS, ids=[f"e{i}" for i in range(len(SAMPLE_EULERS))])
    def test_body_to_enu_equals_zyx_euler_matrix(self, euler):
        q = euler_to_quaternion(*euler)
        assert_allclose(T_body_to_ENU(q), _R_zyx(*euler), atol=1e-12, err_msg=FINDING_1)
        assert_allclose(T_ENU_to_body(q), _R_zyx(*euler).T, atol=1e-12, err_msg=FINDING_1)

    @pytest.mark.parametrize("q", SAMPLE_QUATS[:10], ids=Q_IDS[:10])
    def test_dcm_composition_follows_right_multiplication_kinematics(self, q):
        """q2 = q (x) exp(phi) is a BODY-frame increment => R_b2e(q2) = R_b2e(q) R_b2e(dq)."""
        for phi in (np.array([0.3, -0.2, 0.5]), np.array([1.1, 0.4, -0.9])):
            dq = exp_map_q(phi)
            q2 = quaternion_multiply(q, dq)
            assert_allclose(T_body_to_ENU(q2), T_body_to_ENU(q) @ T_body_to_ENU(dq),
                            atol=1e-12, err_msg=FINDING_1)

    def test_rate_increment_matches_hat_map(self):
        """(R_b2e(q)^T R_b2e(q'))  ~  I + hat(w) dt  for q' = q (x) exp(w dt)."""
        q, w, dt = SAMPLE_QUATS[2], np.array([0.4, -0.7, 0.2]), 1e-6
        q2 = quaternion_multiply(q, exp_map_q(w * dt))
        M = T_body_to_ENU(q).T @ T_body_to_ENU(q2)
        assert_allclose((M - np.eye(3)) / dt, hat_map(w), atol=1e-4, err_msg=FINDING_1)

    def test_north_vector_seen_by_vehicle_yawed_plus_90(self):
        q = euler_to_quaternion(0.0, 0.0, PI / 2)       # body +X points along reference +Y
        assert_allclose(T_body_to_ENU(q) @ [1, 0, 0], [0, 1, 0], atol=1e-12, err_msg=FINDING_1)
        assert_allclose(T_ENU_to_body(q) @ [0, 1, 0], [1, 0, 0], atol=1e-12, err_msg=FINDING_1)
        assert_allclose(T_ENU_to_body(q) @ [1, 0, 0], [0, -1, 0], atol=1e-12, err_msg=FINDING_1)

    def test_pitched_vehicle_forward_axis(self):
        q = euler_to_quaternion(0.0, PI / 6, 0.0)
        expected = [math.cos(PI / 6), 0.0, -math.sin(PI / 6)]
        assert_allclose(T_body_to_ENU(q) @ [1, 0, 0], expected, atol=1e-12, err_msg=FINDING_1)

    def test_xi_matrix_consistent_with_quaternion_product(self):
        w = np.array([0.3, -0.8, 0.5])
        for q in SAMPLE_QUATS:
            assert_allclose(xi_matrix(q) @ w, quaternion_multiply(q, np.r_[0.0, w]), atol=1e-14)

    def test_hat_map(self):
        a, b = np.array([1.0, -2.0, 3.0]), np.array([0.5, 4.0, -1.0])
        assert_allclose(hat_map(a) @ b, np.cross(a, b), atol=1e-14)
        assert_allclose(hat_map(a), -hat_map(a).T, atol=0.0)
        with pytest.raises(ValueError):
            hat_map(np.zeros(4))

    # -- ECI / ECEF / ENU concrete mappings ----------------------------------

    def test_eci_to_ecef_concrete_mapping(self):
        T = T_ECI_to_ECEF(1.0, omega=PI / 2)            # frame turned +90 deg about Z
        assert_allclose(T @ [1, 0, 0], [0, -1, 0], atol=1e-12)
        assert_allclose(T @ [0, 1, 0], [1, 0, 0], atol=1e-12)
        assert_allclose(T @ [0, 0, 1], [0, 0, 1], atol=1e-12)
        assert_allclose(T_ECEF_to_ECI(1.0, omega=PI / 2), T.T, atol=0.0)
        assert_allclose(T_ECI_to_ECEF(0.0), np.eye(3), atol=0.0)

    def test_ecef_to_enu_concrete_mapping(self):
        T = T_ECEF_to_ENU(0.0, 0.0)                     # lon 0, lat 0
        assert_allclose(T @ [1, 0, 0], [0, 0, 1], atol=1e-12)   # radial -> Up
        assert_allclose(T @ [0, 1, 0], [1, 0, 0], atol=1e-12)   # +Y_ecef -> East
        assert_allclose(T @ [0, 0, 1], [0, 1, 0], atol=1e-12)   # pole -> North
        Tp = T_ECEF_to_ENU(0.7, PI / 2)                          # north pole
        assert_allclose(Tp @ [0, 0, 1], [0, 0, 1], atol=1e-12)

    @pytest.mark.parametrize("lon,lat", [(0.0, 0.0), (1.0, 0.5), (-2.5, -1.2), (PI / 3, PI / 6)])
    def test_ecef_to_enu_is_right_handed_and_inverse_is_transpose(self, lon, lat):
        T = T_ECEF_to_ENU(lon, lat)
        assert_dcm_orthogonal(T, "T_ECEF_to_ENU")
        east, north, up = T[0], T[1], T[2]
        assert_allclose(np.cross(east, north), up, atol=1e-12)
        assert_allclose(up, [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
                        atol=1e-12)
        assert_allclose(T_ENU_to_ECEF(lon, lat), T.T, atol=0.0)

    def test_composed_eci_to_body_order_and_inverse(self):
        q, lon, lat, t = SAMPLE_QUATS[2], 0.4, 0.9, 123.0
        T = T_ECI_to_body(q, lon, lat, t)
        forward = T_ENU_to_body(q) @ T_ECEF_to_ENU(lon, lat) @ T_ECI_to_ECEF(t)
        reversed_ = T_ECI_to_ECEF(t) @ T_ECEF_to_ENU(lon, lat) @ T_ENU_to_body(q)
        assert_allclose(T, forward, atol=1e-14)
        assert not np.allclose(T, reversed_, atol=1e-6)
        assert_allclose(T_body_to_ECI(q, lon, lat, t) @ T, np.eye(3), atol=1e-12)
        assert_dcm_orthogonal(T, "T_ECI_to_body")

    def test_eci_to_body_identity_attitude_at_epoch(self):
        T = T_ECI_to_body(IDENTITY_Q, 0.0, 0.0, 0.0)
        assert_allclose(T @ [6.4e6, 0, 0], [0, 0, 6.4e6], atol=1e-6)     # radial -> Up


# ===========================================================================
# 3. Boundary Euler conversion
# ===========================================================================

BOUNDARY_ANGLES = [0.0, 1e-12, -1e-12, 1e-6, PI / 2 - 1e-9, PI / 2, -PI / 2,
                   PI / 2 + 1e-9, PI - 1e-12, PI, -PI, 2 * PI, 10 * PI]


class TestEulerBoundaries:

    def test_euler_to_quaternion_unit_and_finite_everywhere(self):
        for r, p, y in itertools.product(BOUNDARY_ANGLES, repeat=3):
            q = euler_to_quaternion(r, p, y)
            assert q.shape == (4,) and np.all(np.isfinite(q))
            assert abs(np.linalg.norm(q) - 1.0) < 1e-12

    def test_quaternion_to_euler_finite_and_in_range_everywhere(self):
        for r, p, y in itertools.product(BOUNDARY_ANGLES, repeat=3):
            roll, pitch, yaw = quaternion_to_euler(euler_to_quaternion(r, p, y))
            assert all(math.isfinite(x) for x in (roll, pitch, yaw)), (r, p, y)
            assert -PI / 2 - 1e-12 <= pitch <= PI / 2 + 1e-12
            assert -PI - 1e-12 <= roll <= PI + 1e-12
            assert -PI - 1e-12 <= yaw <= PI + 1e-12

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    @pytest.mark.parametrize("roll,yaw", [(0.0, 0.0), (0.7, -0.4), (PI, PI / 3), (-2.0, 3.0)])
    def test_exact_gimbal_lock_is_finite_and_pitch_saturates(self, sign, roll, yaw):
        q = euler_to_quaternion(roll, sign * PI / 2, yaw)
        e = quaternion_to_euler(q)
        assert all(math.isfinite(x) for x in e)
        assert e[1] == pytest.approx(sign * PI / 2, abs=1e-7)

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    @pytest.mark.parametrize("offset", [1e-6, 1e-5, 1e-3])
    def test_near_lock_round_trip_preserves_attitude(self, sign, offset):
        for roll, yaw in [(0.3, -0.2), (-2.4, 1.1), (3.0, 3.0)]:
            q = euler_to_quaternion(roll, sign * (PI / 2 - offset), yaw)
            e = quaternion_to_euler(q)
            assert_allclose(_R_zyx(*e), T_body_to_ENU(q), atol=1e-7)

    @pytest.mark.parametrize("euler", SAMPLE_EULERS, ids=[f"e{i}" for i in range(len(SAMPLE_EULERS))])
    def test_non_singular_round_trip(self, euler):
        e = quaternion_to_euler(euler_to_quaternion(*euler))
        for got, want in zip(e, euler):
            assert abs(_wrap(got - want)) < 1e-9
        assert_allclose(_R_zyx(*e), _R_zyx(*euler), atol=1e-9)

    def test_random_quaternions_round_trip_to_same_dcm(self):
        n = 0
        for q in _random_quats(200, seed=7):
            if abs(2.0 * (q[0] * q[2] - q[3] * q[1])) > 1.0 - 1e-6:
                continue                     # skip numerically singular samples
            assert_allclose(_R_zyx(*quaternion_to_euler(q)), T_body_to_ENU(q), atol=1e-8)
            n += 1
        assert n > 150

    def test_small_angles_are_linear(self):
        for eps in (1e-12, 1e-9, 1e-6):
            e = quaternion_to_euler(euler_to_quaternion(eps, -2 * eps, 3 * eps))
            assert_allclose(e, [eps, -2 * eps, 3 * eps], rtol=1e-6, atol=1e-15)

    def test_degenerate_inputs_do_not_crash(self):
        for q in (
            np.zeros(4),                                          # zero quaternion
            SAMPLE_QUATS[2] * (1.0 + 1e-9),                       # slightly non-unit
            SAMPLE_QUATS[2] * 1.01,
            euler_to_quaternion(0.1, PI / 2, 0.2) * 1.01,         # clamp must engage
            SAMPLE_QUATS[2].astype(np.float32),
        ):
            e = quaternion_to_euler(q)
            assert all(math.isfinite(x) for x in e), q
            assert -PI / 2 - 1e-12 <= e[1] <= PI / 2 + 1e-12

    def test_exp_map_boundaries(self):
        assert_allclose(exp_map_q(np.zeros(3)), IDENTITY_Q, atol=0.0)
        for ang in (1e-12, 1e-9, 1e-6, EXP_MAP_SMALL_ANGLE, EXP_MAP_SMALL_ANGLE * 1.0001,
                    0.1, 1.0, PI, 2 * PI, 10.0):
            dq = exp_map_q(np.array([0.0, ang, 0.0]))
            assert abs(np.linalg.norm(dq) - 1.0) < 1e-13
        lo = exp_map_q(np.array([1.0, 0, 0]) * EXP_MAP_SMALL_ANGLE * (1 - 1e-6))
        hi = exp_map_q(np.array([1.0, 0, 0]) * EXP_MAP_SMALL_ANGLE * (1 + 1e-6))
        assert_allclose(lo, hi, atol=1e-10)       # no jump across the Taylor/closed-form switch
        with pytest.raises(ValueError):
            exp_map_q(np.zeros(4))

    def test_pfd_survives_every_boundary_attitude(self):
        pfd = PrimaryFlightDisplay()
        for r, p, y in itertools.product((0.0, 1e-9, PI, -PI), (0.0, PI / 2, -PI / 2, PI / 2 - 1e-9), (0.0, PI)):
            s = pfd.build(make_frame(q=euler_to_quaternion(r, p, y)))
            for attr in ("roll_deg", "pitch_deg", "yaw_deg", "roll_rad", "pitch_rad", "yaw_rad"):
                assert math.isfinite(getattr(s, attr)), (attr, r, p, y)
            for v in s.navball_vectors:
                assert math.isfinite(v.azimuth_rad) and math.isfinite(v.elevation_rad)
                assert np.all(np.isfinite(v.direction_body))


# ===========================================================================
# 4. Guidance, PFD, render integration
# ===========================================================================

class TestNineDimensionalStateConvention:

    @pytest.mark.parametrize("mod", [sas_mod, controller_mod, pfd_mod, vr_mod], ids=lambda m: m.__name__)
    def test_no_stale_13d_state_slices(self, mod):
        """No y[6:10] (old quaternion) or y[10:13] (old omega) assumptions in target modules."""
        stale = [re.compile(r"\[\s*6\s*:\s*10\s*\]"), re.compile(r"\[\s*10\s*:\s*13\s*\]")]
        src = Path(inspect.getsourcefile(mod)).read_text(encoding="utf-8").splitlines()
        hits = [f"{mod.__name__}:{i}: {line.strip()}"
                for i, line in enumerate(src, 1) for rx in stale if rx.search(line)]
        assert not hits, "\n".join(hits)

    def test_vehicle_state_exposes_attitude_and_rates_as_expected(self):
        s = make_state(q=SAMPLE_QUATS[2], omega=(0.1, 0.2, 0.3))
        assert np.asarray(s.quaternion).shape == (4,)
        assert np.asarray(s.omega_body).shape == (3,)
        assert_allclose(s.omega_body, [0.1, 0.2, 0.3], atol=0.0)


class TestSAS:

    def test_default_config(self):
        cfg = SASConfig()
        assert cfg.roll == SASAxisConfig() and cfg.pitch == SASAxisConfig() and cfg.yaw == SASAxisConfig()
        assert cfg.enabled is True

    def test_validation(self):
        for kw in ({"kp": -1.0}, {"ki": -1e-9}, {"kd": -0.1}, {"max_authority": 1.5},
                   {"max_authority": -0.1}, {"integrator_limit": 0.0}):
            with pytest.raises(ValueError):
                SASAxisConfig(**kw)
        with pytest.raises(TypeError):
            SASConfig(roll="x")
        with pytest.raises(TypeError):
            StabilityAugmentationSystem(config=object())

    def test_argument_validation(self):
        sas, s, c = StabilityAugmentationSystem(), make_state(), ControlInput()
        with pytest.raises(TypeError):
            sas.step("state", c, 0.01)
        with pytest.raises(TypeError):
            sas.step(s, "cmd", 0.01)
        for dt in (0.0, -0.01):
            with pytest.raises(ValueError):
                sas.step(s, c, dt)
        with pytest.raises(ValueError):
            sas.step(s, c, 0.01, target_rates=np.zeros(4))

    def test_zero_rates_zero_stick_is_identity(self):
        out, diag = StabilityAugmentationSystem().step(make_state(), ControlInput(throttle=0.6, staging=True), 0.01)
        assert (out.elevator, out.aileron, out.rudder) == (0.0, 0.0, 0.0)
        assert out.throttle == 0.6 and out.staging is True
        assert diag.sas_active is False
        assert isinstance(diag, SASDiagnostic)

    def test_disabled_returns_pilot_command_untouched(self):
        sas = StabilityAugmentationSystem(SASConfig(enabled=False))
        cmd = ControlInput(elevator=0.2)
        out, diag = sas.step(make_state(omega=(5.0, 5.0, 5.0)), cmd, 0.01)
        assert out is cmd and diag.sas_active is False
        assert sas.enabled is False

    @pytest.mark.parametrize("axis", [0, 1, 2])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_correction_opposes_measured_rate(self, axis, sign):
        omega = np.zeros(3)
        omega[axis] = sign * 0.2
        out, diag = StabilityAugmentationSystem().step(make_state(omega=omega), ControlInput(), 0.01)
        corr = (diag.roll_correction, diag.pitch_correction, diag.yaw_correction)
        cmd = (out.aileron, out.elevator, out.rudder)
        assert corr[axis] * sign < 0.0
        assert cmd[axis] * sign < 0.0
        for other in set(range(3)) - {axis}:
            assert corr[other] == 0.0 and cmd[other] == 0.0
        assert diag.sas_active is True

    def test_washout_full_stick_overrides_sas_and_neutral_is_full_authority(self):
        omega = (0.5, 0.5, 0.5)
        sas = StabilityAugmentationSystem()
        out, diag = sas.step(make_state(omega=omega), ControlInput(aileron=1.0, elevator=-1.0, rudder=1.0), 0.01)
        assert (out.aileron, out.elevator, out.rudder) == (1.0, -1.0, 1.0)
        sas.reset()
        out, diag = sas.step(make_state(omega=omega), ControlInput(), 0.01)
        assert out.aileron == pytest.approx(diag.roll_correction, abs=1e-15)

    def test_authority_limit_and_output_clamp(self):
        cfg = SASConfig(roll=SASAxisConfig(kp=100.0, max_authority=0.3))
        out, diag = StabilityAugmentationSystem(cfg).step(
            make_state(omega=(1e6, 0.0, 0.0)), ControlInput(aileron=0.9), 0.01)
        assert abs(diag.roll_correction) <= 0.3 + 1e-12
        assert -1.0 <= out.aileron <= 1.0

    def test_integrator_anti_windup(self):
        cfg = SASConfig(roll=SASAxisConfig(kp=0.0, ki=1.0, kd=0.0, max_authority=1.0, integrator_limit=0.5))
        sas = StabilityAugmentationSystem(cfg)
        s = make_state(omega=(-1.0, 0.0, 0.0))          # constant error +1 rad/s
        diag = None
        for _ in range(2000):
            _, diag = sas.step(s, ControlInput(), 0.01)
        assert diag.roll_correction == pytest.approx(0.5, abs=1e-12)

    def test_reset_restores_fresh_behaviour_and_determinism(self):
        seq = [(0.1, -0.2, 0.05), (0.3, 0.1, -0.1), (-0.2, 0.0, 0.2)] * 10
        a, b = StabilityAugmentationSystem(), StabilityAugmentationSystem()
        outs_a = [a.step(make_state(omega=w), ControlInput(), 0.01) for w in seq]
        outs_b = [b.step(make_state(omega=w), ControlInput(), 0.01) for w in seq]
        assert [(o.aileron, o.elevator, o.rudder) for o, _ in outs_a] == \
               [(o.aileron, o.elevator, o.rudder) for o, _ in outs_b]
        a.reset()
        fresh = StabilityAugmentationSystem()
        w = seq[0]
        assert a.step(make_state(omega=w), ControlInput(), 0.01)[1] == \
               fresh.step(make_state(omega=w), ControlInput(), 0.01)[1]

    def test_target_rates_are_tracked_not_zeroed(self):
        sas = StabilityAugmentationSystem()
        _, diag = sas.step(make_state(omega=(0.0, 0.0, 0.0)), ControlInput(), 0.01,
                           target_rates=np.array([0.2, 0.0, 0.0]))
        assert diag.roll_rate_error == pytest.approx(0.2)
        assert diag.roll_correction > 0.0

    def test_extreme_rates_stay_finite_and_bounded(self):
        out, diag = StabilityAugmentationSystem().step(
            make_state(omega=(1e9, -1e9, 1e9)), ControlInput(), 0.01)
        for v in (out.aileron, out.elevator, out.rudder):
            assert math.isfinite(v) and -1.0 <= v <= 1.0

    def test_nan_pilot_command_is_not_converted_to_full_deflection(self):
        """FINDING-2: max(-1, min(1, nan)) == 1.0 in Python (see sas._blend)."""
        _raises_or_nonfinite(
            lambda: StabilityAugmentationSystem().step(make_state(), ControlInput(elevator=float("nan")), 0.01)[0],
            lambda out: out.elevator)


class TestController:

    def test_config_validation(self):
        for kw in ({"throttle_min": 0.6, "throttle_max": 0.4}, {"throttle_min": -0.1},
                   {"throttle_max": 1.1}, {"max_gimbal_pitch_rad": -1.0},
                   {"max_gimbal_yaw_rad": -1.0}, {"elevator_gain": 0.0},
                   {"aileron_gain": 1.5}, {"rudder_gain": -0.2}):
            with pytest.raises(ValueError):
                ControllerConfig(**kw)

    def test_argument_validation(self):
        c = VehicleController()
        with pytest.raises(TypeError):
            c.step("cmd", 0.01)
        for dt in (0.0, -1.0):
            with pytest.raises(ValueError):
                c.step(ControlInput(), dt)
        with pytest.raises(TypeError):
            VehicleController(config=object())
        with pytest.raises(TypeError):
            VehicleController(actuator=object())

    def test_throttle_clamp_gimbal_scaling_and_staging(self):
        c = VehicleController(ControllerConfig(throttle_min=0.2, throttle_max=0.9))
        out = c.step(ControlInput(throttle=5.0, gimbal_pitch=1.0, gimbal_yaw=-1.0, staging=True), 0.01)
        assert isinstance(out, ControllerOutput)
        assert out.throttle == 0.9
        assert out.gimbal_pitch_rad == pytest.approx(math.radians(5.0))
        assert out.gimbal_yaw_rad == pytest.approx(-math.radians(5.0))
        assert out.staging is True
        assert c.step(ControlInput(throttle=-3.0), 0.01).throttle == 0.2
        big = c.step(ControlInput(gimbal_pitch=40.0, gimbal_yaw=-40.0), 0.01)
        assert abs(big.gimbal_pitch_rad) <= math.radians(5.0) + 1e-15
        assert abs(big.gimbal_yaw_rad) <= math.radians(5.0) + 1e-15

    def test_surface_commands_drive_actuator_with_correct_sign_and_finite_output(self):
        up, down = VehicleController(), VehicleController()
        for _ in range(100):
            o_up = up.step(ControlInput(elevator=1.0, aileron=1.0, rudder=1.0), 0.01)
            o_dn = down.step(ControlInput(elevator=-1.0, aileron=-1.0, rudder=-1.0), 0.01)
        assert isinstance(o_up.deflections, ControlDeflections)
        for name in ("elevator", "aileron", "rudder"):
            hi, lo = getattr(o_up.deflections, name), getattr(o_dn.deflections, name)
            assert math.isfinite(hi) and math.isfinite(lo)
            assert hi > 0.0 > lo, name

    def test_gain_reduces_authority(self):
        full = VehicleController()
        half = VehicleController(ControllerConfig(elevator_gain=0.5))
        for _ in range(200):
            a = full.step(ControlInput(elevator=1.0), 0.01)
            b = half.step(ControlInput(elevator=1.0), 0.01)
        assert abs(b.deflections.elevator) < abs(a.deflections.elevator)

    def test_reset_returns_actuator_to_neutral(self):
        c, fresh = VehicleController(), VehicleController()
        for _ in range(100):
            c.step(ControlInput(elevator=1.0, aileron=-1.0, rudder=1.0), 0.01)
        c.reset()
        a = c.step(ControlInput(), 0.01).deflections
        b = fresh.step(ControlInput(), 0.01).deflections
        for name in ("elevator", "aileron", "rudder"):
            assert getattr(a, name) == getattr(b, name)

    def test_nan_throttle_is_not_converted_to_full_throttle(self):
        """FINDING-2: max(lo, min(hi, nan)) == hi in Python (controller.step throttle clamp)."""
        _raises_or_nonfinite(
            lambda: VehicleController().step(ControlInput(throttle=float("nan")), 0.01),
            lambda out: out.throttle)

    def test_nan_surface_command_is_not_converted_to_full_deflection(self):
        """FINDING-2 (surface clamp). Fail-fast or NaN-propagation both acceptable."""
        def run():
            return VehicleController().step(ControlInput(elevator=float("nan")), 0.01)
        _raises_or_nonfinite(run, lambda out: out.deflections.elevator)

    def test_sas_to_controller_chain_smoke_and_determinism(self):
        def run():
            sas, ctl = StabilityAugmentationSystem(), VehicleController()
            trace = []
            for k in range(200):
                s = make_state(q=SAMPLE_QUATS[2], omega=(0.3 * math.sin(0.1 * k), 0.1, -0.05))
                aug, _ = sas.step(s, ControlInput(throttle=0.8, elevator=0.1), 0.01)
                assert isinstance(aug, ControlInput)
                out = ctl.step(aug, 0.01)
                d = out.deflections
                trace.append((out.throttle, d.elevator, d.aileron, d.rudder))
                assert all(math.isfinite(x) for x in trace[-1])
            return trace
        assert run() == run()


class TestPFD:

    def test_build_returns_complete_finite_state(self):
        frame = make_frame(q=SAMPLE_QUATS[2], throttle=0.8, thrust=2.0e4, mass=1000.0,
                           mach=2.0, alpha=0.05, q_dyn=1.0e4, t=12.5)
        s = PrimaryFlightDisplay(target_altitude_m=2.0e5).build(frame)
        assert isinstance(s, PFDState)
        for attr in ("mission_time", "roll_rad", "pitch_rad", "yaw_rad", "roll_deg", "pitch_deg",
                     "yaw_deg", "alpha_rad", "beta_rad", "g_load", "dynamic_pressure_pa",
                     "throttle", "thrust_n", "mass_kg"):
            assert math.isfinite(getattr(s, attr)), attr
        assert s.roll_deg == pytest.approx(math.degrees(s.roll_rad))
        assert s.quaternion.shape == (4,) and s.quaternion is not frame.quaternion
        assert s.altitude_tape.target_altitude_m == 2.0e5
        assert s.altitude_tape.altitude_rate_m_s == s.speed_tape.vertical_speed_m_s
        assert_allclose(s.quaternion, frame.quaternion, atol=0.0)

    def test_type_validation_and_target_altitude_property(self):
        pfd = PrimaryFlightDisplay()
        with pytest.raises(TypeError):
            pfd.build("frame")
        pfd.target_altitude_m = 123.0
        assert pfd.target_altitude_m == 123.0
        pfd.target_altitude_m = None
        assert pfd.target_altitude_m is None

    def test_navball_vector_set_and_antipodal_pairs(self):
        s = PrimaryFlightDisplay().build(make_frame(q=SAMPLE_QUATS[2]))
        by = {v.label: v for v in s.navball_vectors}
        assert set(by) == {"PRO", "RET", "NRM", "ANM", "RAD", "ARD"}
        for a, b in (("PRO", "RET"), ("NRM", "ANM"), ("RAD", "ARD")):
            assert_allclose(by[a].direction_body, -by[b].direction_body, atol=1e-12)
        for v in by.values():
            assert np.linalg.norm(v.direction_body) == pytest.approx(1.0, abs=1e-12)
            assert v.is_visible == (v.direction_body[0] > 0.0)

    def test_identity_attitude_maps_reference_axes_to_themselves(self):
        s = PrimaryFlightDisplay().build(make_frame(q=IDENTITY_Q))
        by = {v.label: v for v in s.navball_vectors}
        assert_allclose(by["PRO"].direction_body, [0, 1, 0], atol=1e-12)    # v along +Y
        assert_allclose(by["RAD"].direction_body, [1, 0, 0], atol=1e-12)    # r along +X
        assert_allclose(by["NRM"].direction_body, [0, 0, 1], atol=1e-12)    # r x v along +Z

    def test_prograde_marker_in_yawed_vehicle_body_frame(self):
        """
        FINDING-1 consumer: vehicle yawed +90 deg (body +X -> reference +Y); a
        velocity along reference +X must appear on body -Y.
        """
        q = euler_to_quaternion(0.0, 0.0, PI / 2)
        s = PrimaryFlightDisplay().build(make_frame(q=q, v=[7000.0, 0.0, 0.0]))
        pro = {v.label: v for v in s.navball_vectors}["PRO"]
        assert_allclose(pro.direction_body, [0, -1, 0], atol=1e-12, err_msg=FINDING_1)

    def test_zero_velocity_leaves_only_radial_markers(self):
        s = PrimaryFlightDisplay().build(make_frame(v=[0.0, 0.0, 0.0]))
        assert {v.label for v in s.navball_vectors} == {"RAD", "ARD"}
        assert s.speed_tape.vertical_speed_m_s == 0.0

    def test_vertical_speed_is_radial_component(self):
        s = PrimaryFlightDisplay().build(make_frame(v=[120.0, 7000.0, 0.0]))
        assert s.speed_tape.vertical_speed_m_s == pytest.approx(120.0)

    def test_navball_angles_finite_on_axes(self):
        for d in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]):
            az, el, vis = _navball_angles(np.array(d, dtype=np.float64))
            assert math.isfinite(az) and math.isfinite(el)
            assert vis == (d[0] > 0)
        _, el, _ = _navball_angles(np.array([1.0 + 1e-12, 0.0, 0.0]))   # asin clamp
        assert math.isfinite(el)

    @pytest.mark.xfail(strict=True, reason=(
        "FINDING-5: pfd.build uses g_load = T/(m g0) + 1. Thrust-only proper "
        "acceleration in vacuum is T/(m g0); the +1 is a ground-support artefact "
        "(and a coasting vehicle reads 1 g instead of 0). Remove this marker once fixed."))
    def test_g_load_is_proper_acceleration_in_vacuum_burn(self):
        frame = make_frame(throttle=1.0, thrust=2.0 * 1000.0 * STD_GRAVITY, mass=1000.0,
                           altitude=2.0e5, q_dyn=0.0)
        s = PrimaryFlightDisplay().build(frame)
        assert s.g_load == pytest.approx(2.0, abs=1e-9)


class TestVehicleRender:

    @staticmethod
    def _scene(**frame_kw):
        return VehicleRenderer(default_rocket_config()).build(make_frame(**frame_kw))

    def test_config_validation(self):
        seg = VehicleSegmentConfig("s", "cylinder", 1.0, 0.0, 1.0, 1.0, (1, 2, 3))
        for bad in (dict(segments=[]), dict(segments=[seg], camera_distance_m=0.0),
                    dict(segments=[seg], plume_max_length_m=-1.0), dict(segments=["x"])):
            with pytest.raises((ValueError, TypeError)):
                VehicleRenderConfig(**bad)
        for kw in (dict(segment_id=" "), dict(shape="torus"), dict(radius_start=-1.0),
                   dict(radius_end=-1.0), dict(n_sides=2), dict(color=(256, 0, 0))):
            args = dict(segment_id="s", shape="cylinder", x_start=1.0, x_end=0.0,
                        radius_start=1.0, radius_end=1.0, color=(1, 2, 3))
            args.update(kw)
            with pytest.raises(ValueError):
                VehicleSegmentConfig(**args)
        with pytest.raises(TypeError):
            VehicleRenderer("cfg")
        with pytest.raises(ValueError):
            VehicleRenderer(default_rocket_config(), screen_width=0)
        with pytest.raises(TypeError):
            VehicleRenderer(default_rocket_config()).build("frame")

    def test_scene_structure_and_finite_geometry(self):
        sc = self._scene(throttle=0.5, q=SAMPLE_QUATS[2])
        assert isinstance(sc, VehicleScene)
        assert len(sc.segments) == 5
        assert sc.visible_segments, "no segment projected on screen"
        for seg in sc.segments:
            for x, y in seg.outline_px:
                assert math.isfinite(x) and math.isfinite(y)
        assert {a.label for a in sc.reference_axes} <= {"+X", "+Y", "+Z"}
        assert sc.failed_segments == [] and sc.any_structural_failure is False

    def test_camera_position_distance(self):
        cfg = default_rocket_config()
        sc = VehicleRenderer(cfg).build(make_frame())
        assert np.linalg.norm(sc.camera_pos_body) == pytest.approx(cfg.camera_distance_m, rel=1e-12)

    def test_camera_basis_is_orthonormal(self):
        for az, el in ((0.0, 0.0), (0.5, 0.4), (-2.0, 1.0), (3.0, -0.7)):
            B = _body_camera_basis(az, el)
            assert_allclose(B.T @ B, np.eye(3), atol=1e-12)

    def test_camera_looks_at_body_origin(self):
        """
        FINDING-3: camera position is [d ce ca, d se, -d ce sa] but the basis
        forward is [-ca ce, -sa ce, -se]; they are not antiparallel, so the
        body origin is not on the optical axis.
        """
        cfg = default_rocket_config()
        sc = VehicleRenderer(cfg).build(make_frame())
        cam = sc.camera_pos_body
        fwd = _body_camera_basis(cfg.camera_azimuth_rad, cfg.camera_elevation_rad)[:, 2]
        to_origin = -cam / np.linalg.norm(cam)
        assert float(np.dot(fwd, to_origin)) == pytest.approx(1.0, abs=1e-9)

    def test_body_origin_projects_to_screen_centre(self):
        """FINDING-3 consumer: origin must map to (width/2, height/2) when on-axis."""
        cfg = default_rocket_config()
        sc = VehicleRenderer(cfg, 1280, 720).build(make_frame())
        basis = _body_camera_basis(cfg.camera_azimuth_rad, cfg.camera_elevation_rad)
        px = _project_body(np.zeros(3), sc.camera_pos_body, basis,
                           cfg.camera_distance_m * 0.8, 640.0, 360.0, 1.0)
        assert px is not None
        assert px == pytest.approx((640.0, 360.0), abs=1e-6)

    def test_plume_inactive_at_zero_throttle(self):
        sc = self._scene(throttle=0.0)
        assert sc.plume.active is False and sc.plume.length_m == 0.0
        assert sc.plume.outline_px == [] and sc.plume.core_px == []
        assert sc.throttle == 0.0

    def test_plume_length_scales_with_throttle_and_mach(self):
        cfg = default_rocket_config()
        lengths = [self._scene(throttle=t).plume.length_m for t in (0.25, 0.5, 1.0)]
        assert lengths[0] < lengths[1] < lengths[2]
        assert lengths[2] == pytest.approx(cfg.plume_max_length_m)
        assert self._scene(throttle=1.0, mach=1000.0).plume.length_m == pytest.approx(
            0.1 * cfg.plume_max_length_m)
        assert self._scene(throttle=1.0, mach=-5.0).plume.length_m == pytest.approx(cfg.plume_max_length_m)
        sc = self._scene(throttle=1.0)
        assert sc.plume.active and sc.plume.outline_px and sc.plume.core_px
        assert_allclose(sc.plume.nozzle_pos_body, [0.0, 0.0, 0.0], atol=0.0)

    def test_failed_segments_flagged_and_recoloured(self):
        cfg = dataclasses.replace(default_rocket_config(), failed_joint_ids=frozenset({"first_stage_body"}))
        sc = VehicleRenderer(cfg).build(make_frame())
        assert sc.any_structural_failure is True
        assert [s.segment_id for s in sc.failed_segments] == ["first_stage_body"]
        seg_cfg = next(s for s in cfg.segments if s.segment_id == "first_stage_body")
        assert sc.failed_segments[0].color == seg_cfg.failure_color

    def test_reference_axes_can_be_disabled(self):
        cfg = dataclasses.replace(default_rocket_config(), show_reference_axes=False)
        assert VehicleRenderer(cfg).build(make_frame()).reference_axes == []

    def test_render_time_and_throttle_come_from_frame(self):
        sc = self._scene(t=42.0, throttle=0.3)
        assert sc.render_time == 42.0 and sc.throttle == pytest.approx(0.3)