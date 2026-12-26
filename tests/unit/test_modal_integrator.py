"""
v3.0.0 milestone 2 2 — modal coordinates in VehicleState + synchronous modal RK4.

Covers
  1. backward compatibility with the rigid-body (13-element / 9D-ODE) API
  2. modal VehicleState init / slicing / "mutation" / pack-unpack for M = 0..3
  3. undamped free vibration (ζ = 0, Q = 0): energy + frequency
  4. damped free vibration (0 < ζ < 1, Q = 0): exponential decay rate, ω_d, monotone energy
  plus: RK4 order, Q hook (stage times / static deflection / M_i scaling), ModalParams
  validation, ModeSchedule hookup.

Quantitative checks are tied to closed forms:
  * ζ = 0 is a *linear* system, so RK4 maps u = η + iη̇/ω by the stability polynomial
    R(z) = 1 + z + z²/2 + z³/6 + z⁴/24 at z = −iωΔt. E_N/E_0 = |R|^{2N} EXACTLY (to round-off);
    that is a much sharper check than "drift < 1e-6", and it also proves RK4 order.
  * ζ > 0: η = e^{−ζωt}(a cos ω_d t + b sin ω_d t); A² ≡ η² + ((η̇+ζωη)/ω_d)² = A₀² e^{−2ζωt}.
"""
import numpy as np
import pytest

from nova.core.state_vector import VehicleState, make_state, identity_state
from nova.frames.transforms import exp_map_q
from nova.physics.integrator import (
    ModalParams,
    build_deriv_fn,
    integrate_state,
    modal_energy,
    propagate,
)

TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rigid_deriv(mass=1000.0, inertia=None):
    I = np.diag([800.0, 2400.0, 2600.0]) if inertia is None else inertia
    return build_deriv_fn(np.zeros(3), np.zeros(3), I, mass)


def _state(eta=None, eta_dot=None, omega_body=(0.05, 0.1, -0.05)):
    return make_state(
        position_eci=[6.478e6, 0.0, 0.0],
        velocity_eci=[0.0, 7.8e3, 0.0],
        quaternion=[1.0, 0.0, 0.0, 0.0],
        omega_body=list(omega_body),
        mass=1000.0,
        eta=eta,
        eta_dot=eta_dot,
    )


def _run(state, modal, dt, n_steps, deriv=None):
    deriv = _rigid_deriv() if deriv is None else deriv
    traj = [state]
    for _ in range(n_steps):
        state = integrate_state(deriv, state, dt, modal=modal)
        traj.append(state)
    return traj


def _hist(traj):
    t = np.array([s.time for s in traj])
    eta = np.array([s.eta for s in traj])
    eta_dot = np.array([s.eta_dot for s in traj])
    return t, eta, eta_dot


def _rk4_factor(x):
    """RK4 stability polynomial at z = −i·x  (x = ω·Δt)."""
    z = -1j * x
    return 1.0 + z + z ** 2 / 2.0 + z ** 3 / 6.0 + z ** 4 / 24.0


def _period_from_upcrossings(t, x):
    """Mean spacing of linearly-interpolated negative→positive zero crossings."""
    neg = np.signbit(x)
    i = np.where(neg[:-1] & ~neg[1:])[0]
    tc = t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])
    return float(np.diff(tc).mean()), int(tc.size)


def _exact_damped(t, w, zeta, x0, v0):
    wd = w * np.sqrt(1.0 - zeta ** 2)
    a, b = x0, (v0 + zeta * w * x0) / wd
    return np.exp(-zeta * w * t) * (a * np.cos(wd * t) + b * np.sin(wd * t))


def _exact_damped_velocity(t, w, zeta, x0, v0):
    wd = w * np.sqrt(1.0 - zeta ** 2)
    a, b = x0, (v0 + zeta * w * x0) / wd
    c, sn = np.cos(wd * t), np.sin(wd * t)
    return np.exp(-zeta * w * t) * ((-zeta * w * a + wd * b) * c + (-zeta * w * b - wd * a) * sn)


# ===========================================================================
# 1. Backward compatibility (rigid-body API)
# ===========================================================================

class TestBackwardCompatibility:
    def test_v21_positional_construction_and_flat_layout(self):
        pos, vel = np.array([7e6, 0.0, 0.0]), np.array([0.0, 7.5e3, 0.0])
        q, w = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.1, -0.2, 0.3])
        s = VehicleState(pos, vel, q, w, 1234.0, 5.0)          # 6 positional args, as in v2.1.0
        assert s.n_modes == 0 and not s.has_modes
        assert s.eta.shape == (0,) and s.eta_dot.shape == (0,)
        flat = s.to_flat()
        assert flat.shape == (13,) and flat.dtype == np.float64
        np.testing.assert_array_equal(flat, np.concatenate([pos, vel, q, w]))
        back = VehicleState.from_flat(flat, mass=1234.0, time=5.0)
        np.testing.assert_array_equal(back.to_flat(), flat)
        assert back.n_modes == 0
        assert "M=" not in repr(s)                             # rigid repr unchanged

    def test_from_flat_still_strict_about_shape(self):
        with pytest.raises(ValueError):
            VehicleState.from_flat(np.zeros(15), mass=1.0, time=0.0)

    def test_identity_state_and_with_time(self):
        s = identity_state().with_time(2.5)
        assert s.time == 2.5 and s.n_modes == 0

    def test_integrate_state_rigid_signature_and_new_mass_positional(self):
        s = _state()
        out = integrate_state(_rigid_deriv(), s, 0.01, 900.0)  # new_mass is still arg #4
        assert out.mass == 900.0 and out.n_modes == 0
        assert out.time == pytest.approx(0.01)

    def test_rigid_torque_free_isotropic_analytic(self):
        """F = τ = 0, isotropic I ⇒ r = r0 + vT, ω constant, q = exp(ωT)."""
        deriv = _rigid_deriv(inertia=1000.0 * np.eye(3))
        s0 = _state(omega_body=(0.3, -0.2, 0.1))
        dt, n = 0.01, 400
        s = s0
        for _ in range(n):
            s = integrate_state(deriv, s, dt)
        T = n * dt
        np.testing.assert_allclose(s.position_eci, s0.position_eci + s0.velocity_eci * T,
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(s.omega_body, s0.omega_body, rtol=0, atol=1e-14)
        np.testing.assert_allclose(s.quaternion, exp_map_q(s0.omega_body * T), rtol=0, atol=1e-12)
        assert abs(np.linalg.norm(s.quaternion) - 1.0) < 1e-12

    def test_propagate_rigid_unchanged(self):
        traj = propagate(lambda st: _rigid_deriv(), _state(), duration=0.5, dt=0.01)
        assert len(traj) == 51 and all(s.n_modes == 0 for s in traj)

    def test_rigid_trajectory_is_bit_identical_with_decoupled_modes(self):
        """Q = 0 ⇒ modal block cannot influence [r, v, q, ω]: exact equality, not allclose."""
        w = TWO_PI * np.array([1.0, 2.5, 6.0])
        modal = ModalParams(w, zeta=[0.0, 0.01, 0.05], modal_mass=[1.0, 2.0, 0.5])
        rigid = _run(_state(), None, 0.002, 300)
        flex = _run(_state(eta=[1e-2, 2e-3, -1e-3], eta_dot=[0.0, 1e-2, 3e-3]), modal, 0.002, 300)
        np.testing.assert_array_equal(rigid[-1].to_flat(), flex[-1].to_flat())
        assert flex[-1].n_modes == 3

    def test_state_with_modes_requires_modal_params(self):
        s = _state(eta=[1e-3], eta_dot=[0.0])
        with pytest.raises(ValueError, match="ModalParams"):
            integrate_state(_rigid_deriv(), s, 0.01)

    def test_modal_params_mode_count_must_match_state(self):
        s = _state(eta=[1e-3, 0.0], eta_dot=[0.0, 0.0])
        with pytest.raises(ValueError, match="mode"):
            integrate_state(_rigid_deriv(), s, 0.01, modal=ModalParams([10.0]))

    def test_empty_modal_params_on_rigid_state_is_a_no_op(self):
        s = _state()
        a = integrate_state(_rigid_deriv(), s, 0.01)
        b = integrate_state(_rigid_deriv(), s, 0.01, modal=ModalParams(np.zeros(0)))
        np.testing.assert_array_equal(a.to_flat(), b.to_flat())

    def test_rk4_stability_guard(self):
        s = _state(eta=[1e-3], eta_dot=[0.0])
        with pytest.raises(ValueError, match="stability"):
            integrate_state(_rigid_deriv(), s, 0.01, modal=ModalParams([300.0]))   # ω·dt = 3 > 2√2


# ===========================================================================
# 2. Modal state handling
# ===========================================================================

@pytest.mark.parametrize("M", [0, 1, 2, 3])
class TestModalState:
    @staticmethod
    def _mk(M):
        eta = 1e-3 * np.arange(1, M + 1)
        eta_dot = -2e-3 * np.arange(1, M + 1)
        return _state(eta=eta if M else None, eta_dot=eta_dot if M else None), eta, eta_dot

    def test_init_shapes_and_values(self, M):
        s, eta, eta_dot = self._mk(M)
        assert s.n_modes == M and s.has_modes == (M > 0)
        assert s.eta.shape == (M,) and s.eta_dot.shape == (M,)
        assert s.eta.dtype == np.float64 and s.eta_dot.dtype == np.float64
        np.testing.assert_array_equal(s.eta, eta)
        np.testing.assert_array_equal(s.eta_dot, eta_dot)
        assert ("M=" in repr(s)) == (M > 0)

    def test_rigid_flat_is_unchanged_by_modes(self, M):
        s, _, _ = self._mk(M)
        assert s.to_flat().shape == (13,)
        np.testing.assert_array_equal(
            s.to_flat(),
            np.concatenate([s.position_eci, s.velocity_eci, s.quaternion, s.omega_body]))

    def test_full_pack_unpack_round_trip_is_exact(self, M):
        s, eta, eta_dot = self._mk(M)
        flat = s.to_flat_full()
        assert flat.shape == (13 + 2 * M,)
        np.testing.assert_array_equal(flat[13:13 + M], eta)
        np.testing.assert_array_equal(flat[13 + M:], eta_dot)
        np.testing.assert_array_equal(s.modal_to_flat(), np.concatenate([eta, eta_dot]))
        back = VehicleState.from_flat_full(flat, M, s.mass, s.time, normalize_quaternion=False)
        np.testing.assert_array_equal(back.to_flat_full(), flat)
        assert back.n_modes == M

    def test_from_flat_full_checks_length(self, M):
        s, _, _ = self._mk(M)
        with pytest.raises(ValueError):
            VehicleState.from_flat_full(s.to_flat_full(), M + 1, s.mass, s.time)

    def test_with_modal_returns_new_state_and_leaves_original(self, M):
        s, eta, eta_dot = self._mk(M)
        new_eta = eta + 0.5
        s2 = s.with_modal(eta=new_eta)                       # eta_dot kept
        assert s2 is not s
        np.testing.assert_array_equal(s2.eta, new_eta)
        np.testing.assert_array_equal(s2.eta_dot, eta_dot)
        np.testing.assert_array_equal(s.eta, eta)            # original untouched
        np.testing.assert_array_equal(s2.to_flat(), s.to_flat())
        s3 = s.with_modal(eta_dot=eta_dot * 0.0)
        np.testing.assert_array_equal(s3.eta, eta)
        np.testing.assert_array_equal(s3.eta_dot, np.zeros(M))

    def test_no_aliasing_and_read_only(self, M):
        src = 1e-3 * np.ones(M)
        s = _state(eta=src, eta_dot=np.zeros(M)) if M else _state()
        src += 1.0                                           # caller mutates its own array
        np.testing.assert_array_equal(s.eta, 1e-3 * np.ones(M))
        if M:
            with pytest.raises(ValueError):                  # in-place write to a frozen state
                s.eta[0] = 5.0
            with pytest.raises(ValueError):
                s.eta_dot[0] = 5.0

    def test_with_time_preserves_modal_block(self, M):
        s, eta, eta_dot = self._mk(M)
        s2 = s.with_time(3.0)
        assert s2.time == 3.0
        np.testing.assert_array_equal(s2.eta, eta)
        np.testing.assert_array_equal(s2.eta_dot, eta_dot)

    def test_drop_all_modes(self, M):
        s, _, _ = self._mk(M)
        s0 = s.with_modal(eta=[], eta_dot=[])
        assert s0.n_modes == 0
        assert s0.to_flat_full().shape == (13,)


class TestModalStateValidation:
    def test_shape_mismatch(self):
        with pytest.raises(ValueError):
            _state(eta=[1.0, 2.0], eta_dot=[1.0])

    def test_dtype_and_ndim(self):
        base = dict(position_eci=np.array([7e6, 0, 0.0]), velocity_eci=np.zeros(3),
                    quaternion=np.array([1.0, 0, 0, 0]), omega_body=np.zeros(3),
                    mass=1.0, time=0.0)
        with pytest.raises(TypeError):
            VehicleState(**base, eta=np.zeros(2, dtype=np.float32), eta_dot=np.zeros(2))
        with pytest.raises(TypeError):
            VehicleState(**base, eta=[0.0], eta_dot=[0.0])        # lists not accepted (like rigid fields)
        with pytest.raises(ValueError):
            VehicleState(**base, eta=np.zeros((2, 2)), eta_dot=np.zeros((2, 2)))

    def test_make_state_defaults_and_errors(self):
        s = _state(eta=[1e-3, 2e-3])                          # eta only ⇒ η̇ = 0
        np.testing.assert_array_equal(s.eta_dot, np.zeros(2))
        with pytest.raises(ValueError):
            _state(eta_dot=[1.0])                             # η̇ without η


# ===========================================================================
# 3. Undamped free vibration (ζ = 0, Q = 0)
# ===========================================================================

F_HZ = np.array([1.0, 2.5, 6.0])
W = TWO_PI * F_HZ
MM = np.array([1.0, 2.5, 0.4])               # explicit, non-unit generalised masses
ETA0 = np.array([1.0e-2, -3.0e-3, 5.0e-4])
ETAD0 = np.array([0.0, 2.0e-2, -1.0e-2])
DT_U, N_U = 0.002, 5000                       # 10 s: 10 / 25 / 60 periods


@pytest.fixture(scope="module")
def undamped():
    modal = ModalParams(W, zeta=0.0, modal_mass=MM)
    traj = _run(_state(eta=ETA0, eta_dot=ETAD0), modal, DT_U, N_U)
    return modal, traj


class TestUndampedFreeVibration:
    def test_matches_rk4_stability_polynomial_to_roundoff(self, undamped):
        """Strongest check: u_N = R(−iωΔt)^N u_0, so η_N and η̇_N are known exactly."""
        _, traj = undamped
        u0 = ETA0 + 1j * ETAD0 / W
        uN = u0 * _rk4_factor(W * DT_U) ** N_U
        amp = np.abs(u0)
        assert np.max(np.abs(traj[-1].eta - uN.real) / amp) < 1e-10
        assert np.max(np.abs(traj[-1].eta_dot - W * uN.imag) / (W * amp)) < 1e-10

    def test_energy_conserved_over_many_periods(self, undamped):
        modal, traj = undamped
        _, eta, eta_dot = _hist(traj)
        E = modal_energy(eta, eta_dot, W, MM)                 # (N+1, M)
        assert np.all(E[0] > 0.0)
        rel = np.abs(E / E[0] - 1.0)
        assert rel.max() < 1e-4                               # at every step, every mode
        # energy lost == RK4's analytic numerical damping |R|^{2N} (and is tiny)
        predicted = np.abs(_rk4_factor(W * DT_U)) ** (2 * N_U)
        np.testing.assert_allclose(E[-1] / E[0], predicted, rtol=0, atol=1e-9)
        assert np.all(E[-1] <= E[0] * (1 + 1e-12))            # RK4 dissipates, never injects

    def test_oscillation_frequency_matches_omega(self, undamped):
        _, traj = undamped
        t, eta, _ = _hist(traj)
        for i in range(3):
            T_meas, n_cross = _period_from_upcrossings(t, eta[:, i])
            assert n_cross >= 9
            assert T_meas == pytest.approx(TWO_PI / W[i], rel=1e-4)

    def test_tracks_exact_continuous_solution(self, undamped):
        _, traj = undamped
        t, eta, _ = _hist(traj)
        exact = ETA0 * np.cos(np.outer(t, W)) + (ETAD0 / W) * np.sin(np.outer(t, W))
        amp = np.hypot(ETA0, ETAD0 / W)
        assert np.max(np.abs(eta - exact) / amp) < 5e-4

    def test_modal_mass_does_not_change_free_response(self):
        """With Q = 0 the free response is M_i-independent; only E_i scales with M_i."""
        s = _state(eta=ETA0, eta_dot=ETAD0)
        a = _run(s, ModalParams(W, 0.0, 1.0), 0.002, 200)[-1]
        b = _run(s, ModalParams(W, 0.0, MM), 0.002, 200)[-1]
        np.testing.assert_array_equal(a.eta, b.eta)
        np.testing.assert_array_equal(a.eta_dot, b.eta_dot)


# ===========================================================================
# 4. Damped free vibration (0 < ζ < 1, Q = 0)
# ===========================================================================

ZETA = np.array([0.02, 0.05, 0.2])
WD = W * np.sqrt(1.0 - ZETA ** 2)
DT_D, N_D = 0.005, 4800                       # 24 s


@pytest.fixture(scope="module")
def damped():
    modal = ModalParams(W, zeta=ZETA, modal_mass=MM)
    traj = _run(_state(eta=ETA0, eta_dot=ETAD0), modal, DT_D, N_D)
    return modal, traj


class TestDampedFreeVibration:
    def test_envelope_decays_at_exp_minus_zeta_omega_t(self, damped):
        _, traj = damped
        t, eta, eta_dot = _hist(traj)
        # A² = η² + ((η̇ + ζωη)/ω_d)²  ∝ e^{−2ζωt}  exactly for the continuous system
        A2 = eta ** 2 + ((eta_dot + ZETA * W * eta) / WD) ** 2
        for i in range(3):
            mask = A2[:, i] / A2[0, i] > 1e-12                # stay above round-off floor
            assert mask.sum() > 200
            slope, _ = np.polyfit(t[mask], np.log(A2[mask, i]), 1)
            assert slope == pytest.approx(-2.0 * ZETA[i] * W[i], rel=1e-3)

    def test_matches_closed_form_underdamped_solution(self, damped):
        _, traj = damped
        t, eta, _ = _hist(traj)
        for i in range(3):
            exact = _exact_damped(t, W[i], ZETA[i], ETA0[i], ETAD0[i])
            amp = np.hypot(ETA0[i], ETAD0[i] / W[i])
            assert np.max(np.abs(eta[:, i] - exact)) / amp < 2e-3

    def test_energy_monotonically_non_increasing_and_follows_dissipation_law(self, damped):
        modal, traj = damped
        t, eta, eta_dot = _hist(traj)
        E = modal_energy(eta, eta_dot, W, MM)
        assert np.all(np.diff(E, axis=0) <= 1e-12 * E[0])     # dE/dt = −2ζωMη̇² ≤ 0
        # Energy at t = 3/(ζω) must have fallen by ~e^{−6} on average (envelope, not instantaneous)
        i, k = 0, int(round(3.0 / (ZETA[0] * W[0]) / DT_D))
        window = E[max(k - 100, 0):k + 100, i]
        assert window.max() < E[0, i] * np.exp(-6.0) * 3.0    # ×3: E oscillates inside the envelope
        assert window.min() > 0.0

    def test_damped_period_is_omega_d_not_omega(self, damped):
        _, traj = damped
        t, eta, _ = _hist(traj)
        i = 1                                                  # ζ = 0.05
        mask = t < 3.0 / (ZETA[i] * W[i])
        T_meas, n = _period_from_upcrossings(t[mask], eta[mask, i])
        assert n >= 5
        assert T_meas == pytest.approx(TWO_PI / WD[i], rel=2e-3)

    def test_zero_damping_is_strictly_less_decay_than_positive_damping(self, damped):
        modal_u = ModalParams(W[:1], zeta=0.0)
        s = _state(eta=ETA0[:1], eta_dot=ETAD0[:1])
        E_u = modal_energy(*(lambda st: (st.eta, st.eta_dot))(_run(s, modal_u, DT_D, 2000)[-1]),
                           W[:1])
        E_d = modal_energy(*(lambda st: (st.eta, st.eta_dot))(_run(s, ModalParams(W[:1], 0.02),
                                                                   DT_D, 2000)[-1]), W[:1])
        assert E_d[0] < 0.2 * E_u[0]

    def test_rk4_global_order_is_four(self):
        """
        Error vs closed form shrinks ~16x per halving of dt, i.e. the modal block rides all
        four RK4 stages. Measured on (eta, eta_dot/omega) at a time that is not a period
        boundary (at an extremum the phase error cancels and eta alone looks higher order).
        """
        w, z, x0, v0, T = TWO_PI * 2.0, 0.05, 1.0e-2, 0.0, 2.04
        errs = []
        for dt in (0.04, 0.02, 0.01):
            n = int(round(T / dt))
            end = _run(_state(eta=[x0], eta_dot=[v0]), ModalParams([w], z), dt, n)[-1]
            ex, ev = _exact_damped(T, w, z, x0, v0), _exact_damped_velocity(T, w, z, x0, v0)
            errs.append(np.hypot(end.eta[0] - ex, (end.eta_dot[0] - ev) / w))
        for coarse, fine in zip(errs[:-1], errs[1:]):
            assert 12.0 < coarse / fine < 20.0


# ===========================================================================
# Generalised-force hook (Stage-3 interface) and ModalParams
# ===========================================================================

class TestGeneralizedForceHook:
    def test_static_deflection_uses_Q_over_M(self):
        """η̈ = Q/M − ω²η, η(0)=η̇(0)=0, Q const ⇒ η = (Q/Mω²)(1 − cos ωt)."""
        w, Mi, q0 = TWO_PI * 1.3, 4.0, 0.8
        modal = ModalParams([w], zeta=0.0, modal_mass=Mi,
                            generalized_force=lambda t, y, eta, etad: np.array([q0]))
        dt, n = 0.001, 2000
        traj = _run(_state(eta=[0.0], eta_dot=[0.0]), modal, dt, n)
        t, eta, _ = _hist(traj)
        star = q0 / (Mi * w ** 2)
        np.testing.assert_allclose(eta[:, 0], star * (1.0 - np.cos(w * t)), rtol=0, atol=1e-8 * star)

    def test_damped_static_deflection_converges_to_Q_over_k(self):
        w, Mi, q0, z = TWO_PI * 2.0, 2.0, 1.5, 0.3
        modal = ModalParams([w], zeta=z, modal_mass=Mi,
                            generalized_force=lambda t, y, eta, etad: np.array([q0]))
        end = _run(_state(eta=[0.0], eta_dot=[0.0]), modal, 0.005, int(15.0 / 0.005))[-1]
        assert end.eta[0] == pytest.approx(q0 / (Mi * w ** 2), rel=1e-6)
        assert abs(end.eta_dot[0]) < 1e-8

    def test_callback_is_called_at_all_four_rk4_stages_with_stage_times(self):
        calls = []

        def Q(t, y_rigid, eta, eta_dot):
            calls.append((t, y_rigid.shape, eta.copy(), eta_dot.copy()))
            return np.zeros(2)

        s = _state(eta=[1e-3, -2e-3], eta_dot=[0.0, 1e-3])
        s = s.with_time(10.0)
        integrate_state(_rigid_deriv(), s, 0.02, modal=ModalParams([20.0, 40.0], 0.01,
                                                                    generalized_force=Q))
        assert [c[0] for c in calls] == pytest.approx([10.0, 10.01, 10.01, 10.02])
        assert all(c[1] == (9,) for c in calls)
        np.testing.assert_array_equal(calls[0][2], s.eta)       # stage 1 sees the step-start state
        assert not np.array_equal(calls[1][2], s.eta)           # later stages see advanced state

    def test_force_may_depend_on_rigid_state_and_modal_state(self):
        """Smoke test of Stage-3 style feedback: Q_i = −c·η̇_i + g·ω_roll (all evaluated per stage)."""
        g = 1e-3
        Q = lambda t, y, eta, etad: -0.5 * etad + g * y[6] * np.ones_like(eta)   # y[6] = ω_x
        modal = ModalParams([20.0, 30.0], 0.0, generalized_force=Q)
        out = integrate_state(_rigid_deriv(), _state(eta=[0.0, 0.0], eta_dot=[0.0, 0.0]),
                              0.01, modal=modal)
        assert np.all(out.eta_dot > 0.0)

    def test_wrong_shape_force_rejected(self):
        modal = ModalParams([20.0], generalized_force=lambda *a: np.zeros(2))
        with pytest.raises(ValueError, match="shape"):
            integrate_state(_rigid_deriv(), _state(eta=[0.0], eta_dot=[0.0]), 0.01, modal=modal)


class TestModalParams:
    def test_validation(self):
        with pytest.raises(ValueError):
            ModalParams([-1.0])
        with pytest.raises(ValueError):
            ModalParams([1.0, np.nan])
        with pytest.raises(ValueError):
            ModalParams([1.0, 2.0], zeta=[0.1])
        with pytest.raises(ValueError):
            ModalParams([1.0], zeta=-0.1)
        with pytest.raises(ValueError):
            ModalParams([1.0], modal_mass=0.0)
        with pytest.raises(TypeError):
            ModalParams([1.0], generalized_force=3.0)

    def test_scalar_broadcast_and_defaults(self):
        p = ModalParams([1.0, 2.0, 3.0], zeta=0.015)
        assert p.n_modes == 3
        np.testing.assert_array_equal(p.zeta, np.full(3, 0.015))
        np.testing.assert_array_equal(p.modal_mass, np.ones(3))

    def test_arrays_are_read_only_so_stages_cannot_drift(self):
        p = ModalParams([1.0, 2.0], zeta=0.01)
        for arr in (p.omega_rad_s, p.zeta, p.modal_mass):
            with pytest.raises(ValueError):
                arr[0] = 99.0
        before = p.omega_rad_s.copy()
        integrate_state(_rigid_deriv(), _state(eta=[1e-3, 1e-3], eta_dot=[0.0, 0.0]), 0.01,
                        modal=p)
        np.testing.assert_array_equal(p.omega_rad_s, before)

    def test_from_schedule_duck_typed(self):
        class Modes:
            omega_rad_s = np.array([5.0, 12.0])
            zeta = 0.015

        class Sched:
            def at_propellant_mass(self, m):
                self.asked = m
                return Modes()

        sch = Sched()
        p = ModalParams.from_schedule(sch, 1234.0)
        assert sch.asked == 1234.0
        np.testing.assert_array_equal(p.omega_rad_s, [5.0, 12.0])
        np.testing.assert_array_equal(p.zeta, [0.015, 0.015])
        Modes.zeta = None
        np.testing.assert_array_equal(ModalParams.from_schedule(sch, 0.0).zeta, [0.0, 0.0])

    def test_propagate_with_modal_factory(self):
        factory_calls = []

        def modal_factory(st):
            factory_calls.append(st.time)
            return ModalParams([TWO_PI], zeta=0.0)

        traj = propagate(lambda st: _rigid_deriv(), _state(eta=[1e-2], eta_dot=[0.0]),
                         duration=1.0, dt=0.01, modal_factory=modal_factory)
        assert len(traj) == 101 and len(factory_calls) == 100
        assert traj[-1].eta[0] == pytest.approx(1e-2, rel=1e-6)    # exactly one period


class TestBeamModelHookup:
    """Stage 1 → Stage 2: ω_i, ζ_i from the real ModeSchedule (skipped if beam_model absent)."""

    def test_uniform_free_free_beam_frequencies_and_damping(self):
        bm = pytest.importorskip("nova.structural.beam_model")
        L, EI, mu, mu_p = 50.0, 2.0e9, 1000.0, 500.0
        beam = bm.FreeFreeBeam.uniform(L, EI, mu, n_elements=40, mu_prop_kg_m=mu_p,
                                       x_imu_m=0.8 * L, x_nozzle_m=0.0, damping_ratio=0.015)
        sched = bm.ModeSchedule(beam, n_modes=2, n_fractions=5)
        beta_l = np.array([4.730040744862704, 7.853204624095838])      # free-free β_n L
        w_dry = beta_l ** 2 * np.sqrt(EI / (mu * L ** 4))

        dry = ModalParams.from_schedule(sched, 0.0)
        np.testing.assert_allclose(dry.omega_rad_s, w_dry, rtol=1e-3)
        np.testing.assert_allclose(dry.zeta, 0.015)
        np.testing.assert_array_equal(dry.modal_mass, np.ones(2))      # mass-normalised shapes

        wet = ModalParams.from_schedule(sched, mu_p * L)               # f = 1
        np.testing.assert_allclose(wet.omega_rad_s, w_dry * np.sqrt(mu / (mu + mu_p)), rtol=1e-3)

        # and it integrates: 2 modes, 0.5 s, energy never increases
        s = _state(eta=[1e-3, 1e-4], eta_dot=[0.0, 0.0])
        traj = _run(s, wet, 0.005, 100)
        _, eta, eta_dot = _hist(traj)
        E = modal_energy(eta, eta_dot, wet.omega_rad_s)
        assert np.all(np.diff(E, axis=0) <= 1e-12 * E[0])