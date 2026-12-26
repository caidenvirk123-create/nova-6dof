"""
nova.physics.integrator
=======================
Classical 4th-order Runge-Kutta (RK4) numerical integrator for the
VehicleState ODE system, with a manifold-consistent SO(3) attitude update
and (v3.0.0 Stage 2/3) synchronously-integrated elastic modal coordinates.

Architecture contract
---------------------
The integrator is a pure function: given a state and a derivative function,
it produces the next state. It has NO side effects, NO global state, and
does NOT call any subsystem (physics, atmosphere, guidance) directly.

The caller (pipeline.py) is responsible for assembling the derivative
function ``f(state, t)`` by composing force accumulation and torque
accumulation before passing it here.

This design means the integrator module is independently testable against
closed-form analytical solutions with zero simulation infrastructure.

ODE system  (CHANGED: 13D → 9D)
-------------------------------
The integrated state vector is 9-dimensional:

    y = [r(3), v(3), ω(3)]   (flat float64 array)

The derivative ẏ = f(y, t) has the form:

    ṙ = v                                          (kinematic — trivial)
    v̇ = F_total / m  (+ accel_fn(r))               (Newton's 2nd law)
    ω̇ = I⁻¹ · (τ_total − ω × (I · ω))             (Euler's rotation equations)

Attitude is NOT in the ODE state. A unit quaternion is a point on the
manifold S³ → SO(3), not a vector in ℝ⁴, so it is advanced by a Lie-group
update after the RK4 step:

    q_{n+1} = q_n ⊗ exp(Θ),     Θ ∈ ℝ³ a body-frame rotation vector

(``nova.frames.transforms.exp_map_q`` / ``quaternion_multiply``). This is the
same kinematics as q̇ = ½ q ⊗ (0, ω), q̇ = ½ Ξ(q) ω, without the norm drift
that RK4 on q̇ introduces from truncation error.

Choice of Θ — RKMK4 (read this before changing it)
--------------------------------------------------
Θ is NOT simply ω·dt. Whenever ω varies within the step (it does: gyroscopic
coupling, torque, control), exp(ω_n·dt) or exp(ω_{n+1}·dt) is only FIRST-order
accurate, which would silently downgrade attitude from the 4th-order accuracy
of the previous q̇ scheme. Instead a 3-vector Lie-algebra increment is carried
through the same four RK4 stages as r, v and ω:

    Θ̇ = dexp⁻¹_{−Θ}(ω) = ω + ½ Θ×ω + (1/12) Θ×(Θ×ω) + O(‖Θ‖⁴),   Θ(0) = 0

This is the 4th-order Runge–Kutta–Munthe-Kaas method (RKMK4) for
Ṙ = R ω̂ (body-frame rate); truncating dexp⁻¹ after the ad² term is exactly
the order-4 requirement (p − 2 = 2 commutator terms). For constant ω it
reduces to Θ = ω·dt exactly. The ω ODE does not depend on q (F, τ, I are
frozen for the tick), so the attitude is a pure quadrature of ω(t) and this
coupling is exact, not an approximation.

Elastic modal coordinates (v3.0.0 Stage 2 / Stage 3)
----------------------------------------------------
For M bending modes the integrated vector is augmented to

    z = [r(3), v(3), ω(3), Θ(3), η(M), η̇(M)]          (12 + 2M)

and the modal block follows the independent-oscillator equation of motion

    η̈_i = Q_i / M_i − 2 ζ_i ω_i η̇_i − ω_i² η_i         (i = 1..M)

advanced through the SAME four RK4 stages (k1..k4, same stage times and stage
states) as r, v, ω and Θ — one ``rk4_step`` call, no operator splitting.

* ω_i, ζ_i, M_i live in a ``ModalParams`` that is FROZEN for the tick, exactly
  like F, τ, I, m in ``build_deriv_fn``. They are evaluated once by the caller
  (typically ``ModalParams.from_schedule(schedule, propellant_mass_kg)``) so the
  four stages can never see different modal properties. ``ModalParams`` arrays
  are read-only, which enforces this.
* Q_i is supplied by an optional ``generalized_force(t, y_rigid, η, η̇) -> (M,)``
  callback, evaluated at every stage with the stage's own state. Default: Q = 0.
* Two-way Stage-3 coupling is supplied by an optional
  ``rigid_coupling(t, y_rigid, η, η̇) -> (9,)`` callback, evaluated at every
  stage and added to ``deriv_fn(y_rigid, t)``. Default: None (one-way).
* Accuracy limit: RK4 on η̈ = −ω²η has per-step energy factor
  |R(iωΔt)|² ≈ 1 − (ωΔt)⁶/72 and phase error ≈ (ωΔt)⁵/120 rad/step. At
  Δt = 0.01 s that is fine below ~5 Hz, and numerical damping becomes a
  non-negligible fraction of ζ≈0.015 physical damping by ~10 Hz. Steps with
  ω_max·Δt ≥ 2√2 (RK4 imaginary-axis stability limit) are rejected.

No-modes path (M = 0) is arithmetically identical to the v2.1.0/SO(3) integrator.

Norm handling
-------------
No per-step renormalisation is performed. exp(Θ) is unit by construction and
unit × unit is unit, so truncation error cannot move q off the manifold.
Rounding error still can: measured drift is ~1e-17 per step for a steady
rate (linear in step count) and random-walk-like for time-varying rates.

RK4 formulation
---------------
    k1 = f(y_n,             t_n        )
    k2 = f(y_n + dt/2 · k1, t_n + dt/2)
    k3 = f(y_n + dt/2 · k2, t_n + dt/2)
    k4 = f(y_n + dt   · k3, t_n + dt  )

    y_{n+1} = y_n + (dt/6) · (k1 + 2k2 + 2k3 + k4)

Local truncation error: O(dt⁵). Global error: O(dt⁴).

References
----------
- Press et al., "Numerical Recipes in C", 3rd ed., §17.1
- Munthe-Kaas (1998), "Runge–Kutta methods on Lie groups", BIT 38(1)
- Iserles, Munthe-Kaas, Nørsett, Zanna (2000), "Lie-group methods", Acta Numerica
- Diebel (2006), "Representing Attitude: Euler Angles, Quaternions …", §5.4
- Dormand & Prince (1980), "A Family of Embedded Runge-Kutta Formulae"
  (for context on RK error order — NOVA uses classical RK4, not adaptive)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional
import numpy as np

from nova.core.state_vector import VehicleState
from nova.frames.transforms import exp_map_q, quaternion_multiply


# ---------------------------------------------------------------------------
# State layouts
# ---------------------------------------------------------------------------

#: Dimension of the integrated (reduced) state y = [r(3), v(3), ω(3)].
N_STATE: int = 9

# Slices into the reduced 9-vector handed to / returned from deriv_fn.
_R = slice(0, 3)
_V = slice(3, 6)
_W = slice(6, 9)

# Slices into VehicleState.to_flat() = [r(3), v(3), q(4), ω(3)]  (13-vector).
_FLAT_RV = slice(0, 6)
_FLAT_Q = slice(6, 10)
_FLAT_W = slice(10, 13)

# Augmented integration vector z = [r, v, ω, Θ(3), η(M), η̇(M)].
_Z_THETA = slice(N_STATE, N_STATE + 3)
_N_AUG_RIGID: int = N_STATE + 3          # = 12; modal block starts here

#: RK4 is absolutely stable on the imaginary axis for |ω·dt| < 2√2.
_RK4_IMAG_STABILITY_LIMIT: float = 2.0 * math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

#: Signature: (reduced_state: ndarray shape (9,), time: float) → ndarray shape (9,)
DerivFn = Callable[[np.ndarray, float], np.ndarray]

#: Generalised modal force provider (Stage-3 hook):
#:   (t, y_rigid(9,), eta(M,), eta_dot(M,)) → Q(M,)
#: Called once per RK4 stage with that stage's time and state. Must be pure
#: (same inputs → same output) and must not modify its arguments.
ModalForceFn = Callable[[float, np.ndarray, np.ndarray, np.ndarray], np.ndarray]

#: Rigid-body aeroelastic / TVC coupling increment (Stage-3 hook):
#:   (t, y_rigid(9,), eta(M,), eta_dot(M,)) → delta_d(9,)
#: Added to deriv_fn(y_rigid, t) at every RK4 stage.
RigidCouplingFn = Callable[[float, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Modal parameters (frozen per tick)
# ---------------------------------------------------------------------------

def _readonly_f64(a: np.ndarray) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _per_mode(name: str, value: Any, m: int, *, strictly_positive: bool) -> np.ndarray:
    """Scalar → broadcast to (m,); sequence → must already be (m,). Finite, >0 or >=0."""
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        a = np.full(m, float(a))
    if a.shape != (m,):
        raise ValueError(f"ModalParams.{name}: expected a scalar or shape ({m},), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"ModalParams.{name}: must be finite")
    if strictly_positive and np.any(a <= 0.0):
        raise ValueError(f"ModalParams.{name}: must be > 0")
    if not strictly_positive and np.any(a < 0.0):
        raise ValueError(f"ModalParams.{name}: must be >= 0")
    return _readonly_f64(a)


@dataclass(frozen=True, eq=False)
class ModalParams:
    """
    Per-tick modal-oscillator coefficients: η̈_i = Q_i/M_i − 2ζ_i ω_i η̇_i − ω_i² η_i.

    Parameters
    ----------
    omega_rad_s : (M,) natural angular frequencies ω_i [rad/s], > 0.
    zeta        : scalar or (M,) damping ratios ζ_i ≥ 0 (ζ < 1 underdamped).
    modal_mass  : scalar or (M,) generalised masses M_i > 0. Default 1.0 — correct for
                  mass-normalised mode shapes (φᵀMφ = 1, as produced by beam_model.py);
                  pass explicit values for any other normalisation.
    generalized_force : optional ModalForceFn providing Q_i (None ⇒ Q = 0).
    rigid_coupling    : optional RigidCouplingFn providing Δ[ṙ, v̇, ω̇] (None ⇒ 0).

    Instances are immutable and their arrays read-only: ω_i, ζ_i, M_i cannot change
    between RK4 stages. Build a new instance per tick (cheap) for time-varying modes.
    """
    omega_rad_s: np.ndarray
    zeta: Any = 0.0
    modal_mass: Any = 1.0
    generalized_force: Optional[ModalForceFn] = None
    rigid_coupling: Optional[RigidCouplingFn] = None

    def __post_init__(self) -> None:
        w = np.asarray(self.omega_rad_s, dtype=np.float64)
        if w.ndim != 1:
            raise ValueError(f"ModalParams.omega_rad_s: expected 1-D (M,), got shape {w.shape}")
        if not (np.all(np.isfinite(w)) and np.all(w > 0.0)):
            raise ValueError("ModalParams.omega_rad_s: must be finite and > 0")
        m = int(w.size)
        object.__setattr__(self, "omega_rad_s", _readonly_f64(w))
        object.__setattr__(self, "zeta", _per_mode("zeta", self.zeta, m, strictly_positive=False))
        object.__setattr__(self, "modal_mass",
                           _per_mode("modal_mass", self.modal_mass, m, strictly_positive=True))
        if self.generalized_force is not None and not callable(self.generalized_force):
            raise TypeError("ModalParams.generalized_force must be callable or None")
        if self.rigid_coupling is not None and not callable(self.rigid_coupling):
            raise TypeError("ModalParams.rigid_coupling must be callable or None")
        # Precomputed per-tick coefficients (private).
        object.__setattr__(self, "_c", _readonly_f64(2.0 * self.zeta * self.omega_rad_s))
        object.__setattr__(self, "_k", _readonly_f64(self.omega_rad_s ** 2))
        object.__setattr__(self, "_inv_m", _readonly_f64(1.0 / self.modal_mass))

    @property
    def n_modes(self) -> int:
        return int(self.omega_rad_s.size)

    def acceleration(self, eta: np.ndarray, eta_dot: np.ndarray,
                     q: Optional[np.ndarray] = None) -> np.ndarray:
        """η̈ = Q/M − 2ζωη̇ − ω²η  (q=None ⇒ Q = 0)."""
        acc = -self._c * eta_dot - self._k * eta
        if q is not None:
            acc = acc + q * self._inv_m
        return acc

    # ---- constructors from beam_model.py (duck-typed: no core → structural import) ----
    @classmethod
    def from_station_modes(cls, modes: Any, modal_mass: Any = 1.0,
                           generalized_force: Optional[ModalForceFn] = None,
                           rigid_coupling: Optional[RigidCouplingFn] = None) -> "ModalParams":
        """
        From any object with ``omega_rad_s`` (M,) and ``zeta`` (float | None), e.g. a
        ``beam_model.StationModes``. zeta=None ⇒ undamped. modal_mass defaults to 1
        because beam_model mode shapes are mass-normalised.
        """
        zeta = 0.0 if modes.zeta is None else float(modes.zeta)
        return cls(np.asarray(modes.omega_rad_s, dtype=np.float64), zeta, modal_mass,
                   generalized_force, rigid_coupling)

    @classmethod
    def from_schedule(cls, schedule: Any, propellant_mass_kg: float, modal_mass: Any = 1.0,
                      generalized_force: Optional[ModalForceFn] = None,
                      rigid_coupling: Optional[RigidCouplingFn] = None) -> "ModalParams":
        """
        Evaluate a ``beam_model.ModeSchedule`` ONCE at the given propellant mass.

        Pass the propellant mass the rest of the tick is frozen at (start-of-tick, matching
        F, τ, I, m in ``build_deriv_fn``), or the mid-step value for a better estimate of the
        step-average ω(t). Either way all four RK4 stages share one set of coefficients.
        """
        return cls.from_station_modes(schedule.at_propellant_mass(propellant_mass_kg),
                                      modal_mass, generalized_force, rigid_coupling)


def modal_energy(eta: np.ndarray, eta_dot: np.ndarray, omega_rad_s: np.ndarray,
                 modal_mass: Any = 1.0) -> np.ndarray:
    """
    Per-mode mechanical energy E_i = ½ M_i η̇_i² + ½ M_i ω_i² η_i²  [shape (M,)].

    Conserved for ζ_i = 0, Q_i = 0; dE_i/dt = −2 ζ_i ω_i M_i η̇_i² ≤ 0 otherwise.
    (Under slow ω(t) variation the adiabatic invariant is E_i/ω_i, not E_i.)
    """
    eta = np.asarray(eta, dtype=np.float64)
    eta_dot = np.asarray(eta_dot, dtype=np.float64)
    w = np.asarray(omega_rad_s, dtype=np.float64)
    return 0.5 * np.asarray(modal_mass, dtype=np.float64) * (eta_dot ** 2 + (w * eta) ** 2)


# ---------------------------------------------------------------------------
# Core RK4 step
# ---------------------------------------------------------------------------

def rk4_step(
    deriv_fn: DerivFn,
    y: np.ndarray,
    t: float,
    dt: float,
) -> np.ndarray:
    """
    Advance a flat state vector by one RK4 step.

    This is the low-level numerical kernel. It operates entirely on raw
    float64 arrays with no VehicleState construction overhead — suitable for
    calling millions of times in tight loops.

    Parameters
    ----------
    deriv_fn : callable (y: ndarray, t: float) → ndarray
        The ODE right-hand side. Must be a pure function: same inputs →
        same output, no side effects. Called exactly 4 times per step.
    y : ndarray, shape (N,), dtype float64
        Current state vector.
    t : float
        Current time [s].
    dt : float
        Fixed timestep [s]. Must be > 0.

    Returns
    -------
    y_next : ndarray, shape (N,), dtype float64
        State vector advanced by ``dt`` seconds.

    Notes
    -----
    Generic kernel: knows nothing about state layout. Attitude is handled by
    the caller (``integrate_state``), which applies the Lie-group update.
    """
    if dt <= 0.0:
        raise ValueError(f"RK4 timestep dt must be > 0, got {dt!r}")

    k1 = deriv_fn(y,                   t         )
    k2 = deriv_fn(y + 0.5 * dt * k1,  t + 0.5*dt)
    k3 = deriv_fn(y + 0.5 * dt * k2,  t + 0.5*dt)
    k4 = deriv_fn(y +       dt * k3,  t +     dt)

    return y + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)


# ---------------------------------------------------------------------------
# SO(3) increment kinematics (RKMK4 right-hand side)
# ---------------------------------------------------------------------------

def _rotation_increment_rate(theta: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """
    Θ̇ = dexp⁻¹_{−Θ}(ω), truncated after the ad² term (see module docstring).

        Θ̇ = ω + ½ Θ×ω + (1/12) Θ×(Θ×ω)

    ``theta`` is the body-frame rotation vector accumulated since the start of
    the step; ``omega`` is the body-frame rate at the current RK4 stage.
    """
    theta_x_omega = np.cross(theta, omega)
    return omega + 0.5 * theta_x_omega + (1.0 / 12.0) * np.cross(theta, theta_x_omega)


# ---------------------------------------------------------------------------
# High-level state integrator (operates on VehicleState)
# ---------------------------------------------------------------------------

def integrate_state(
    deriv_fn: DerivFn,
    state: VehicleState,
    dt: float,
    new_mass: Optional[float] = None,
    modal: Optional[ModalParams] = None,
) -> VehicleState:
    """
    Advance a VehicleState by one simulation tick.

    r, v, ω are advanced with RK4 on the 9D reduced state; the attitude is
    advanced on SO(3) with the RKMK4 Lie-group update
    ``q_{n+1} = q_n ⊗ exp(Θ)`` (see module docstring). No quaternion
    renormalisation is applied. If the state carries modal coordinates, η and η̇
    ride along in the same RK4 stages (see "Elastic modal coordinates").

    Parameters
    ----------
    deriv_fn : callable
        ODE right-hand side: (reduced_state, time) → reduced_deriv, both
        shape (9,), float64 — ordering [r(3), v(3), ω(3)]. Assembled by the
        pipeline from the current tick's force/torque accumulators (see
        ``build_deriv_fn``). It must NOT depend on, or return, a quaternion
        or modal coordinates.
    state : VehicleState
        Current (frozen, immutable) state snapshot.
    dt : float
        Fixed simulation timestep [s].
    new_mass : float, optional
        Vehicle mass at the end of this step [kg]. If None, ``state.mass``
        is carried forward unchanged. Mass is not part of the ODE (it is
        updated by the propulsion model in Stage 9), so it is passed
        externally rather than integrated.
    modal : ModalParams, optional
        Modal oscillator coefficients for this tick. REQUIRED iff
        ``state.n_modes > 0`` and its ``n_modes`` must match the state's.
        Omit for rigid-body states (identical to v2.1.0 behaviour).

    Returns
    -------
    VehicleState
        New immutable state at time ``state.time + dt``.

    Raises
    ------
    ValueError
        If dt ≤ 0, or if ``deriv_fn`` does not return a shape-(9,) array
        (e.g. a legacy 13D derivative function that still carries q̇), or if
        ``modal`` is missing / mismatched, a coupling callback returns the
        wrong shape, or ω_max·dt exceeds the RK4 stability limit 2√2.
    """
    y_flat = state.to_flat()
    t_n    = state.time
    mass   = new_mass if new_mass is not None else state.mass
    n_m    = state.n_modes

    if modal is None:
        if n_m:
            raise ValueError(
                f"state carries {n_m} modal coordinate(s) but no ModalParams was given; "
                f"refusing to silently freeze them"
            )
    else:
        if modal.n_modes != n_m:
            raise ValueError(
                f"ModalParams has {modal.n_modes} mode(s) but state has {n_m}"
            )
        if n_m and float(np.max(modal.omega_rad_s)) * dt >= _RK4_IMAG_STABILITY_LIMIT:
            raise ValueError(
                f"modal ω_max·dt = {float(np.max(modal.omega_rad_s)) * dt:.3f} ≥ "
                f"{_RK4_IMAG_STABILITY_LIMIT:.3f} (RK4 stability limit); reduce dt"
            )

    q_n = np.array(y_flat[_FLAT_Q], dtype=np.float64)          # copy, shape (4,)

    # Reduced state [r, v, ω] augmented with the Lie-algebra increment Θ(0) = 0,
    # then (if any) the modal block [η, η̇].
    z_n = np.concatenate([y_flat[_FLAT_RV], y_flat[_FLAT_W], np.zeros(3)])
    i_eta = slice(_N_AUG_RIGID, _N_AUG_RIGID + n_m)
    i_etad = slice(_N_AUG_RIGID + n_m, _N_AUG_RIGID + 2 * n_m)
    if n_m:
        z_n = np.concatenate([z_n, state.eta, state.eta_dot])

    def augmented_deriv(z: np.ndarray, t: float) -> np.ndarray:
        d = np.asarray(deriv_fn(z[:N_STATE], t), dtype=np.float64)
        if d.shape != (N_STATE,):
            raise ValueError(
                f"deriv_fn must return shape ({N_STATE},) = [ṙ, v̇, ω̇]; got "
                f"{d.shape}. The attitude quaternion is no longer part of the "
                f"integrated state — rebuild the derivative with build_deriv_fn."
            )
        theta_dot = _rotation_increment_rate(z[_Z_THETA], z[_W])
        if not n_m:
            return np.concatenate([d, theta_dot])

        eta, eta_dot = z[i_eta], z[i_etad]
        if modal.rigid_coupling is not None:
            rc = np.asarray(modal.rigid_coupling(t, z[:N_STATE], eta, eta_dot),
                            dtype=np.float64)
            if rc.shape != (N_STATE,):
                raise ValueError(
                    f"rigid_coupling must return shape ({N_STATE},), got {rc.shape}"
                )
            d = d + rc
        q = None
        if modal.generalized_force is not None:
            q = np.asarray(modal.generalized_force(t, z[:N_STATE], eta, eta_dot),
                           dtype=np.float64)
            if q.shape != (n_m,):
                raise ValueError(
                    f"generalized_force must return shape ({n_m},), got {q.shape}"
                )
        return np.concatenate([d, theta_dot, eta_dot, modal.acceleration(eta, eta_dot, q)])

    # Core RK4 advance of [r, v, ω, Θ, η, η̇]
    z_next = rk4_step(augmented_deriv, z_n, t_n, dt)

    # Lie-group attitude update: q_{n+1} = q_n ⊗ exp(Θ)
    q_next = quaternion_multiply(q_n, exp_map_q(z_next[_Z_THETA]))

    y_next = np.concatenate([z_next[_R], z_next[_V], q_next, z_next[_W]])

    return VehicleState.from_flat(
        y_next,
        mass=mass,
        time=t_n + dt,
        normalize_quaternion=False,   # unit by construction (Lie update)
        eta=z_next[i_eta] if n_m else None,
        eta_dot=z_next[i_etad] if n_m else None,
    )


# ---------------------------------------------------------------------------
# Derivative builder helpers (used in tests and by the pipeline)
# ---------------------------------------------------------------------------

def build_translational_deriv(
    force_eci: np.ndarray,
    torque_body: np.ndarray,
    inertia_tensor_body: np.ndarray,
) -> DerivFn:
    """
    Construct a closed-form derivative function for the full 13D state ODE.

    This factory captures the current tick's force and torque tensors into
    a closure. The pipeline calls this once per tick, after stages 3–9 have
    accumulated F and τ, then passes the resulting callable to
    ``integrate_state``.

    Parameters
    ----------
    force_eci : ndarray, shape (3,), float64
        Net external force vector expressed in the ECI frame [N].
        (The physics engine accumulates forces in Body Frame and rotates
        them to ECI before passing here.)
    torque_body : ndarray, shape (3,), float64
        Net external torque vector expressed in the Body Frame [N·m].
    inertia_tensor_body : ndarray, shape (3, 3), float64
        Vehicle inertia tensor [kg·m²] expressed in the Body Frame,
        evaluated at the current CoM. Must be symmetric positive-definite.

    Returns
    -------
    deriv_fn : callable (y, t) → ẏ, both ndarray shape (13,)

    ODE right-hand side
    -------------------
    y   = [r(3), v(3), q(4), ω(3)]

    ṙ   = v                                      (indices 0:3 → 3:6)
    v̇   = F_eci / m                              (indices 3:6)
    q̇   = ½ · Ξ(q) · ω                          (indices 6:10)
    ω̇   = I⁻¹ · (τ − ω × (I · ω))              (indices 10:13)
         (Euler's moment equations — gyroscopic coupling term)

    Notes
    -----
    The inertia tensor is assumed constant within one RK4 step (frozen at
    the start of the tick). This is valid when dt ≪ the timescale of mass
    depletion — a safe assumption at dt = 0.01 s for typical vehicles.
    """
    from nova.frames.transforms import xi_matrix

    # Pre-compute inertia inverse once (symmetric → no LU needed, but
    # np.linalg.inv handles the general case correctly)
    I     = inertia_tensor_body.astype(np.float64)
    I_inv = np.linalg.inv(I)

    # Capture closures as float64 copies
    F = force_eci.astype(np.float64)
    tau = torque_body.astype(np.float64)

    def deriv_fn(y: np.ndarray, t: float) -> np.ndarray:
        # Unpack state
        # r   = y[0:3]   (not needed in ṙ = v)
        v   = y[3:6]
        q   = y[6:10]
        m_  = y           # mass is NOT in y — see below
        omega = y[10:13]

        # Note: mass must be injected externally.  The deriv_fn receives
        # the flat 13-vector only. We capture mass from the calling scope
        # via `_mass` (set by integrate_state via the closure re-bind below).
        # This variable is set by `build_translational_deriv_with_mass`.
        raise NotImplementedError(
            "Use build_translational_deriv_with_mass to inject mass."
        )

    # This function is intentionally NOT the one returned — see the
    # mass-aware version below which is the actual public API.
    return deriv_fn


def build_deriv_fn(
    force_eci: np.ndarray,
    torque_body: np.ndarray,
    inertia_body: np.ndarray,
    mass: float,
    accel_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> DerivFn:
    """
    Construct the 9D ODE derivative function for one simulation tick.

    This is the function the pipeline and unit tests actually use.
    It captures all tick-constant quantities (F, τ, I, m) in a closure.

    BREAKING CHANGE (SO(3) migration): the returned function operates on the
    reduced state [r(3), v(3), ω(3)] and no longer contains q̇. Any code that
    indexed the old 13-vector (``y[6:10]`` for q, ``y[10:13]`` for ω) must be
    updated: ω is now ``y[6:9]``.

    Parameters
    ----------
    force_eci : ndarray, shape (3,)
        Net force in ECI frame [N].
    torque_body : ndarray, shape (3,)
        Net torque in Body Frame [N·m].
    inertia_body : ndarray, shape (3, 3)
        Inertia tensor in Body Frame [kg·m²].
    mass : float
        Vehicle mass this tick [kg].
    accel_fn : optional position-dependent acceleration [m/s²] (e.g. gravity), evaluated at every RK4 sub-stage.

    Returns
    -------
    callable : (y: ndarray shape (9,), t: float) → ẏ ndarray shape (9,)

    ODE right-hand side
    -------------------
    y   = [r(3), v(3), ω(3)]

    ṙ   = v                                      (indices 0:3)
    v̇   = F_eci / m  (+ accel_fn(r))             (indices 3:6)
    ω̇   = I⁻¹ (τ − ω × (I ω))                   (indices 6:9)
    """
    F     = np.asarray(force_eci,    dtype=np.float64)
    tau   = np.asarray(torque_body,  dtype=np.float64)
    I     = np.asarray(inertia_body, dtype=np.float64)
    I_inv = np.linalg.inv(I)
    m     = float(mass)

    def deriv_fn(y: np.ndarray, t: float) -> np.ndarray:
        # Slice state
        v     = y[_V]
        omega = y[_W]

        # ṙ = v
        r_dot = v

        # v̇ = F / m  (+ position-dependent acceleration re-evaluated per RK4 sub-stage)
        v_dot = F / m
        if accel_fn is not None:
            v_dot = v_dot + accel_fn(y[_R])

        # ω̇ = I⁻¹ (τ − ω × (I ω))
        I_omega   = I @ omega                        # (3,)
        gyro_term = np.cross(omega, I_omega)         # (3,)
        omega_dot = I_inv @ (tau - gyro_term)        # (3,)

        return np.concatenate([r_dot, v_dot, omega_dot])

    return deriv_fn


# ---------------------------------------------------------------------------
# Multi-step propagation (convenience — used in validation tests)
# ---------------------------------------------------------------------------

def propagate(
    deriv_fn_factory: Callable[[VehicleState], DerivFn],
    initial_state: VehicleState,
    duration: float,
    dt: float,
    modal_factory: Optional[Callable[[VehicleState], ModalParams]] = None,
) -> list[VehicleState]:
    """
    Propagate a VehicleState forward by ``duration`` seconds using RK4.

    At each step a fresh derivative function is constructed via
    ``deriv_fn_factory(current_state)`` — this allows the factory to
    re-evaluate forces based on the latest state (e.g. gravity at new
    position).

    Parameters
    ----------
    deriv_fn_factory : callable (VehicleState) → DerivFn
        Returns the ODE right-hand side for the given state.
    initial_state : VehicleState
        Starting state.
    duration : float
        Total integration time [s].
    dt : float
        Fixed timestep [s]. ``duration / dt`` must be a reasonable integer.
    modal_factory : callable (VehicleState) → ModalParams, optional
        Per-step modal coefficients (e.g. re-evaluate the ModeSchedule at the
        current propellant mass). Required if ``initial_state.n_modes > 0``.

    Returns
    -------
    list of VehicleState
        Trajectory including the initial state and all subsequent steps.
        Length = floor(duration / dt) + 1.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt!r}")
    if duration <= 0.0:
        raise ValueError(f"duration must be > 0, got {duration!r}")

    n_steps = int(round(duration / dt))
    trajectory: list[VehicleState] = [initial_state]
    state = initial_state

    for _ in range(n_steps):
        fn = deriv_fn_factory(state)
        modal = modal_factory(state) if modal_factory is not None else None
        state = integrate_state(fn, state, dt, modal=modal)
        trajectory.append(state)

    return trajectory