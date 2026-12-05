"""
nova.physics.integrator
=======================
Classical 4th-order Runge-Kutta (RK4) numerical integrator for the
VehicleState ODE system, with a manifold-consistent SO(3) attitude update.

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

from typing import Callable, Optional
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


# ---------------------------------------------------------------------------
# Type alias for the derivative function
# ---------------------------------------------------------------------------

#: Signature: (reduced_state: ndarray shape (9,), time: float) → ndarray shape (9,)
DerivFn = Callable[[np.ndarray, float], np.ndarray]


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
) -> VehicleState:
    """
    Advance a VehicleState by one simulation tick.

    r, v, ω are advanced with RK4 on the 9D reduced state; the attitude is
    advanced on SO(3) with the RKMK4 Lie-group update
    ``q_{n+1} = q_n ⊗ exp(Θ)`` (see module docstring). No quaternion
    renormalisation is applied.

    Parameters
    ----------
    deriv_fn : callable
        ODE right-hand side: (reduced_state, time) → reduced_deriv, both
        shape (9,), float64 — ordering [r(3), v(3), ω(3)]. Assembled by the
        pipeline from the current tick's force/torque accumulators (see
        ``build_deriv_fn``). It must NOT depend on, or return, a quaternion.
    state : VehicleState
        Current (frozen, immutable) state snapshot.
    dt : float
        Fixed simulation timestep [s].
    new_mass : float, optional
        Vehicle mass at the end of this step [kg]. If None, ``state.mass``
        is carried forward unchanged. Mass is not part of the ODE (it is
        updated by the propulsion model in Stage 9), so it is passed
        externally rather than integrated.

    Returns
    -------
    VehicleState
        New immutable state at time ``state.time + dt``.

    Raises
    ------
    ValueError
        If dt ≤ 0, or if ``deriv_fn`` does not return a shape-(9,) array
        (e.g. a legacy 13D derivative function that still carries q̇).
    """
    y_flat = state.to_flat()
    t_n    = state.time
    mass   = new_mass if new_mass is not None else state.mass

    q_n = np.array(y_flat[_FLAT_Q], dtype=np.float64)          # copy, shape (4,)

    # Reduced state [r, v, ω] augmented with the Lie-algebra increment Θ(0) = 0.
    z_n = np.concatenate([y_flat[_FLAT_RV], y_flat[_FLAT_W], np.zeros(3)])

    def augmented_deriv(z: np.ndarray, t: float) -> np.ndarray:
        d = np.asarray(deriv_fn(z[:N_STATE], t), dtype=np.float64)
        if d.shape != (N_STATE,):
            raise ValueError(
                f"deriv_fn must return shape ({N_STATE},) = [ṙ, v̇, ω̇]; got "
                f"{d.shape}. The attitude quaternion is no longer part of the "
                f"integrated state — rebuild the derivative with build_deriv_fn."
            )
        theta_dot = _rotation_increment_rate(z[N_STATE:], z[_W])
        return np.concatenate([d, theta_dot])

    # Core RK4 advance of [r, v, ω, Θ]
    z_next = rk4_step(augmented_deriv, z_n, t_n, dt)

    # Lie-group attitude update: q_{n+1} = q_n ⊗ exp(Θ)
    q_next = quaternion_multiply(q_n, exp_map_q(z_next[N_STATE:]))

    y_next = np.concatenate([z_next[_R], z_next[_V], q_next, z_next[_W]])

    return VehicleState.from_flat(
        y_next,
        mass=mass,
        time=t_n + dt,
        normalize_quaternion=False,   # unit by construction (Lie update)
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
        state = integrate_state(fn, state, dt)
        trajectory.append(state)

    return trajectory