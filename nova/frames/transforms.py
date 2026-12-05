"""
nova.frames.transforms
======================
All coordinate frame transformation matrices for Project NOVA.

Four reference frames are implemented, with explicit documented
transformations between every adjacent pair:

  ECI  ──T_ECI_to_ECEF──▶  ECEF  ──T_ECEF_to_ENU──▶  ENU  ──T_ENU_to_body──▶  Body

Every transformation function returns a (3, 3) float64 NumPy array
representing the rotation matrix **T** such that:

    v_B = T_A_to_B @ v_A

All inverse transformations are the matrix transpose (all rotation matrices
are orthogonal: T⁻¹ = Tᵀ), verified within TRANSFORM_IDENTITY_TOL.

Angle convention
----------------
All angles are in RADIANS. No function accepts degrees. If you have
degrees, multiply by ``nova.core.constants.DEG_TO_RAD`` before calling.

Quaternion convention
---------------------
q = (q0, q1, q2, q3) — scalar part first (Hamilton convention).
‖q‖ = 1 is assumed; no internal renormalisation is performed here.

Attitude kinematics are q̇ = ½ · q ⊗ (0, ω_body) (right-multiplication by
the body-frame rate; identical to ½ · Ξ(q) · ω_body). Section 8 provides the
SO(3) helpers (hat_map, exp_map_q, quaternion_multiply, quaternion_conjugate)
used to advance q on the manifold instead of integrating q̇ in ℝ⁴.

Frame axis conventions
----------------------
ECI:   X → vernal equinox, Z → north celestial pole, Y completes RH
ECEF:  X → prime meridian/equator, Z → north pole, Y completes RH
ENU:   X → East, Y → North, Z → Up  (local tangent plane)
Body:  X → forward (longitudinal), Y → right (lateral), Z → down (normal)
       Right-hand NED-aligned body frame.

References
----------
- Vallado, "Fundamentals of Astrodynamics and Applications", 4th ed., §3
- Stevens & Lewis, "Aircraft Control and Simulation", §2
- Titterton & Weston, "Strapdown Inertial Navigation Technology", §3
"""

from __future__ import annotations

import math
import numpy as np

from nova.core.constants import (
    EARTH_OMEGA,
    TRANSFORM_IDENTITY_TOL,
)

# ---------------------------------------------------------------------------
# Type alias (for clarity in signatures)
# ---------------------------------------------------------------------------

DCM = np.ndarray   # Direction Cosine Matrix: shape (3, 3), dtype float64


# ---------------------------------------------------------------------------
# 1. ECI → ECEF   T(t)
# ---------------------------------------------------------------------------

def T_ECI_to_ECEF(time: float, omega: float = EARTH_OMEGA) -> DCM:
    """
    Rotation matrix from Earth-Centred Inertial (ECI) to
    Earth-Centred Earth-Fixed (ECEF) frame.

    The ECEF frame rotates about the ECI Z-axis with angular velocity
    ``omega`` [rad s⁻¹]. The rotation angle θ = omega · t increases
    eastward (right-hand rule about +Z).

    Parameters
    ----------
    time : float
        Elapsed simulation time [s]. t=0 assumes ECI and ECEF are aligned
        (Greenwich sidereal time = 0 at epoch; sufficient for relative
        trajectory analysis — absolute GAST alignment handled by the
        orbital initialiser).
    omega : float
        Planetary rotation rate [rad s⁻¹]. Defaults to Earth's sidereal
        rotation rate (7.292 115 × 10⁻⁵ rad s⁻¹).

    Returns
    -------
    DCM : ndarray, shape (3, 3), dtype float64

    Matrix definition
    -----------------
    θ = omega · t

    T_ECI→ECEF = ⎡  cos θ   sin θ   0 ⎤
                 ⎢ −sin θ   cos θ   0 ⎥
                 ⎣   0        0     1 ⎦

    Note: some texts define this as the *transpose* (ECI components
    expressed in ECEF). Here we follow the active rotation convention:
    apply this matrix to an ECI vector to get the ECEF vector.
    """
    theta = omega * time
    c, s = math.cos(theta), math.sin(theta)
    return np.array([
        [ c,  s,  0.0],
        [-s,  c,  0.0],
        [ 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def T_ECEF_to_ECI(time: float, omega: float = EARTH_OMEGA) -> DCM:
    """
    Inverse of T_ECI_to_ECEF — rotate ECEF vector to ECI.

    Mathematically: T_ECEF→ECI = T_ECI→ECEF(t)ᵀ
    """
    return T_ECI_to_ECEF(time, omega).T


# ---------------------------------------------------------------------------
# 2. ECEF → ENU   T(λ, φ)
# ---------------------------------------------------------------------------

def T_ECEF_to_ENU(longitude_rad: float, latitude_rad: float) -> DCM:
    """
    Rotation matrix from ECEF to local East-North-Up (ENU) frame.

    The ENU frame is tangent to the planet ellipsoid at the point defined
    by (longitude, latitude). It is standard for launch-pad and
    atmospheric-flight operations.

    Parameters
    ----------
    longitude_rad : float
        Geodetic longitude λ [rad], positive east of prime meridian.
    latitude_rad : float
        Geodetic latitude φ [rad], positive north of equator.

    Returns
    -------
    DCM : ndarray, shape (3, 3), dtype float64

    Matrix definition
    -----------------
    λ = longitude,  φ = latitude

    T_ECEF→ENU = ⎡  −sin λ            cos λ            0      ⎤
                 ⎢  −sin φ cos λ      −sin φ sin λ     cos φ   ⎥
                 ⎣   cos φ cos λ       cos φ sin λ     sin φ   ⎦

    Row 0 = East unit vector expressed in ECEF
    Row 1 = North unit vector expressed in ECEF
    Row 2 = Up unit vector expressed in ECEF

    This transforms an ECEF column vector [x, y, z]ᵀ to ENU
    [East, North, Up]ᵀ.
    """
    lam = longitude_rad    # λ
    phi = latitude_rad     # φ

    sl, cl = math.sin(lam), math.cos(lam)
    sp, cp = math.sin(phi), math.cos(phi)

    return np.array([
        [      -sl,        cl,    0.0],
        [-sp * cl,  -sp * sl,    cp ],
        [ cp * cl,   cp * sl,    sp ],
    ], dtype=np.float64)


def T_ENU_to_ECEF(longitude_rad: float, latitude_rad: float) -> DCM:
    """
    Inverse of T_ECEF_to_ENU — rotate ENU vector to ECEF.

    Mathematically: T_ENU→ECEF = T_ECEF→ENU(λ, φ)ᵀ
    """
    return T_ECEF_to_ENU(longitude_rad, latitude_rad).T


# ---------------------------------------------------------------------------
# 3. Body ↔ ENU   R(q)  via unit quaternion
# ---------------------------------------------------------------------------

def T_body_to_ENU(quaternion: np.ndarray) -> DCM:
    """
    Direction Cosine Matrix (DCM) rotating the vehicle Body Frame to the
    local ENU frame (Body → ENU), derived from a unit quaternion.

    Under the documented Hamilton convention (R(p ⊗ q) = R(p) R(q),
    q̇ = ½ q ⊗ (0, ω_body), ZYX Euler R = Rz(ψ) Ry(θ) Rx(φ)), R(q) maps
    Body-frame vectors into the local ENU reference frame:
      v_ENU = T_body_to_ENU(q) @ v_body

    Parameters
    ----------
    quaternion : ndarray, shape (4,), dtype float64
        Unit quaternion (q0, q1, q2, q3) — scalar-first Hamilton convention.
        ‖q‖ must equal 1.0 (not enforced here; enforced by VehicleState).

    Returns
    -------
    DCM : ndarray, shape (3, 3), dtype float64

    Matrix definition
    -----------------
    q = (q0, q1, q2, q3)

    R(q) = ⎡ 1−2(q2²+q3²)    2(q1q2−q0q3)    2(q1q3+q0q2) ⎤
           ⎢ 2(q1q2+q0q3)   1−2(q1²+q3²)     2(q2q3−q0q1) ⎥
           ⎣ 2(q1q3−q0q2)    2(q2q3+q0q1)   1−2(q1²+q2²) ⎦

    This is the standard Shepperd/Diebel DCM from a Hamilton unit quaternion.
    """
    q = quaternion.astype(np.float64)
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]

    q0q0, q1q1, q2q2, q3q3 = q0*q0, q1*q1, q2*q2, q3*q3
    q0q1, q0q2, q0q3       = q0*q1, q0*q2, q0*q3
    q1q2, q1q3, q2q3       = q1*q2, q1*q3, q2*q3

    return np.array([
        [1.0 - 2.0*(q2q2 + q3q3),  2.0*(q1q2 - q0q3),  2.0*(q1q3 + q0q2)],
        [      2.0*(q1q2 + q0q3),  1.0 - 2.0*(q1q1 + q3q3),  2.0*(q2q3 - q0q1)],
        [      2.0*(q1q3 - q0q2),  2.0*(q2q3 + q0q1),  1.0 - 2.0*(q1q1 + q2q2)],
    ], dtype=np.float64)


def T_ENU_to_body(quaternion: np.ndarray) -> DCM:
    """
    Inverse of T_body_to_ENU — rotate local ENU vector to Body Frame (ENU → Body).

    Mathematically: T_ENU→Body = T_Body→ENU(q)ᵀ = R(q)ᵀ = R(q⁻¹)
    """
    return T_body_to_ENU(quaternion).T


# ---------------------------------------------------------------------------
# 4. Composed transformations (ECI → Body and inverses)
# ---------------------------------------------------------------------------

def T_ECI_to_body(
    quaternion: np.ndarray,
    longitude_rad: float,
    latitude_rad: float,
    time: float,
    omega: float = EARTH_OMEGA,
) -> DCM:
    """
    Full ECI → Body frame transformation (composed product).

    T_ECI→Body = T_ENU→Body(q) @ T_ECEF→ENU(λ, φ) @ T_ECI→ECEF(t)

    Parameters
    ----------
    quaternion : ndarray, shape (4,)
        Vehicle attitude quaternion in ENU frame (scalar-first).
    longitude_rad : float
        Surface longitude of reference point [rad].
    latitude_rad : float
        Surface latitude of reference point [rad].
    time : float
        Elapsed simulation time [s].
    omega : float
        Planet rotation rate [rad s⁻¹].

    Returns
    -------
    DCM : ndarray, shape (3, 3), dtype float64
    """
    R_eci_to_ecef = T_ECI_to_ECEF(time, omega)
    R_ecef_to_enu = T_ECEF_to_ENU(longitude_rad, latitude_rad)
    R_enu_to_body = T_ENU_to_body(quaternion)
    return R_enu_to_body @ R_ecef_to_enu @ R_eci_to_ecef


def T_body_to_ECI(
    quaternion: np.ndarray,
    longitude_rad: float,
    latitude_rad: float,
    time: float,
    omega: float = EARTH_OMEGA,
) -> DCM:
    """
    Full Body → ECI frame transformation.

    T_Body→ECI = T_ECI→Body(...)ᵀ
    """
    return T_ECI_to_body(quaternion, longitude_rad, latitude_rad, time, omega).T


# ---------------------------------------------------------------------------
# 5. Quaternion kinematics matrix Ξ(q)
# ---------------------------------------------------------------------------

def xi_matrix(quaternion: np.ndarray) -> np.ndarray:
    """
    The 4×3 quaternion kinematic matrix Ξ(q) used in the attitude ODE:

        dq/dt = ½ · Ξ(q) · ω_body

    where ω_body = [p, q, r]ᵀ is the angular velocity in the Body Frame.

    Parameters
    ----------
    quaternion : ndarray, shape (4,)
        Unit quaternion (q0, q1, q2, q3), scalar-first.

    Returns
    -------
    Xi : ndarray, shape (4, 3), dtype float64

    Matrix definition
    -----------------
              ⎡ −q1   −q2   −q3 ⎤
    Ξ(q) =   ⎢  q0   −q3    q2 ⎥
              ⎢  q3    q0   −q1 ⎥
              ⎣ −q2    q1    q0 ⎦

    Reference: Diebel (2006), "Representing Attitude", §5.4
    """
    q = quaternion.astype(np.float64)
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]

    return np.array([
        [-q1, -q2, -q3],
        [ q0, -q3,  q2],
        [ q3,  q0, -q1],
        [-q2,  q1,  q0],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. Euler angles ↔ quaternion (display use only — NOT used internally)
# ---------------------------------------------------------------------------

def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Convert ZYX Tait-Bryan Euler angles to a unit quaternion.

    Rotation order: yaw (ψ) first, then pitch (θ), then roll (φ).
    This is the standard aerospace ZYX 3-2-1 sequence.

    Parameters
    ----------
    roll : float   [rad]  φ — rotation about X_body
    pitch : float  [rad]  θ — rotation about Y_body
    yaw : float    [rad]  ψ — rotation about Z_body

    Returns
    -------
    q : ndarray, shape (4,), dtype float64, ‖q‖ = 1
        (q0, q1, q2, q3) — scalar-first.

    WARNING: Euler angles suffer from gimbal lock at pitch = ±90°.
    This function is provided for initial condition setup and display
    only. The integrator operates exclusively on quaternions.
    """
    cr, sr = math.cos(roll  * 0.5), math.sin(roll  * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw   * 0.5), math.sin(yaw   * 0.5)

    q0 = cr*cp*cy + sr*sp*sy
    q1 = sr*cp*cy - cr*sp*sy
    q2 = cr*sp*cy + sr*cp*sy
    q3 = cr*cp*sy - sr*sp*cy

    return np.array([q0, q1, q2, q3], dtype=np.float64)


def quaternion_to_euler(quaternion: np.ndarray) -> tuple[float, float, float]:
    """
    Convert a unit quaternion to ZYX Tait-Bryan Euler angles.

    Returns
    -------
    (roll, pitch, yaw) : tuple of float, all in [rad]

    WARNING: Gimbal lock occurs at pitch = ±π/2. Output is undefined there.
    For display use only — never feed these back into the integrator.
    """
    q = quaternion.astype(np.float64)
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]

    # Roll (φ)
    sinr_cosp = 2.0 * (q0*q1 + q2*q3)
    cosr_cosp = 1.0 - 2.0 * (q1*q1 + q2*q2)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (θ) — clamp for numerical safety at gimbal lock
    sinp = 2.0 * (q0*q2 - q3*q1)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    # Yaw (ψ)
    siny_cosp = 2.0 * (q0*q3 + q1*q2)
    cosy_cosp = 1.0 - 2.0 * (q2*q2 + q3*q3)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


# ---------------------------------------------------------------------------
# 7. Validation utility
# ---------------------------------------------------------------------------

def assert_dcm_orthogonal(dcm: DCM, name: str = "DCM") -> None:
    """
    Assert that a DCM is orthogonal: ‖T @ Tᵀ − I‖_F ≤ TRANSFORM_IDENTITY_TOL.

    Raises
    ------
    AssertionError if the Frobenius norm of (T @ Tᵀ − I₃) exceeds tolerance.
    """
    residual = dcm @ dcm.T - np.eye(3, dtype=np.float64)
    frob = float(np.linalg.norm(residual, "fro"))
    assert frob <= TRANSFORM_IDENTITY_TOL, (
        f"{name} orthogonality check failed: "
        f"‖T·Tᵀ − I‖_F = {frob:.3e} > {TRANSFORM_IDENTITY_TOL:.3e}"
    )


# ---------------------------------------------------------------------------
# 8. SO(3) / unit-quaternion Lie-group helpers
# ---------------------------------------------------------------------------
#
# Kinematic convention (identical to Ξ(q) in Section 5):
#
#     q̇ = ½ · q ⊗ (0, ω_body) = ½ · Ξ(q) · ω_body
#
# For a body-frame rate that is CONSTANT over a step dt, the exact solution is
#
#     q(t + dt) = q(t) ⊗ exp_map_q(ω_body · dt)
#
# i.e. the rotation increment is composed on the RIGHT (body-frame increment).
# Because exp_map_q returns a unit quaternion by construction (cos² + sin² = 1)
# and the Hamilton product of two unit quaternions is a unit quaternion, this
# update preserves ‖q‖ = 1 exactly in exact arithmetic: there is NO
# truncation-induced norm drift (unlike integrating q̇ in ℝ⁴ with RK4).
#
# Rounding error is a different matter and is NOT eliminated. Measured
# (float64, dt = 0.01): with time-varying ω the norm random-walks (~1e-14 after
# 10⁵ steps), but with a STEADY rate the same rounding repeats every step and
# the norm drifts LINEARLY at ~5–10 × 10⁻¹⁸ per step (≈1e-12 after 10⁵ steps,
# ≈1e-9 after 10⁸). That is negligible for an ascent, but it is not zero —
# long coasts with a steady roll rate should not assume ‖q‖ stays at 1.

#: Rotation angle [rad] at or below which ``exp_map_q`` evaluates truncated
#: Taylor series instead of the closed form. The closed form is not unstable
#: here (sin(h)/h is accurate for any h ≠ 0), but it divides by the angle, so
#: an explicit branch is needed to handle the zero-rotation limit exactly.
EXP_MAP_SMALL_ANGLE: float = 1.0e-5


def hat_map(omega: np.ndarray) -> np.ndarray:
    """
    Hat operator ω ↦ ω̂ ∈ 𝔰𝔬(3): the skew-symmetric matrix with ω̂ v = ω × v.

    Parameters
    ----------
    omega : ndarray, shape (3,)
        Vector (ωx, ωy, ωz).

    Returns
    -------
    ndarray, shape (3, 3), dtype float64

    Matrix definition
    -----------------
    ω̂ = ⎡  0   −ωz    ωy ⎤
         ⎢  ωz    0   −ωx ⎥
         ⎣ −ωy   ωx     0 ⎦

    Raises
    ------
    ValueError if ``omega`` does not have shape (3,).
    """
    w = np.asarray(omega, dtype=np.float64)
    if w.shape != (3,):
        raise ValueError(f"hat_map expects shape (3,), got {w.shape}")
    wx, wy, wz = w[0], w[1], w[2]
    return np.array([
        [0.0, -wz,  wy],
        [ wz, 0.0, -wx],
        [-wy,  wx, 0.0],
    ], dtype=np.float64)


def quaternion_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    Hamilton product p ⊗ q of two scalar-first quaternions.

    Composition semantics (active rotations, consistent with R(q) in
    Section 3):  R(p ⊗ q) = R(p) · R(q).  The product is NOT commutative.

    Parameters
    ----------
    p, q : ndarray, shape (4,)
        Quaternions (q0, q1, q2, q3), scalar-first. Not required to be unit.

    Returns
    -------
    ndarray, shape (4,), dtype float64

    Definition
    ----------
    (p0, p⃗) ⊗ (q0, q⃗) = ( p0 q0 − p⃗·q⃗ ,  p0 q⃗ + q0 p⃗ + p⃗ × q⃗ )

    Raises
    ------
    ValueError if either argument does not have shape (4,).
    """
    a = np.asarray(p, dtype=np.float64)
    b = np.asarray(q, dtype=np.float64)
    if a.shape != (4,) or b.shape != (4,):
        raise ValueError(
            f"quaternion_multiply expects two (4,) arrays, got {a.shape} and {b.shape}"
        )
    p0, p1, p2, p3 = a[0], a[1], a[2], a[3]
    q0, q1, q2, q3 = b[0], b[1], b[2], b[3]
    return np.array([
        p0*q0 - p1*q1 - p2*q2 - p3*q3,
        p0*q1 + p1*q0 + p2*q3 - p3*q2,
        p0*q2 - p1*q3 + p2*q0 + p3*q1,
        p0*q3 + p1*q2 - p2*q1 + p3*q0,
    ], dtype=np.float64)


def quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    """
    Quaternion conjugate (q0, −q1, −q2, −q3). For a unit quaternion this is
    the inverse: q ⊗ q* = (1, 0, 0, 0).
    """
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"quaternion_conjugate expects shape (4,), got {q.shape}")
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def exp_map_q(rotation_vector: np.ndarray) -> np.ndarray:
    """
    Exponential map 𝔰𝔬(3) → S³: rotation vector φ ↦ unit quaternion Δq.

    φ = θ·n̂ encodes a rotation by angle θ = ‖φ‖ about unit axis n̂. For a
    body-frame rate ω held over a step dt, pass φ = ω·dt.

    Parameters
    ----------
    rotation_vector : ndarray, shape (3,)
        Rotation vector φ [rad]. Any magnitude is accepted. For ‖φ‖ > 2π the
        result continues smoothly on the double cover (e.g. ‖φ‖ = 2π gives
        (−1, 0, 0, 0)); it is NOT wrapped, so successive increments compose
        continuously — q and −q are the same physical attitude.

    Returns
    -------
    ndarray, shape (4,), dtype float64, ‖Δq‖ = 1 to rounding error.

    Definition
    ----------
    θ = ‖φ‖,  h = θ/2

    θ > EXP_MAP_SMALL_ANGLE :  Δq = ( cos h ,  φ · sin h / θ )
    otherwise (Taylor):        Δq = ( 1 − h²/2 + h⁴/24 ,  ½ φ · (1 − h²/6 + h⁴/120) )

    The series keeps the sinc correction on the vector part, which the
    leading-order form ``(1 − θ²/8, φ/2)`` drops (relative error θ²/24).

    Raises
    ------
    ValueError if ``rotation_vector`` does not have shape (3,).
    """
    phi = np.asarray(rotation_vector, dtype=np.float64)
    if phi.shape != (3,):
        raise ValueError(f"exp_map_q expects shape (3,), got {phi.shape}")

    px, py, pz = float(phi[0]), float(phi[1]), float(phi[2])
    angle = math.sqrt(px*px + py*py + pz*pz)
    half = 0.5 * angle

    if angle > EXP_MAP_SMALL_ANGLE:
        w = math.cos(half)
        k = math.sin(half) / angle          # vector part = φ · sin(h)/θ
    else:
        h2 = half * half
        w = 1.0 - h2 * (0.5 - h2 / 24.0)                 # cos h
        k = 0.5 * (1.0 - h2 * (1.0 / 6.0 - h2 / 120.0))  # ½ · sinc h

    return np.array([w, k * px, k * py, k * pz], dtype=np.float64)