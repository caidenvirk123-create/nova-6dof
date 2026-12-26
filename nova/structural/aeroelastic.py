"""
nova.structural.aeroelastic
===========================
Two-way aeroelastic + TVC coupling, IMU flex pickup and bending-stress evaluation
(v3.0.0, Stage 3). Builds on beam_model (Stage 1) and the modal integrator hooks (Stage 2).

SIGN CONVENTIONS (read first)
-----------------------------
Body frame: X forward, Y right, Z down (as in aerodynamics.py / propulsion.py).
Beam coordinate x runs aft -> fore (x = 0 nozzle plane, x = L nose tip), so
    x_body = x_beam - x_cg.

PITCH-PLANE ONLY. The VehicleState carries ONE set of modal coordinates, so Stage 3 models
bending in the body X-Z (pitch) plane. Yaw-plane bending would need a second set (η_y, η̇_y)
in the state; nothing here pretends otherwise.

    w(x)     = Σ φ_i(x) η_i      positive toward -Z_body (UP).  (beam_model fixes w_tip(L) > 0
                                  per mode, so η_i > 0  <=>  nose tip moves up in mode i.)
    θ(x)     = Σ φ'_i(x) η_i     = dw/dx = right-handed rotation about +Y_body (nose-UP positive).
                                  This is the SAME sense as propulsion.py's gimbal-pitch matrix
                                  R_y(+a) x̂ = (cos a, 0, -sin a), so a structural slope at the
                                  nozzle simply ADDS to the gimbal pitch angle.
    κ(x)     = Σ φ''_i(x) η_i
    IMU rate = q_rigid + Σ φ'_i(x_IMU) η̇_i    (pitch gyro, about +Y)
    Normal load f(x) [N/m] and point forces are positive UP (-Z_body).
    Moment about +Y is positive nose-up: a positive (up) force ahead of the CG gives M_y > 0.

LOCAL INCIDENCE (quasi-static strip theory)
-------------------------------------------
    α_loc(x) = α_0 − q_rate (x − x_cg)/V + θ(x) − ẇ(x)/V
                 rigid     pitch-rate plunge     flex slope   flex plunge (aero damping)
    f(x)     = q_∞ c'(x) α_loc(x)            c'(x) [m] = (dN/dα per unit length)/q_∞  (AeroLoadModel)

MODAL PROJECTION (mass-normalised φ, so modal mass = 1 and η has units kg^½·m)
-------------------------------------------------------------------------------
    Q_i = ∫ φ_i f dx + φ_i(x_noz) F_lat,   F_lat = −(thrust vector)_z  (up positive)
        = q_∞ [ g_i α_0 − h_i q_rate/V + Σ_j A_ij η_j − d Σ_j B_ij η̇_j/V ] + φ_i(x_noz) F_lat
    g_i = ∫c'φ_i, h_i = ∫c'(x−x_cg)φ_i, A_ij = ∫c'φ_iφ'_j, B_ij = ∫c'φ_iφ_j   (d = 0/1 flag)
    Quadrature: 4-point Gauss–Legendre per element -> exact for the piecewise-cubic Hermite
    shapes against a density that is linear within each element.

RIGID-BODY REACTION (mean axes; only the flex-induced INCREMENT is added to the rigid model,
so with η = η̇ = 0 the rigid forces/torques are exactly the pre-existing ones)
-------------------------------------------------------------------------------
    ΔN   = q_∞ ( Σ s_j η_j − d Σ g_j η̇_j/V ),     s_j = ∫c'φ'_j          -> ΔF_z = −ΔN
    ΔM_y = q_∞ ( Σ r_j η_j − d Σ h_j η̇_j/V ),     r_j = ∫c'(x−x_cg)φ'_j
    thrust: F(θ) = T · R_z(γ) R_y(g + θ_noz) n̂,   ΔF = F(θ) − F(0)
            ΔM = (r_noz + δ) × F(θ) − r_noz × F(0),  δ = (0, 0, −w_noz)   (nozzle displacement)

Pass these to ``ModalParams(generalized_force=…, rigid_coupling=…)`` (Stage-3 integrator hook).

NOT MODELLED (each is first-order for a real launch vehicle — see the hand-off notes):
  * mode-DISPLACEMENT stress only (modal truncation underpredicts internal loads; rigid-body
    inertia-relief bending, axial thrust/drag compression and buckling are absent),
  * thrust-induced geometric stiffness / follower-force effects, propellant slosh,
  * unsteady aerodynamics (quasi-steady strip theory), transonic CNα variation, shear/rotary
    inertia, yaw-plane bending, nozzle-actuator dynamics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from nova.physics.integrator import ModalParams
from nova.physics.propulsion import _gimbal_direction
from nova.structural.beam_model import BendingModes, FreeFreeBeam

__all__ = [
    "AeroelasticError", "AeroLoadModel", "StructuralSections", "StructuralLimits",
    "BendingStressReport", "FlexShapes", "FlexModeTable", "FlightCondition",
    "ThrustCondition", "AeroelasticConfig", "TickCoupling", "FlexDiagnostics", "FlexCoupler",
    "flex_fields", "imu_sensed_rates", "evaluate_bending_stress",
    "DEFAULT_YIELD_STRESS_PA", "DEFAULT_SAFETY_FACTOR",
]

#: PLACEHOLDER allowable: generic high-strength Al alloy yield. Set per material/joint/temper.
DEFAULT_YIELD_STRESS_PA = 3.3e8
#: PLACEHOLDER yield factor of safety (launch-vehicle yield FoS is typically 1.1-1.25).
DEFAULT_SAFETY_FACTOR = 1.25

_N_GAUSS = 4
_END_EPS = 1.0e-9           # relative inset used to read the LEFT-element value at a node


class AeroelasticError(ValueError):
    """Raised for an invalid aeroelastic definition."""


def _ro(a) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


# ---------------------------------------------------------------------------
# Stand-alone field evaluation (works with any BendingModes / full-beam solve)
# ---------------------------------------------------------------------------

def flex_fields(modes: BendingModes, eta, x_m) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (w, θ, κ) at stations x_m from modal displacements η.

    w = Σφ_iη_i [up +], θ = Σφ'_iη_i [nose-up +], κ = Σφ''_iη_i. Returns arrays shaped like
    ``x_m`` (or floats for a scalar x).
    """
    e = np.asarray(eta, dtype=np.float64)
    if e.shape != (modes.n_modes,):
        raise AeroelasticError(f"eta: expected shape ({modes.n_modes},), got {e.shape}")
    return modes.shape(x_m) @ e, modes.slope(x_m) @ e, modes.curvature(x_m) @ e


def imu_sensed_rates(omega_body, dphi_imu, eta_dot) -> np.ndarray:
    """
    Body rates as sensed by a strapped-down gyro at x_IMU: pitch channel gets + θ̇_flex(x_IMU).

        q_sensed = q_rigid + Σ φ'_i(x_IMU) η̇_i      (roll and yaw untouched: pitch-plane model)
    """
    w = np.array(omega_body, dtype=np.float64, copy=True)
    if w.shape != (3,):
        raise AeroelasticError(f"omega_body: expected shape (3,), got {w.shape}")
    d = np.asarray(dphi_imu, dtype=np.float64)
    ed = np.asarray(eta_dot, dtype=np.float64)
    if d.shape != ed.shape or d.ndim != 1:
        raise AeroelasticError(f"dphi_imu {d.shape} and eta_dot {ed.shape} must be matching 1-D arrays")
    w[1] += float(d @ ed)
    return w


# ---------------------------------------------------------------------------
# Aerodynamic loading model
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class AeroLoadModel:
    """
    Distribution c'(x) [m] of normal-force-curve slope per unit length, divided by q_∞:
    quasi-steady normal load  f(x) = q_∞ c'(x) α_loc(x)  [N/m].  Piecewise-linear in x.

    ∫c' dx = C_Nα·S_ref [m^2] and ∫c' x dx / ∫c' dx = x_CP (beam coordinate, from the nozzle).
    This is an INDEPENDENT distributed model: the rigid-body force/moment still come from
    ``compute_aero``. Calibrate (C_Nα·S_ref, x_CP) to the same vehicle or the rigid and flexible
    loads will disagree. Only the flex-induced increment is fed back to the rigid body.
    """
    x_knots_m: np.ndarray
    density_m: np.ndarray

    def __post_init__(self) -> None:
        x = np.asarray(self.x_knots_m, dtype=np.float64)
        c = np.asarray(self.density_m, dtype=np.float64)
        if x.ndim != 1 or x.size < 2 or c.shape != x.shape:
            raise AeroelasticError("AeroLoadModel: knots/density must be matching 1-D arrays (>= 2)")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(c))):
            raise AeroelasticError("AeroLoadModel: knots/density must be finite")
        if np.any(np.diff(x) <= 0.0):
            raise AeroelasticError("AeroLoadModel: knots must be strictly increasing")
        if np.any(c < 0.0):
            raise AeroelasticError("AeroLoadModel: density must be >= 0")
        object.__setattr__(self, "x_knots_m", _ro(x))
        object.__setattr__(self, "density_m", _ro(c))

    def evaluate(self, x_m) -> np.ndarray:
        """c'(x); zero outside the knot range."""
        return np.interp(x_m, self.x_knots_m, self.density_m, left=0.0, right=0.0)

    @property
    def cn_alpha_area_m2(self) -> float:
        return float(np.sum(0.5 * (self.density_m[1:] + self.density_m[:-1]) * np.diff(self.x_knots_m)))

    @property
    def x_cp_m(self) -> float:
        x, c = self.x_knots_m, self.density_m
        h = np.diff(x)
        # exact ∫ x c dx for piecewise-linear c(x)
        m1 = np.sum(h * (c[:-1] * (2 * x[:-1] + x[1:]) + c[1:] * (x[:-1] + 2 * x[1:])) / 6.0)
        n = self.cn_alpha_area_m2
        if n <= 0.0:
            raise AeroelasticError("AeroLoadModel: zero total load has no centre of pressure")
        return float(m1 / n)

    @classmethod
    def uniform(cls, length_m: float, cn_alpha_area_m2: float) -> "AeroLoadModel":
        if not (length_m > 0.0 and cn_alpha_area_m2 >= 0.0):
            raise AeroelasticError("uniform: need length > 0 and cn_alpha_area >= 0")
        c = cn_alpha_area_m2 / length_m
        return cls(np.array([0.0, length_m]), np.array([c, c]))

    @classmethod
    def linear_from_totals(cls, length_m: float, cn_alpha_area_m2: float, x_cp_m: float) -> "AeroLoadModel":
        """Linear c'(x) on [0, L] matching C_Nα·S_ref and x_CP (needs L/3 <= x_CP <= 2L/3 for c' >= 0)."""
        L, n = float(length_m), float(cn_alpha_area_m2)
        if not (L > 0.0 and n > 0.0 and 0.0 <= x_cp_m <= L):
            raise AeroelasticError("linear_from_totals: need L > 0, C_Nα·S > 0, 0 <= x_CP <= L")
        b = 12.0 * (n * x_cp_m - 0.5 * n * L) / L ** 3
        a = (n - 0.5 * b * L * L) / L
        c0, c1 = a, a + b * L
        if c0 < -1e-12 * n / L or c1 < -1e-12 * n / L:
            raise AeroelasticError(
                f"linear_from_totals: x_CP={x_cp_m:g} m is outside the range [L/3, 2L/3] a "
                f"non-negative linear load can represent; supply a piecewise-linear AeroLoadModel")
        return cls(np.array([0.0, L]), np.array([max(c0, 0.0), max(c1, 0.0)]))


# ---------------------------------------------------------------------------
# Sections and structural limits (stress)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class StructuralSections:
    """Per-ELEMENT Young's modulus E [Pa] and outer-fibre distance y_max [m] (= outer radius)."""
    e_pa: np.ndarray
    y_max_m: np.ndarray

    def __post_init__(self) -> None:
        e = np.asarray(self.e_pa, dtype=np.float64)
        y = np.asarray(self.y_max_m, dtype=np.float64)
        if e.ndim != 1 or e.shape != y.shape or e.size < 1:
            raise AeroelasticError("StructuralSections: e_pa / y_max_m must be matching 1-D arrays")
        if not (np.all(np.isfinite(e)) and np.all(e > 0.0) and np.all(np.isfinite(y)) and np.all(y > 0.0)):
            raise AeroelasticError("StructuralSections: E and y_max must be finite and > 0")
        object.__setattr__(self, "e_pa", _ro(e))
        object.__setattr__(self, "y_max_m", _ro(y))

    @classmethod
    def uniform(cls, beam: FreeFreeBeam, e_pa: float, y_max_m: float) -> "StructuralSections":
        n = beam.n_elements
        return cls(np.full(n, float(e_pa)), np.full(n, float(y_max_m)))

    @classmethod
    def from_spec(cls, spec, beam: FreeFreeBeam, rtol: float = 1e-6) -> "StructuralSections":
        """
        E and outer radius of the RocketSpec segment containing each element midpoint. The beam
        must have been built with ``FreeFreeBeam.from_spec(spec)``: EI is cross-checked.
        """
        xm = 0.5 * (beam.x_nodes_m[:-1] + beam.x_nodes_m[1:])
        segs = [spec.segment_at(float(x)) for x in xm]
        ei = np.array([s.ei_n_m2 for s in segs])
        if not np.allclose(ei, beam.ei_n_m2, rtol=rtol, atol=0.0):
            raise AeroelasticError("StructuralSections.from_spec: spec EI does not match the beam's EI")
        return cls(np.array([s.youngs_modulus_pa for s in segs]),
                   np.array([s.outer_radius_m for s in segs]))


@dataclass(frozen=True)
class StructuralLimits:
    """
    Allowable bending stress σ_allow = yield / safety_factor.
    The defaults are PLACEHOLDERS (generic Al alloy); set them for your material.
    """
    yield_stress_pa: float = DEFAULT_YIELD_STRESS_PA
    safety_factor: float = DEFAULT_SAFETY_FACTOR

    def __post_init__(self) -> None:
        for n in ("yield_stress_pa", "safety_factor"):
            v = float(getattr(self, n))
            if not (math.isfinite(v) and v > 0.0):
                raise AeroelasticError(f"{n}: must be finite and > 0 (got {v!r})")
            object.__setattr__(self, n, v)

    @property
    def allowable_pa(self) -> float:
        return self.yield_stress_pa / self.safety_factor


@dataclass(frozen=True, eq=False)
class BendingStressReport:
    """
    Stress along the beam at element end-stations (φ'' is linear within an element, so the
    element maximum is at an end).

    sigma_pa           (S,)  σ = y_max |M|/I = E y_max |κ|  (+ optional extra moment) [Pa]
    margin_of_safety   (S,)  σ_allow/σ − 1  (inf where σ = 0; < 0 means over the allowable)
    peak_sigma_pa / worst_x_m / min_margin / exceeded   summary
    """
    x_m: np.ndarray
    curvature_per_m: np.ndarray
    sigma_pa: np.ndarray
    margin_of_safety: np.ndarray
    allowable_pa: float
    peak_sigma_pa: float
    worst_x_m: float
    min_margin: float
    exceeded: bool


def evaluate_bending_stress(x_m, kappa, e_pa, y_max_m, limits: StructuralLimits,
                            ei_n_m2=None, extra_moment_nm=None) -> BendingStressReport:
    """
    σ(x) = E(x) y_max(x) |κ(x)|. If ``extra_moment_nm`` (S,) is given (e.g. a quasi-static
    load-integrated moment) it is added to the modal moment: M = EI κ + M_extra, σ = y_max |M|/I
    = E y_max |κ + M_extra/EI|, which needs ``ei_n_m2`` (S,).
    """
    x = np.asarray(x_m, dtype=np.float64)
    k = np.asarray(kappa, dtype=np.float64)
    e = np.asarray(e_pa, dtype=np.float64)
    y = np.asarray(y_max_m, dtype=np.float64)
    if not (x.shape == k.shape == e.shape == y.shape and x.ndim == 1):
        raise AeroelasticError("evaluate_bending_stress: all station arrays must be matching 1-D")
    if extra_moment_nm is not None:
        if ei_n_m2 is None:
            raise AeroelasticError("extra_moment_nm requires ei_n_m2")
        k = k + np.asarray(extra_moment_nm, dtype=np.float64) / np.asarray(ei_n_m2, dtype=np.float64)
    sigma = e * y * np.abs(k)
    allow = limits.allowable_pa
    with np.errstate(divide="ignore"):
        margin = np.where(sigma > 0.0, allow / np.where(sigma > 0.0, sigma, 1.0) - 1.0, np.inf)
    i = int(np.argmax(sigma))
    return BendingStressReport(
        x_m=_ro(x), curvature_per_m=_ro(k), sigma_pa=_ro(sigma), margin_of_safety=_ro(margin),
        allowable_pa=allow, peak_sigma_pa=float(sigma[i]), worst_x_m=float(x[i]),
        min_margin=float(np.min(margin)), exceeded=bool(np.any(sigma > allow)))


# ---------------------------------------------------------------------------
# Mode table with full-beam shapes on load / stress stations
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FlexShapes:
    """Modal data at one propellant fraction (all arrays read-only)."""
    prop_fraction: float
    mass_kg: float
    x_cg_m: float
    omega_rad_s: np.ndarray        # (M,)
    zeta: Optional[float]
    x_q_m: np.ndarray              # (S,)  Gauss load stations
    w_q_m: np.ndarray              # (S,)  Gauss weights (element length included)
    phi_q: np.ndarray              # (S, M)
    dphi_q: np.ndarray             # (S, M)
    x_s_m: np.ndarray              # (2N,) stress stations (element start, element end)
    d2phi_s: np.ndarray            # (2N, M)
    phi_imu: np.ndarray            # (M,)
    dphi_imu: np.ndarray
    phi_nozzle: np.ndarray
    dphi_nozzle: np.ndarray

    @property
    def n_modes(self) -> int:
        return int(self.omega_rad_s.size)

    @property
    def freq_hz(self) -> np.ndarray:
        return self.omega_rad_s / (2.0 * np.pi)


class FlexModeTable:
    """
    Full-beam analogue of ``beam_model.ModeSchedule``: the beam is solved once on the same
    ln(mass)-uniform propellant grid, and φ, φ', φ'' are tabulated on load (Gauss) and stress
    stations (ModeSchedule only keeps the two control stations). Interpolation is identical to
    ModeSchedule: 1/ω² and ψ = (value)·sqrt(m_total) are interpolated linearly in f and the
    mass normalisation is restored with the exact m_total(f); signs are aligned between grid
    points. ω_i(f) therefore agrees with ModeSchedule.at(f) to rounding for the same grid.
    """

    def __init__(self, beam: FreeFreeBeam, n_modes: int = 3, n_fractions: int = 17) -> None:
        if beam.x_imu_m is None or beam.x_nozzle_m is None:
            raise AeroelasticError("FlexModeTable: beam needs x_imu_m and x_nozzle_m")
        if isinstance(n_fractions, bool) or int(n_fractions) != n_fractions or n_fractions < 2:
            raise AeroelasticError(f"n_fractions: expected an integer >= 2, got {n_fractions!r}")
        self._beam = beam
        xi, wi = np.polynomial.legendre.leggauss(_N_GAUSS)
        a = beam.x_nodes_m[:-1, None]
        h = beam.h_m[:, None]
        self._xq = (a + 0.5 * h * (xi[None, :] + 1.0)).ravel()
        self._wq = (0.5 * h * wi[None, :]).ravel()
        a1, h1 = beam.x_nodes_m[:-1], beam.h_m
        self._xs = np.stack([a1, a1 + h1 * (1.0 - _END_EPS)], axis=1).ravel()

        m_dry, m_wet = beam.total_mass_kg(0.0), beam.total_mass_kg(1.0)
        if m_wet > m_dry:
            u = np.linspace(0.0, 1.0, int(n_fractions))
            fr = (m_dry * (m_wet / m_dry) ** u - m_dry) / (m_wet - m_dry)
            fr[0], fr[-1] = 0.0, 1.0
        else:
            fr = np.linspace(0.0, 1.0, int(n_fractions))
        self._f = fr

        inv_w2, psi_q, psi_dq, psi_s, psi_st = [], [], [], [], []
        prev = None
        for f in fr:
            modes = beam.solve(n_modes, float(f))
            if prev is not None:
                if modes.n_modes != prev.n_modes:
                    raise AeroelasticError("mode count changed across the depletion grid")
                flip = np.where(np.sum(modes.phi * prev.phi, axis=0) < 0.0, -1.0, 1.0)
                modes = BendingModes(modes.x_nodes_m, modes.omega_rad_s, modes.phi * flip,
                                     modes.x_imu_m, modes.x_nozzle_m, modes.damping_ratio)
            sm = math.sqrt(beam.total_mass_kg(float(f)))
            inv_w2.append(1.0 / modes.omega_rad_s ** 2)
            psi_q.append(modes.shape(self._xq) * sm)
            psi_dq.append(modes.slope(self._xq) * sm)
            psi_s.append(modes.curvature(self._xs) * sm)
            psi_st.append(np.stack([modes.shape(beam.x_imu_m), modes.slope(beam.x_imu_m),
                                    modes.shape(beam.x_nozzle_m), modes.slope(beam.x_nozzle_m)]) * sm)
            prev = modes
        self._inv_w2 = np.asarray(inv_w2)
        self._psi_q = np.asarray(psi_q)
        self._psi_dq = np.asarray(psi_dq)
        self._psi_s = np.asarray(psi_s)
        self._psi_st = np.asarray(psi_st)
        self._zeta = beam.damping_ratio
        self._m_prop_full = float(np.sum(beam.mu_prop_kg_m * beam.h_m))

    @property
    def beam(self) -> FreeFreeBeam:
        return self._beam

    @property
    def n_modes(self) -> int:
        return int(self._inv_w2.shape[1])

    @property
    def fractions(self) -> np.ndarray:
        return self._f.copy()

    @property
    def x_stress_m(self) -> np.ndarray:
        return self._xs.copy()

    def fraction_from_mass(self, propellant_mass_kg: float) -> float:
        """f = m_prop / m_prop_loaded, clamped to [0, 1] (inf -> 1)."""
        if self._m_prop_full <= 0.0:
            raise AeroelasticError("beam carries no propellant")
        return float(np.clip(propellant_mass_kg / self._m_prop_full, 0.0, 1.0))

    def at(self, prop_fraction: float) -> FlexShapes:
        f = float(prop_fraction)
        if not np.isfinite(f):
            raise AeroelasticError("prop_fraction: must be finite")
        f = min(max(f, 0.0), 1.0)
        k = min(int(np.searchsorted(self._f, f, side="right")) - 1, self._f.size - 2)
        t = (f - self._f[k]) / (self._f[k + 1] - self._f[k])
        mass, x_cg, _ = self._beam.rigid_body_properties(f)
        inv_sm = 1.0 / math.sqrt(self._beam.total_mass_kg(f))

        def lerp(arr):
            return ((1.0 - t) * arr[k] + t * arr[k + 1]) * inv_sm

        st = lerp(self._psi_st)
        inv_w2 = (1.0 - t) * self._inv_w2[k] + t * self._inv_w2[k + 1]
        return FlexShapes(
            prop_fraction=f, mass_kg=mass, x_cg_m=x_cg, omega_rad_s=_ro(inv_w2 ** -0.5), zeta=self._zeta,
            x_q_m=_ro(self._xq), w_q_m=_ro(self._wq), phi_q=_ro(lerp(self._psi_q)),
            dphi_q=_ro(lerp(self._psi_dq)), x_s_m=_ro(self._xs), d2phi_s=_ro(lerp(self._psi_s)),
            phi_imu=_ro(st[0]), dphi_imu=_ro(st[1]), phi_nozzle=_ro(st[2]), dphi_nozzle=_ro(st[3]))


# ---------------------------------------------------------------------------
# Configuration and per-tick inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FlightCondition:
    """Tick-frozen aerodynamic condition: q_∞ [Pa], rigid α_0 [rad], airspeed V [m/s]."""
    dynamic_pressure_pa: float
    alpha_rad: float
    airspeed_m_s: float

    def __post_init__(self) -> None:
        for n in ("dynamic_pressure_pa", "alpha_rad", "airspeed_m_s"):
            if not math.isfinite(float(getattr(self, n))):
                raise AeroelasticError(f"FlightCondition.{n}: must be finite")
        if self.dynamic_pressure_pa < 0.0 or self.airspeed_m_s < 0.0:
            raise AeroelasticError("FlightCondition: q_inf and airspeed must be >= 0")


@dataclass(frozen=True)
class ThrustCondition:
    """
    Tick-frozen thrust: magnitude T [N], APPLIED gimbal angles (already clamped by
    compute_propulsion) and nominal body-frame direction n̂. F = T R_z(γ) R_y(g) n̂.
    """
    thrust_n: float
    gimbal_pitch_rad: float = 0.0
    gimbal_yaw_rad: float = 0.0
    direction_nominal_body: Tuple[float, float, float] = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for n in ("thrust_n", "gimbal_pitch_rad", "gimbal_yaw_rad"):
            if not math.isfinite(float(getattr(self, n))):
                raise AeroelasticError(f"ThrustCondition.{n}: must be finite")
        if self.thrust_n < 0.0:
            raise AeroelasticError("ThrustCondition.thrust_n must be >= 0")
        d = np.asarray(self.direction_nominal_body, dtype=np.float64)
        if d.shape != (3,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) < 1e-10:
            raise AeroelasticError("ThrustCondition.direction_nominal_body: need a finite non-zero 3-vector")
        object.__setattr__(self, "direction_nominal_body", tuple(float(v) for v in d / np.linalg.norm(d)))


@dataclass(frozen=True, eq=False)
class AeroelasticConfig:
    """
    Explicit Stage-3 switches. ``coupling_enabled=False`` reproduces Stage 2 exactly: modes
    integrate as uncoupled oscillators (Q = 0, no rigid increment, no hooks installed).

    table                     FlexModeTable (beam + station shapes vs propellant)
    aero_load                 AeroLoadModel (required iff couple_aero)
    sections / limits         stress evaluation (sections=None -> no stress report)
    couple_aero               aero loads on modes + aero flex increment on the rigid body
    couple_tvc                thrust/TVC loads on modes + thrust-line flex increment
    include_aero_damping      −ẇ/V plunge term (aerodynamic damping of the modes)
    include_nozzle_displacement   δ = (0,0,−w_noz) moment-arm term in the thrust moment
    """
    table: FlexModeTable
    aero_load: Optional[AeroLoadModel] = None
    sections: Optional[StructuralSections] = None
    limits: StructuralLimits = StructuralLimits()
    coupling_enabled: bool = True
    couple_aero: bool = True
    couple_tvc: bool = True
    include_aero_damping: bool = True
    include_nozzle_displacement: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.table, FlexModeTable):
            raise TypeError("table must be a FlexModeTable")
        if self.coupling_enabled and self.couple_aero and self.aero_load is None:
            raise AeroelasticError("couple_aero=True needs an AeroLoadModel (or set couple_aero=False)")
        if self.sections is not None and self.sections.e_pa.size != self.table.beam.n_elements:
            raise AeroelasticError("sections must have one entry per beam element")


# ---------------------------------------------------------------------------
# Tick coupling (pure callbacks for the RK4 stages)
# ---------------------------------------------------------------------------

class TickCoupling:
    """
    Everything the four RK4 stages need, frozen at tick start. ``generalized_force`` and
    ``rigid_increment`` are PURE in (t, y9, η, η̇): the Stage-2 integrator contract.
    """

    def __init__(self, shapes: FlexShapes, config: AeroelasticConfig,
                 flight: Optional[FlightCondition], thrust: Optional[ThrustCondition],
                 mass_kg: float, inertia_inv_body, r_body_to_eci, r_nozzle_body,
                 x_cg_m: Optional[float]) -> None:
        self.shapes = shapes
        self._damp = 1.0 if config.include_aero_damping else 0.0
        self._disp = config.include_nozzle_displacement
        self._m = float(mass_kg)
        self._iinv = np.asarray(inertia_inv_body, dtype=np.float64)
        self._rot = np.asarray(r_body_to_eci, dtype=np.float64)
        self._rn = np.asarray(r_nozzle_body, dtype=np.float64)
        if self._iinv.shape != (3, 3) or self._rot.shape != (3, 3) or self._rn.shape != (3,):
            raise AeroelasticError("inertia_inv_body/r_body_to_eci must be (3,3); r_nozzle_body (3,)")
        m = shapes.n_modes
        xcg = shapes.x_cg_m if x_cg_m is None else float(x_cg_m)

        self._aero = False
        if (config.couple_aero and flight is not None and flight.dynamic_pressure_pa > 0.0
                and flight.airspeed_m_s > 0.01):
            cp = config.aero_load.evaluate(shapes.x_q_m) * shapes.w_q_m
            xr = shapes.x_q_m - xcg
            ph, dph = shapes.phi_q, shapes.dphi_q
            self._g = ph.T @ cp
            self._h = ph.T @ (cp * xr)
            self._s = dph.T @ cp
            self._r = dph.T @ (cp * xr)
            self._A = ph.T @ (cp[:, None] * dph)
            self._B = ph.T @ (cp[:, None] * ph)
            self._q, self._a0, self._v = (flight.dynamic_pressure_pa, flight.alpha_rad,
                                          flight.airspeed_m_s)
            self._aero = True

        self._tvc = bool(config.couple_tvc and thrust is not None and thrust.thrust_n > 0.0)
        if self._tvc:
            self._T = thrust.thrust_n
            self._gp, self._gy = thrust.gimbal_pitch_rad, thrust.gimbal_yaw_rad
            self._n = np.asarray(thrust.direction_nominal_body, dtype=np.float64)
            self._phin, self._dphin = shapes.phi_nozzle, shapes.dphi_nozzle
        self._m_modes = m

    # ---- thrust vector with the flex slope added to the applied gimbal pitch ----
    def _thrust_vec(self, theta_noz: float) -> np.ndarray:
        return self._T * _gimbal_direction(self._n, self._gp + theta_noz, self._gy)

    @property
    def active(self) -> bool:
        return self._aero or self._tvc

    def generalized_force(self, t: float, y9: np.ndarray, eta: np.ndarray,
                          eta_dot: np.ndarray) -> np.ndarray:
        """Q_i [N·kg^-1/2] at this stage's (η, η̇, ω)."""
        q = np.zeros(self._m_modes)
        if self._aero:
            rate = float(y9[7])                                    # pitch rate q about +Y
            q += self._q * (self._g * self._a0 - self._h * rate / self._v
                            + self._A @ eta - self._damp * (self._B @ eta_dot) / self._v)
        if self._tvc:
            theta = float(self._dphin @ eta)
            q += self._phin * (-self._thrust_vec(theta)[2])        # lateral force, up positive
        return q

    def rigid_increment(self, t: float, y9: np.ndarray, eta: np.ndarray,
                        eta_dot: np.ndarray) -> np.ndarray:
        """Additive (9,) derivative [0, ΔF_eci/m, I⁻¹ ΔM_body] from flexibility alone."""
        d_f = np.zeros(3)
        d_m = np.zeros(3)
        if self._aero:
            d_n = self._q * (self._s @ eta - self._damp * (self._g @ eta_dot) / self._v)
            d_f[2] -= d_n
            d_m[1] += self._q * (self._r @ eta - self._damp * (self._h @ eta_dot) / self._v)
        if self._tvc:
            theta = float(self._dphin @ eta)
            f1 = self._thrust_vec(theta)
            f0 = self._thrust_vec(0.0)
            delta = np.array([0.0, 0.0, -float(self._phin @ eta)]) if self._disp else np.zeros(3)
            d_f += f1 - f0
            d_m += np.cross(self._rn + delta, f1) - np.cross(self._rn, f0)
        out = np.zeros(9)
        out[3:6] = (self._rot @ d_f) / self._m
        out[6:9] = self._iinv @ d_m
        return out

    def modal_params(self) -> ModalParams:
        """ModalParams for this tick (hooks installed only if there is something to couple)."""
        zeta = 0.0 if self.shapes.zeta is None else float(self.shapes.zeta)
        if not self.active:
            return ModalParams(self.shapes.omega_rad_s, zeta, 1.0)
        return ModalParams(self.shapes.omega_rad_s, zeta, 1.0,
                           generalized_force=self.generalized_force,
                           rigid_coupling=self.rigid_increment)


@dataclass(frozen=True, eq=False)
class FlexDiagnostics:
    """Per-tick bending readout for Stage 4 telemetry / HUD."""
    prop_fraction: float
    omega_rad_s: np.ndarray
    eta: np.ndarray
    eta_dot: np.ndarray
    w_nozzle_m: float
    theta_nozzle_rad: float
    w_imu_m: float
    theta_imu_rad: float
    theta_dot_imu_rad_s: float
    sensed_rates_rad_s: np.ndarray
    stress: Optional[BendingStressReport]


class FlexCoupler:
    """Owns the config; builds per-tick coupling and per-tick diagnostics."""

    def __init__(self, config: AeroelasticConfig) -> None:
        if not isinstance(config, AeroelasticConfig):
            raise TypeError("config must be an AeroelasticConfig")
        self._cfg = config

    @property
    def config(self) -> AeroelasticConfig:
        return self._cfg

    @property
    def table(self) -> FlexModeTable:
        return self._cfg.table

    @property
    def n_modes(self) -> int:
        return self._cfg.table.n_modes

    def shapes_at_mass(self, propellant_mass_kg: float) -> FlexShapes:
        return self._cfg.table.at(self._cfg.table.fraction_from_mass(propellant_mass_kg))

    def prepare_tick(self, shapes: FlexShapes, *, flight: Optional[FlightCondition],
                     thrust: Optional[ThrustCondition], mass_kg: float, inertia_inv_body,
                     r_body_to_eci, r_nozzle_body, x_cg_m: Optional[float] = None) -> ModalParams:
        """
        Frozen-per-tick ModalParams. With ``coupling_enabled=False`` this is the plain Stage-2
        oscillator (no hooks), i.e. the rigid trajectory is bit-identical to the M = 0 run.
        """
        if not self._cfg.coupling_enabled:
            zeta = 0.0 if shapes.zeta is None else float(shapes.zeta)
            return ModalParams(shapes.omega_rad_s, zeta, 1.0)
        return TickCoupling(shapes, self._cfg, flight, thrust, mass_kg, inertia_inv_body,
                            r_body_to_eci, r_nozzle_body, x_cg_m).modal_params()

    def diagnose(self, shapes: FlexShapes, eta, eta_dot, omega_body,
                 extra_moment_nm=None) -> FlexDiagnostics:
        e = np.asarray(eta, dtype=np.float64)
        ed = np.asarray(eta_dot, dtype=np.float64)
        if e.shape != (shapes.n_modes,) or ed.shape != e.shape:
            raise AeroelasticError(f"eta/eta_dot: expected shape ({shapes.n_modes},)")
        stress = None
        sec = self._cfg.sections
        if sec is not None:
            beam = self._cfg.table.beam
            el = np.arange(shapes.x_s_m.size) // 2
            stress = evaluate_bending_stress(
                shapes.x_s_m, shapes.d2phi_s @ e, sec.e_pa[el], sec.y_max_m[el], self._cfg.limits,
                ei_n_m2=beam.ei_n_m2[el], extra_moment_nm=extra_moment_nm)
        return FlexDiagnostics(
            prop_fraction=shapes.prop_fraction, omega_rad_s=shapes.omega_rad_s, eta=e.copy(),
            eta_dot=ed.copy(), w_nozzle_m=float(shapes.phi_nozzle @ e),
            theta_nozzle_rad=float(shapes.dphi_nozzle @ e), w_imu_m=float(shapes.phi_imu @ e),
            theta_imu_rad=float(shapes.dphi_imu @ e),
            theta_dot_imu_rad_s=float(shapes.dphi_imu @ ed),
            sensed_rates_rad_s=imu_sensed_rates(omega_body, shapes.dphi_imu, ed), stress=stress)