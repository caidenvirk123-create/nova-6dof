"""
Non-uniform free-free Euler-Bernoulli beam model of the airframe (v3.0.0, Stage 1).

Formulation
-----------
The airframe is a straight beam on 0 <= x <= L (x = 0 at the nozzle plane, x = L at the nose
tip) carrying piecewise-constant bending stiffness EI(x) and dynamic linear mass

    mu(x; f) = mu_dry(x) + f * mu_prop(x),     f in [0, 1]  (propellant mass fraction)

mu is the TOTAL mass per length (shell + equipment + propellant), not the shell density rho*A:
for a launch vehicle the shell is only a few percent of the wet mass and using rho*A alone
would put the bending frequencies several times too high.

Each of the N elements is a cubic-Hermite Euler-Bernoulli element with two DoF per node,
transverse deflection w and slope theta = dw/dx. With nodal vector d = [w_0, th_0, ..., w_N, th_N]
and element length h:

    K_e = EI/h^3 * [[ 12,   6h,  -12,   6h ],      M_e = mu h/420 * [[156,   22h,   54,  -13h ],
                    [ 6h,  4h^2, -6h,  2h^2],                        [22h,  4h^2,  13h, -3h^2],
                    [-12,  -6h,   12,  -6h ],                        [54,   13h,  156,  -22h ],
                    [ 6h,  2h^2, -6h,  4h^2]]                        [-13h, -3h^2, -22h, 4h^2]]

No boundary conditions are applied (free-free), so K has the 2-D null space of rigid translation
and rigid pitch. The generalised problem K phi = omega^2 M phi is reduced with the Cholesky
factor M = C C^T to the symmetric problem (C^-1 K C^-T) y = lambda y, phi = C^-T y. The two
rigid-body modes (lambda ~ 0) are dropped and the next n_modes elastic modes are returned,
mass-normalised so phi_i^T M phi_j = delta_ij (unit modal mass; phi has units kg^-1/2).

Mode shapes, slopes and curvatures are evaluated between nodes with the Hermite interpolant.
w and w' are continuous; w'' is element-wise constant-slope (discontinuous at nodes), and at a
node the element to the RIGHT is used (the last element at x = L).

Not modelled (all lower the first bending frequency in reality): shear deformation (Timoshenko),
rotary inertia, thrust / inertial-load pre-stress, propellant slosh and tank-bulkhead
flexibility. Depletion scales propellant mass uniformly along every tank; under thrust the
liquid really settles aft and drains from the top of the column.

Determinism: numpy only, no randomness, a fixed sign convention (tip deflection w(L) > 0).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from nova.specs.rocket_spec import RocketSpec

__all__ = [
    "BeamModelError",
    "BendingModes",
    "StationModes",
    "FreeFreeBeam",
    "ModeSchedule",
]

_RIGID_REL_TOL = 1e-6        # lambda_rigid <= tol * lambda_(first-elastic candidate)
_X_REL_TOL = 1e-9            # tolerance for stations marginally outside [0, L]


class BeamModelError(ValueError):
    """Raised for an invalid beam definition or an ill-posed modal solve."""


# ---------------------------------------------------------------------------
# Hermite evaluation
# ---------------------------------------------------------------------------

def _hermite_eval(x_nodes: np.ndarray, dofs: np.ndarray, x, deriv: int) -> np.ndarray:
    """
    Evaluate the cubic-Hermite field(s) d^deriv w / dx^deriv at x.

    dofs: (2(N+1), M) nodal vectors [w_0, th_0, w_1, th_1, ...] (one column per mode).
    Returns (len(x), M), or (M,) when x is a scalar.
    """
    if deriv not in (0, 1, 2):
        raise BeamModelError(f"deriv: expected 0, 1 or 2, got {deriv!r}")
    scalar = np.ndim(x) == 0
    xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if xs.ndim != 1 or not np.all(np.isfinite(xs)):
        raise BeamModelError("x: expected a finite scalar or 1-D array")
    x0, xn = float(x_nodes[0]), float(x_nodes[-1])
    tol = _X_REL_TOL * (xn - x0)
    if np.any(xs < x0 - tol) or np.any(xs > xn + tol):
        raise BeamModelError(f"x: station outside the beam [{x0:g}, {xn:g}]")

    n_el = x_nodes.size - 1
    e = np.clip(np.searchsorted(x_nodes, xs, side="right") - 1, 0, n_el - 1)
    xa = x_nodes[e]
    h = x_nodes[e + 1] - xa
    s = np.clip((xs - xa) / h, 0.0, 1.0)
    s2, s3 = s * s, s ** 3

    if deriv == 0:
        n1 = 1.0 - 3.0 * s2 + 2.0 * s3
        n2 = h * (s - 2.0 * s2 + s3)
        n3 = 3.0 * s2 - 2.0 * s3
        n4 = h * (-s2 + s3)
    elif deriv == 1:
        n1 = (-6.0 * s + 6.0 * s2) / h
        n2 = 1.0 - 4.0 * s + 3.0 * s2
        n3 = (6.0 * s - 6.0 * s2) / h
        n4 = -2.0 * s + 3.0 * s2
    else:
        n1 = (-6.0 + 12.0 * s) / h ** 2
        n2 = (-4.0 + 6.0 * s) / h
        n3 = (6.0 - 12.0 * s) / h ** 2
        n4 = (-2.0 + 6.0 * s) / h

    out = (n1[:, None] * dofs[2 * e] + n2[:, None] * dofs[2 * e + 1]
           + n3[:, None] * dofs[2 * e + 2] + n4[:, None] * dofs[2 * e + 3])
    return out[0] if scalar else out


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class StationModes:
    """
    Modal quantities at the two control stations, one entry per elastic mode (shape (M,)).

    phi_*   : mode shape  phi_i(x)    [kg^-1/2]
    dphi_*  : slope       phi_i'(x)   [kg^-1/2 m^-1]
    d2phi_* : curvature   phi_i''(x)  [kg^-1/2 m^-2]
    The IMU pitch angle is theta_rigid + sum_i dphi_imu[i] * q_i; the gimbal / thrust-line
    deflection at the nozzle is phi_nozzle / dphi_nozzle.
    """
    omega_rad_s: np.ndarray
    zeta: Optional[float]
    phi_imu: np.ndarray
    dphi_imu: np.ndarray
    d2phi_imu: np.ndarray
    phi_nozzle: np.ndarray
    dphi_nozzle: np.ndarray
    d2phi_nozzle: np.ndarray

    @property
    def freq_hz(self) -> np.ndarray:
        return self.omega_rad_s / (2.0 * np.pi)


@dataclass(frozen=True, eq=False)
class BendingModes:
    """Elastic bending modes of a FreeFreeBeam (rigid-body modes already removed)."""
    x_nodes_m: np.ndarray            # (N+1,)
    omega_rad_s: np.ndarray          # (M,) ascending, all > 0
    phi: np.ndarray                  # (2(N+1), M) nodal [w, theta] vectors, phi^T M phi = I
    x_imu_m: Optional[float] = None
    x_nozzle_m: Optional[float] = None
    damping_ratio: Optional[float] = None

    @property
    def n_modes(self) -> int:
        return int(self.omega_rad_s.size)

    @property
    def freq_hz(self) -> np.ndarray:
        return self.omega_rad_s / (2.0 * np.pi)

    def evaluate(self, x_m, deriv: int = 0) -> np.ndarray:
        """d^deriv phi_i / dx^deriv at x: (M,) for scalar x, (len(x), M) for an array."""
        return _hermite_eval(self.x_nodes_m, self.phi, x_m, deriv)

    def shape(self, x_m) -> np.ndarray:
        return self.evaluate(x_m, 0)

    def slope(self, x_m) -> np.ndarray:
        return self.evaluate(x_m, 1)

    def curvature(self, x_m) -> np.ndarray:
        return self.evaluate(x_m, 2)

    def at_stations(self) -> StationModes:
        """phi, phi', phi'' at x_IMU and x_nozzle (requires both to be defined)."""
        if self.x_imu_m is None or self.x_nozzle_m is None:
            raise BeamModelError("x_imu_m / x_nozzle_m are not defined for this beam")
        return StationModes(
            omega_rad_s=self.omega_rad_s.copy(), zeta=self.damping_ratio,
            phi_imu=self.shape(self.x_imu_m), dphi_imu=self.slope(self.x_imu_m),
            d2phi_imu=self.curvature(self.x_imu_m),
            phi_nozzle=self.shape(self.x_nozzle_m), dphi_nozzle=self.slope(self.x_nozzle_m),
            d2phi_nozzle=self.curvature(self.x_nozzle_m))


# ---------------------------------------------------------------------------
# Mesh helper
# ---------------------------------------------------------------------------

def _allocate_elements(lengths: np.ndarray, n_total: int) -> np.ndarray:
    """
    Split n_total elements over segments ~ proportional to length, >= 1 per segment, so that
    every element lies inside one segment (exact piecewise-constant properties). Largest-
    remainder rounding, ties broken by lowest index (deterministic). Returns int counts.
    """
    n_seg = lengths.size
    n_total = max(int(n_total), n_seg)
    ideal = n_total * lengths / lengths.sum()
    counts = np.maximum(1, np.floor(ideal).astype(int))
    while counts.sum() < n_total:
        counts[int(np.argmax(ideal - counts))] += 1
    while counts.sum() > n_total:
        surplus = np.where(counts > 1, ideal - counts, np.inf)
        counts[int(np.argmin(surplus))] -= 1
    return counts


# ---------------------------------------------------------------------------
# Beam
# ---------------------------------------------------------------------------

class FreeFreeBeam:
    """
    Free-free Euler-Bernoulli beam with piecewise-constant element properties.

    Parameters (per element, length N): EI [N m^2], mu_dry [kg/m], mu_prop [kg/m].
    The propellant fraction f scales mu_prop at assembly time: mu = mu_dry + f * mu_prop.
    """

    def __init__(self, x_nodes_m: Sequence[float], ei_n_m2: Sequence[float],
                 mu_dry_kg_m: Sequence[float], mu_prop_kg_m: Optional[Sequence[float]] = None,
                 *, x_imu_m: Optional[float] = None, x_nozzle_m: Optional[float] = None,
                 damping_ratio: Optional[float] = None) -> None:
        x = np.asarray(x_nodes_m, dtype=np.float64)
        if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
            raise BeamModelError("x_nodes_m: expected >= 2 finite, strictly increasing nodes")
        n_el = x.size - 1
        ei = self._per_element("ei_n_m2", ei_n_m2, n_el)
        mu_d = self._per_element("mu_dry_kg_m", mu_dry_kg_m, n_el)
        mu_p = (np.zeros(n_el) if mu_prop_kg_m is None
                else self._per_element("mu_prop_kg_m", mu_prop_kg_m, n_el, allow_zero=True))
        if np.any(ei <= 0.0) or np.any(mu_d <= 0.0):
            raise BeamModelError("ei_n_m2 and mu_dry_kg_m must be > 0 in every element")
        if damping_ratio is not None and not (0.0 <= damping_ratio < 1.0):
            raise BeamModelError(f"damping_ratio: must be in [0, 1) (got {damping_ratio!r})")
        for name, val in (("x_imu_m", x_imu_m), ("x_nozzle_m", x_nozzle_m)):
            if val is not None and not (x[0] - 1e-9 * (x[-1] - x[0]) <= val
                                        <= x[-1] + 1e-9 * (x[-1] - x[0])):
                raise BeamModelError(f"{name}: {val!r} is outside the beam")

        self.x_nodes_m = x
        self.h_m = np.diff(x)
        self.ei_n_m2 = ei
        self.mu_dry_kg_m = mu_d
        self.mu_prop_kg_m = mu_p
        self.x_imu_m = None if x_imu_m is None else float(x_imu_m)
        self.x_nozzle_m = None if x_nozzle_m is None else float(x_nozzle_m)
        self.damping_ratio = None if damping_ratio is None else float(damping_ratio)

    @staticmethod
    def _per_element(key: str, values, n_el: int, allow_zero: bool = False) -> np.ndarray:
        a = np.asarray(values, dtype=np.float64)
        if a.shape != (n_el,) or not np.all(np.isfinite(a)):
            raise BeamModelError(f"{key}: expected {n_el} finite values, got shape {a.shape}")
        if np.any(a < 0.0) or (not allow_zero and np.any(a == 0.0)):
            raise BeamModelError(f"{key}: must be {'>= 0' if allow_zero else '> 0'}")
        return a

    # ---- constructors ----------------------------------------------------
    @classmethod
    def uniform(cls, length_m: float, ei_n_m2: float, mu_kg_m: float, n_elements: int = 40,
                **kwargs) -> "FreeFreeBeam":
        """Uniform beam (EI, mu constant); `mu_prop_kg_m` etc. may be passed as keywords."""
        n = int(n_elements)
        if n < 1:
            raise BeamModelError("n_elements: must be >= 1")
        if not (np.isfinite(length_m) and length_m > 0.0):
            raise BeamModelError("length_m: must be finite and > 0")
        x = np.linspace(0.0, float(length_m), n + 1)
        mu_prop = kwargs.pop("mu_prop_kg_m", None)
        if mu_prop is not None:
            mu_prop = np.full(n, float(mu_prop))
        return cls(x, np.full(n, float(ei_n_m2)), np.full(n, float(mu_kg_m)), mu_prop, **kwargs)

    @classmethod
    def from_spec(cls, spec: RocketSpec, n_elements: int = 60) -> "FreeFreeBeam":
        """
        Mesh a RocketSpec: spec.axial_segments() are honoured exactly (a node at every segment
        boundary), the n_elements budget is shared out ~ by length with >= 1 per segment, so the
        actual element count is max(n_elements, n_segments).
        """
        segs = spec.axial_segments()
        edges = np.asarray(spec.segment_edges_m(), dtype=np.float64)
        counts = _allocate_elements(np.diff(edges), n_elements)
        nodes = [edges[:1]]
        for a, b, c in zip(edges[:-1], edges[1:], counts):
            nodes.append(np.linspace(a, b, int(c) + 1)[1:])
        x = np.concatenate(nodes)
        rep = lambda attr: np.repeat([getattr(s, attr) for s in segs], counts)  # noqa: E731
        return cls(x, rep("ei_n_m2"), rep("mu_dry_kg_m"), rep("mu_prop_kg_m"),
                   x_imu_m=spec.x_imu_m, x_nozzle_m=spec.x_nozzle_m,
                   damping_ratio=spec.modal_damping_ratio)

    # ---- basic properties ------------------------------------------------
    @property
    def n_elements(self) -> int:
        return int(self.h_m.size)

    @property
    def n_dof(self) -> int:
        return 2 * (self.n_elements + 1)

    @property
    def length_m(self) -> float:
        return float(self.x_nodes_m[-1] - self.x_nodes_m[0])

    def _mu(self, prop_fraction: float) -> np.ndarray:
        f = float(prop_fraction)
        if not (np.isfinite(f) and 0.0 <= f <= 1.0):
            raise BeamModelError(f"prop_fraction: must be in [0, 1] (got {prop_fraction!r})")
        return self.mu_dry_kg_m + f * self.mu_prop_kg_m

    def total_mass_kg(self, prop_fraction: float = 1.0) -> float:
        return float(np.sum(self._mu(prop_fraction) * self.h_m))

    def rigid_body_properties(self, prop_fraction: float = 1.0) -> Tuple[float, float, float]:
        """(mass [kg], x_cg [m], pitch inertia about the cg [kg m^2]); exact for piecewise-const mu."""
        mu, h = self._mu(prop_fraction), self.h_m
        xm = 0.5 * (self.x_nodes_m[:-1] + self.x_nodes_m[1:])
        m_e = mu * h
        mass = float(m_e.sum())
        x_cg = float(np.sum(m_e * xm) / mass)
        i_cg = float(np.sum(m_e * (h ** 2 / 12.0 + (xm - x_cg) ** 2)))
        return mass, x_cg, i_cg

    # ---- assembly ----------------------------------------------------------
    def assemble(self, prop_fraction: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Global (K, M), each (n_dof, n_dof), free-free (no constraints)."""
        mu = self._mu(prop_fraction)
        K = np.zeros((self.n_dof, self.n_dof))
        M = np.zeros_like(K)
        for e in range(self.n_elements):
            h = self.h_m[e]
            ke = (self.ei_n_m2[e] / h ** 3) * np.array([
                [12.0, 6.0 * h, -12.0, 6.0 * h],
                [6.0 * h, 4.0 * h * h, -6.0 * h, 2.0 * h * h],
                [-12.0, -6.0 * h, 12.0, -6.0 * h],
                [6.0 * h, 2.0 * h * h, -6.0 * h, 4.0 * h * h]])
            me = (mu[e] * h / 420.0) * np.array([
                [156.0, 22.0 * h, 54.0, -13.0 * h],
                [22.0 * h, 4.0 * h * h, 13.0 * h, -3.0 * h * h],
                [54.0, 13.0 * h, 156.0, -22.0 * h],
                [-13.0 * h, -3.0 * h * h, -22.0 * h, 4.0 * h * h]])
            sl = slice(2 * e, 2 * e + 4)
            K[sl, sl] += ke
            M[sl, sl] += me
        return K, M

    # ---- modal solve -------------------------------------------------------
    def solve(self, n_modes: int = 3, prop_fraction: float = 1.0) -> BendingModes:
        """
        First n_modes elastic bending modes (clamped to n_dof - 2 for very coarse meshes).

        Raises BeamModelError unless exactly two rigid-body modes (omega ~ 0) are found.
        """
        if isinstance(n_modes, bool) or int(n_modes) != n_modes or n_modes < 1:
            raise BeamModelError(f"n_modes: expected an integer >= 1, got {n_modes!r}")
        K, M = self.assemble(prop_fraction)
        try:
            C = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            raise BeamModelError("mass matrix is not positive definite") from None
        A = np.linalg.solve(C, np.linalg.solve(C, K).T)       # C^-1 K C^-T
        A = 0.5 * (A + A.T)
        lam, Y = np.linalg.eigh(A)

        if not lam[2] > 0.0 or not np.all(lam[:2] <= _RIGID_REL_TOL * lam[2]):
            raise BeamModelError("expected exactly two rigid-body modes for a free-free beam")
        n_keep = min(int(n_modes), self.n_dof - 2)
        lam = lam[2:2 + n_keep]
        phi = np.linalg.solve(C.T, Y[:, 2:2 + n_keep])        # C^-T y  ->  phi^T M phi = I

        tip = phi[self.n_dof - 2, :]                          # w at x = L fixes the sign
        phi = phi * np.where(tip < 0.0, -1.0, 1.0)
        return BendingModes(self.x_nodes_m.copy(), np.sqrt(lam), phi,
                            self.x_imu_m, self.x_nozzle_m, self.damping_ratio)


# ---------------------------------------------------------------------------
# Propellant-depletion schedule
# ---------------------------------------------------------------------------

class ModeSchedule:
    """
    Precomputed station modes versus propellant mass fraction f, for the simulation loop.

    The beam is solved once on a grid of f in [0, 1]; `at(f)` then returns omega_i and the
    station values/slopes/curvatures by interpolation (no eigen-solve at run time).
    Interpolating the raw outputs linearly is poor because they scale like m^-1/2 (a 20:1
    wet/dry ratio makes omega(f) strongly convex), so the interpolated quantities are
    the near-linear ones:

        s_i = 1 / omega_i^2           (~ proportional to the vehicle mass)
        psi = phi * sqrt(m_total(f))  (mass-normalisation factored out)

    and phi(f) = psi(f) / sqrt(m_total(f)) is rebuilt with the exact total mass. For a
    single uniform segment this is exact for any grid; otherwise the error is O(dm^2).

    The grid is uniform in ln(m_total), i.e. clustered near the empty vehicle where the
    relative mass change (and hence the modal change) per unit f is largest. Measured on the
    catalog vehicles (wet/dry ~ 15:1), 17 points keep omega within ~0.1 % and the station
    slopes within ~0.3 % of a direct solve over the whole f range; a uniform-in-f grid of the
    same size is ~10x worse near f = 0. Shape signs are aligned between neighbouring points.
    """

    def __init__(self, beam: FreeFreeBeam, n_modes: int = 3, n_fractions: int = 17) -> None:
        if isinstance(n_fractions, bool) or int(n_fractions) != n_fractions or n_fractions < 2:
            raise BeamModelError(f"n_fractions: expected an integer >= 2, got {n_fractions!r}")
        self._beam = beam
        m_dry, m_wet = beam.total_mass_kg(0.0), beam.total_mass_kg(1.0)
        if m_wet > m_dry:
            u = np.linspace(0.0, 1.0, int(n_fractions))
            f = (m_dry * (m_wet / m_dry) ** u - m_dry) / (m_wet - m_dry)
            f[0], f[-1] = 0.0, 1.0
        else:                                       # no propellant: schedule is constant
            f = np.linspace(0.0, 1.0, int(n_fractions))
        self._f = f
        inv_w2, psi, prev = [], [], None
        for f in self._f:
            modes = beam.solve(n_modes, float(f))
            if prev is not None and modes.n_modes != prev.n_modes:
                raise BeamModelError("mode count changed across the depletion grid")
            st = modes.at_stations()
            vec = np.stack([st.phi_imu, st.dphi_imu, st.d2phi_imu,
                            st.phi_nozzle, st.dphi_nozzle, st.d2phi_nozzle])   # (6, M)
            if prev is not None:                                    # sign alignment
                flip = np.where(np.sum(modes.phi * prev.phi, axis=0) < 0.0, -1.0, 1.0)
                vec = vec * flip
                modes = BendingModes(modes.x_nodes_m, modes.omega_rad_s, modes.phi * flip,
                                     modes.x_imu_m, modes.x_nozzle_m, modes.damping_ratio)
            inv_w2.append(1.0 / modes.omega_rad_s ** 2)
            psi.append(vec * np.sqrt(beam.total_mass_kg(float(f))))
            prev = modes
        self._inv_w2 = np.asarray(inv_w2)           # (G, M)
        self._psi = np.asarray(psi)                 # (G, 6, M)
        self._zeta = beam.damping_ratio

    @property
    def fractions(self) -> np.ndarray:
        return self._f.copy()

    @property
    def n_modes(self) -> int:
        return int(self._inv_w2.shape[1])

    def fraction_from_mass(self, propellant_mass_kg: float) -> float:
        """Propellant fraction f = m_prop / m_prop_loaded (clamped to [0, 1])."""
        m_full = float(np.sum(self._beam.mu_prop_kg_m * self._beam.h_m))
        if m_full <= 0.0:
            raise BeamModelError("beam carries no propellant")
        return float(np.clip(propellant_mass_kg / m_full, 0.0, 1.0))

    def at(self, prop_fraction: float) -> StationModes:
        """Station modes at propellant fraction f (clamped to [0, 1]; NaN/inf rejected)."""
        f = float(prop_fraction)
        if not np.isfinite(f):
            raise BeamModelError("prop_fraction: must be finite")
        f = min(max(f, 0.0), 1.0)
        k = min(int(np.searchsorted(self._f, f, side="right")) - 1, self._f.size - 2)
        t = (f - self._f[k]) / (self._f[k + 1] - self._f[k])
        inv_w2 = (1.0 - t) * self._inv_w2[k] + t * self._inv_w2[k + 1]
        vec = ((1.0 - t) * self._psi[k] + t * self._psi[k + 1]) / np.sqrt(self._beam.total_mass_kg(f))
        return StationModes(omega_rad_s=inv_w2 ** -0.5, zeta=self._zeta,
                            phi_imu=vec[0], dphi_imu=vec[1], d2phi_imu=vec[2],
                            phi_nozzle=vec[3], dphi_nozzle=vec[4], d2phi_nozzle=vec[5])

    def at_propellant_mass(self, propellant_mass_kg: float) -> StationModes:
        return self.at(self.fraction_from_mass(propellant_mass_kg))