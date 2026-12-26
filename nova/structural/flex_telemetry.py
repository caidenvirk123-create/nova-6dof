"""
nova.structural.flex_telemetry
==============================
Read-only structural / aeroelastic telemetry for Project NOVA v3.0.0 (Stage 4).

This module is a PURE READ-OUT layer. It never touches the integrator or any Stage 1-3
physics: it takes (η, η̇, remaining propellant, optional SAS diagnostic) and turns them
into one immutable ``FlexTelemetry`` record using only public Stage-3 accessors
(``FlexCoupler.shapes_at_mass`` / ``FlexCoupler.diagnose``).

Rigid-body (n_modes == 0 / no coupler) behaviour: ``NO_FLEX`` – every field has a safe
zero default, ``status == "RIGID"``, nothing is allocated per call.

Conventions (inherited from aeroelastic.py)
-------------------------------------------
* Beam coordinate x: 0 = nozzle plane, L = nose tip. w(x) = Σ φ_i(x) η_i [m], positive UP.
* Pitch-plane bending only (the state carries a single set of modal coordinates).
* Stress is MODE-DISPLACEMENT stress only: it ignores rigid-body inertia-relief bending,
  axial thrust/drag compression and buckling, and a truncated modal basis under-predicts
  internal loads. ``structural_failure`` therefore means "modal bending stress exceeds the
  ALLOWABLE (yield / safety factor)", which is a design-limit flag, NOT a rupture prediction.
  ``yield_exceeded`` is the (weaker) statement σ > yield.

Profile reconstruction
----------------------
FlexShapes tabulates φ and φ' on 4-point Gauss stations (not at the beam ends). The
end values w(0), w(L) are recovered by a first-order Taylor step using the tabulated slope
(error O(κ·δ²/2) with δ ≈ 0.07 h, i.e. negligible for the catalog meshes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from nova.structural.aeroelastic import AeroelasticError, FlexCoupler

__all__ = [
    "FlexTelemetry", "FlexTelemetryProbe", "NO_FLEX", "build_flex_telemetry", "max_stable_warp",
    "WARN_UTILIZATION", "MARGIN_PCT_CAP", "NOTCH_DETUNE_WARN_PCT", "STABLE_OMEGA_DT",
    "DEFAULT_PROFILE_POINTS",
]

#: utilisation σ/σ_allow at which the HUD turns from NOMINAL to WARNING (margin of safety 25 %)
WARN_UTILIZATION = 0.80
#: margin-of-safety readout is clipped here so that σ → 0 does not print "inf"
MARGIN_PCT_CAP = 999.0
#: |notch centre − f1| / f1 above which the notch is reported as DETUNED
NOTCH_DETUNE_WARN_PCT = 10.0
#: RK4 on an undamped oscillator is comfortably stable for ω·dt <= ~1 (hard limit ≈ 2.83)
STABLE_OMEGA_DT = 1.0
DEFAULT_PROFILE_POINTS = 49


def _ro(a) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _empty() -> np.ndarray:
    return _ro(np.zeros(0))


@dataclass(frozen=True, eq=False)
class FlexTelemetry:
    """Immutable structural / aeroelastic readout for one instant (all arrays read-only)."""
    n_modes: int = 0
    valid: bool = True                     # False -> non-finite modal state (numerical blow-up)
    prop_fraction: float = 0.0
    eta: np.ndarray = field(default_factory=_empty)          # (M,) [kg^½ m]
    eta_dot: np.ndarray = field(default_factory=_empty)      # (M,)
    freq_hz: np.ndarray = field(default_factory=_empty)      # (M,) current natural frequencies
    f1_hz: float = 0.0
    f2_hz: float = 0.0                     # 0.0 when fewer than two modes
    modal_energy_j: float = 0.0            # ½ Σ(η̇² + ω²η²), modal mass = 1
    # deflection profile (beam coordinates, aft -> fore, includes both end points)
    x_profile_m: np.ndarray = field(default_factory=_empty)
    w_profile_m: np.ndarray = field(default_factory=_empty)  # up positive
    w_max_m: float = 0.0                   # peak |w| over the profile
    w_tip_m: float = 0.0                   # w at the nose tip (signed)
    w_nozzle_m: float = 0.0
    w_imu_m: float = 0.0
    length_m: float = 0.0
    # stress
    stress_available: bool = False
    x_stress_m: np.ndarray = field(default_factory=_empty)
    sigma_stress_pa: np.ndarray = field(default_factory=_empty)
    peak_sigma_pa: float = 0.0
    worst_x_m: float = 0.0
    allowable_pa: float = 0.0
    yield_pa: float = 0.0
    utilization: float = 0.0               # σ_peak / σ_allow
    margin_pct: float = MARGIN_PCT_CAP     # 100·(σ_allow/σ_peak − 1), clipped to MARGIN_PCT_CAP
    structural_failure: bool = False       # σ_peak > σ_allow
    yield_exceeded: bool = False           # σ_peak > yield
    # SAS notch
    notch_state: str = "RIGID"             # RIGID | NO SAS | ACTIVE | BYPASSED
    notch_freq_hz: float = 0.0
    notch_detune_pct: float = 0.0          # 100 (f_notch − f1)/f1 ; tracking-health indicator
    notch_attenuation_db: float = 0.0      # |H| of the live notch AT f1 (needs the `sas=` source)
    sensed_pitch_rate_rad_s: float = 0.0   # IMU pitch rate incl. flex pickup (if available)

    def __post_init__(self) -> None:
        for n in ("eta", "eta_dot", "freq_hz", "x_profile_m", "w_profile_m",
                  "x_stress_m", "sigma_stress_pa"):
            object.__setattr__(self, n, _ro(getattr(self, n)))

    # ---- convenience ------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.n_modes > 0

    @property
    def peak_sigma_mpa(self) -> float:
        return self.peak_sigma_pa / 1.0e6

    @property
    def w_max_mm(self) -> float:
        return self.w_max_m * 1.0e3

    @property
    def safety_factor(self) -> float:
        """σ_allow/σ_peak (inf when unstressed)."""
        return math.inf if self.peak_sigma_pa <= 0.0 else self.allowable_pa / self.peak_sigma_pa

    @property
    def status(self) -> str:
        if self.n_modes == 0:
            return "RIGID"
        if not self.valid:
            return "DIVERGED"
        if self.structural_failure:
            return "FAILURE"
        if self.stress_available and self.utilization >= WARN_UTILIZATION:
            return "WARNING"
        return "NOMINAL"


#: shared rigid-body / no-flex record
NO_FLEX = FlexTelemetry()


def _notch_fields(sas_diag: Any, sas: Any, f1_hz: float):
    """-> (state, centre_hz, detune_pct, attenuation_db at f1)."""
    if sas is not None:
        # preferred source: object exposing notch_status(f_hz) -> (active, centre_hz, attenuation_db)
        active, nf, att = sas.notch_status(f1_hz)
        if not active:
            return "BYPASSED", 0.0, 0.0, 0.0
        detune = 100.0 * (nf - f1_hz) / f1_hz if (f1_hz > 0.0 and nf > 0.0) else 0.0
        return "ACTIVE", float(nf), detune, float(att)
    if sas_diag is None:
        return "NO SAS", 0.0, 0.0, 0.0
    if bool(getattr(sas_diag, "notch_active", False)):
        nf = float(getattr(sas_diag, "notch_freq_hz", 0.0))
        detune = 100.0 * (nf - f1_hz) / f1_hz if (f1_hz > 0.0 and nf > 0.0) else 0.0
        return "ACTIVE", nf, detune, 0.0
    return "BYPASSED", 0.0, 0.0, 0.0


def build_flex_telemetry(coupler: Optional[FlexCoupler], eta, eta_dot, propellant_mass_kg: float,
                         omega_body=None, *, sas_diag: Any = None, sas: Any = None, extra_moment_nm=None,
                         n_profile: int = DEFAULT_PROFILE_POINTS) -> FlexTelemetry:
    """
    Build a FlexTelemetry record.

    Returns ``NO_FLEX`` when there is no coupler or no modal coordinates (n_modes == 0).
    A non-finite modal state returns a record with ``valid=False`` (status DIVERGED) instead
    of raising or propagating NaN into the HUD.
    """
    if coupler is None or eta is None or np.size(eta) == 0:
        return NO_FLEX
    e = np.asarray(eta, dtype=np.float64).ravel()
    ed = (np.zeros_like(e) if eta_dot is None else np.asarray(eta_dot, dtype=np.float64).ravel())
    om = np.zeros(3) if omega_body is None else np.asarray(omega_body, dtype=np.float64)
    m = coupler.n_modes
    if e.shape != (m,) or ed.shape != (m,):
        raise AeroelasticError(f"eta/eta_dot: expected shape ({m},), got {e.shape}/{ed.shape}")
    beam = coupler.table.beam
    x0, xl = float(beam.x_nodes_m[0]), float(beam.x_nodes_m[-1])
    lim = coupler.config.limits
    p = float(propellant_mass_kg)
    n_name, n_freq, n_det, n_att = "NO SAS", 0.0, 0.0, 0.0

    finite = bool(np.all(np.isfinite(e)) and np.all(np.isfinite(ed)) and np.all(np.isfinite(om))
                  and not math.isnan(p))
    if not finite:
        n_name, n_freq, n_det, n_att = _notch_fields(sas_diag, sas, 0.0)
        return FlexTelemetry(n_modes=m, valid=False, length_m=xl - x0,
                             allowable_pa=lim.allowable_pa, yield_pa=lim.yield_stress_pa,
                             notch_state=n_name, notch_freq_hz=n_freq)

    try:
        shapes = coupler.shapes_at_mass(p)
    except AeroelasticError:               # beam without propellant: single dry mode set
        shapes = coupler.table.at(0.0)
    diag = coupler.diagnose(shapes, e, ed, om, extra_moment_nm=extra_moment_nm)
    freq = shapes.freq_hz

    # --- deflection profile --------------------------------------------------
    xq = shapes.x_q_m
    wq = shapes.phi_q @ e
    thq = shapes.dphi_q @ e
    k = np.unique(np.linspace(0, xq.size - 1, max(int(n_profile) - 2, 2)).round().astype(int))
    x_p = np.concatenate(([x0], xq[k], [xl]))
    w_p = np.concatenate(([wq[0] + thq[0] * (x0 - xq[0])], wq[k],
                          [wq[-1] + thq[-1] * (xl - xq[-1])]))

    # --- stress ----------------------------------------------------------------
    rep = diag.stress
    if rep is not None:
        peak, allow = rep.peak_sigma_pa, rep.allowable_pa
        margin = rep.min_margin
        margin_pct = MARGIN_PCT_CAP if not math.isfinite(margin) else min(MARGIN_PCT_CAP, 100.0 * margin)
        stress_kw = dict(
            stress_available=True, x_stress_m=rep.x_m, sigma_stress_pa=rep.sigma_pa,
            peak_sigma_pa=peak, worst_x_m=rep.worst_x_m, allowable_pa=allow,
            yield_pa=lim.yield_stress_pa, utilization=peak / allow, margin_pct=margin_pct,
            structural_failure=bool(rep.exceeded), yield_exceeded=bool(peak > lim.yield_stress_pa))
    else:
        stress_kw = dict(allowable_pa=lim.allowable_pa, yield_pa=lim.yield_stress_pa)

    n_name, n_freq, n_det, n_att = _notch_fields(sas_diag, sas, float(freq[0]))
    return FlexTelemetry(
        n_modes=m, valid=True, prop_fraction=shapes.prop_fraction, eta=e, eta_dot=ed,
        freq_hz=freq, f1_hz=float(freq[0]), f2_hz=float(freq[1]) if m > 1 else 0.0,
        modal_energy_j=0.5 * float(np.sum(ed ** 2 + (shapes.omega_rad_s * e) ** 2)),
        x_profile_m=x_p, w_profile_m=w_p, w_max_m=float(np.max(np.abs(w_p))), w_tip_m=float(w_p[-1]),
        w_nozzle_m=diag.w_nozzle_m, w_imu_m=diag.w_imu_m, length_m=xl - x0,
        notch_state=n_name, notch_freq_hz=n_freq, notch_detune_pct=n_det,
        notch_attenuation_db=n_att,
        sensed_pitch_rate_rad_s=float(diag.sensed_rates_rad_s[1]), **stress_kw)


class FlexTelemetryProbe:
    """
    Thin adapter: ``probe.sample(state, propellant_mass_kg, sas_diag)``.

    Reads ``state.eta`` / ``state.eta_dot`` / ``state.omega_body`` via getattr, so a state
    without modal coordinates (v2, n_modes == 0) cleanly returns ``NO_FLEX``.
    """

    def __init__(self, coupler: Optional[FlexCoupler]) -> None:
        self._coupler = coupler

    @property
    def coupler(self) -> Optional[FlexCoupler]:
        return self._coupler

    def sample(self, state: Any, propellant_mass_kg: float, sas_diag: Any = None,
               extra_moment_nm=None, *, sas: Any = None) -> FlexTelemetry:
        if self._coupler is None:
            return NO_FLEX
        return build_flex_telemetry(
            self._coupler, getattr(state, "eta", None), getattr(state, "eta_dot", None),
            propellant_mass_kg, getattr(state, "omega_body", None),
            sas_diag=sas_diag, sas=sas, extra_moment_nm=extra_moment_nm)


def max_stable_warp(coupler: Optional[FlexCoupler], base_dt: float,
                    omega_dt_limit: float = STABLE_OMEGA_DT) -> int:
    """
    Largest power-of-two warp factor with ω_max·(warp·base_dt) <= omega_dt_limit.

    Mode frequencies RISE as propellant burns, so the stiffest case (dry vehicle) is used.
    Returns a very large number for a rigid vehicle (no constraint).
    """
    if coupler is None:
        return 1 << 30
    w_max = float(np.max(coupler.table.at(0.0).omega_rad_s))
    cap = omega_dt_limit / (w_max * base_dt)
    w = 1
    while w * 2 <= cap:
        w *= 2
    return w