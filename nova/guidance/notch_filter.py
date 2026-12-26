"""
nova.guidance.notch_filter
==========================
Deterministic 2nd-order notch filter for the SAS rate path (v3.0.0, Stage 3).

Analogue prototype
------------------
    H(s) = (s^2 + 2 ζ_z ω_n s + ω_n^2) / (s^2 + 2 ζ_p ω_n s + ω_n^2),    ζ_p > ζ_z >= 0

    * |H(j 0)| = |H(j ∞)| = 1         (unity passband at both ends)
    * |H(j ω_n)| = ζ_z / ζ_p          (notch depth; exactly 0 for ζ_z = 0)
    * ζ_p = 1 / (2 Q)                 (Q = ω_n / (-3 dB-ish width); larger Q = narrower)
    * ζ_z = ζ_p · 10^(-depth_db/20)

Discretisation (explicit choice)
--------------------------------
Bilinear (Tustin) transform WITH frequency pre-warping at the notch frequency:

    s = K (1 - z^-1) / (1 + z^-1),     K = ω_n / tan(ω_n dt / 2)

Pre-warping maps the analogue notch centre onto the digital frequency ω_n exactly
(|H(e^{j ω_n dt})| = ζ_z/ζ_p to rounding), which a plain Tustin (K = 2/dt) does NOT do:
it would shift a 3 Hz notch at dt = 0.01 s by ~0.1 %, and far more near Nyquist. Pre-warping
is exact only at ω_n; the rest of the response is still frequency-warped, so keep
f_n · dt well below 0.5 (the constructor requires < 0.5, a warning-free accuracy needs ~< 0.1).
Poles are stable for every ζ_p > 0 (bilinear preserves stability). Unity DC and Nyquist gain
hold exactly.

Realisation: transposed direct form II, state = two floats. Pure Python float arithmetic,
no randomness, no wall-clock: identical inputs give identical outputs.

Phase warning (not a bug, a property of notches): a notch GAIN-stabilises the bending mode
(drives loop gain at ω_n toward zero). It adds phase lag below ω_n and lead above it, which
erodes rigid-body phase margin; and a fixed notch cannot follow ω_1(t), which drops as
propellant burns. Use ``retune`` (scheduled centre) and/or a wide ``q_factor``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

__all__ = ["NotchFilterError", "NotchFilterConfig", "NotchFilter", "notch_coefficients"]


class NotchFilterError(ValueError):
    """Raised for an invalid notch configuration."""


@dataclass(frozen=True)
class NotchFilterConfig:
    """
    Parameters
    ----------
    freq_hz  : notch centre frequency [Hz], > 0 (typically the first bending mode ω_1/2π).
    q_factor : quality factor Q = ω_n / bandwidth [-], > 0. ζ_p = 1/(2Q). Default 2.0
               (wide: tolerates ~±25 % mode-frequency scheduling error at -3 dB-ish).
    depth_db : attenuation at the centre frequency [dB], >= 0. Default 40 (gain 0.01).
    enabled  : False -> the filter is an exact pass-through (y = x, state untouched).
    """
    freq_hz: float
    q_factor: float = 2.0
    depth_db: float = 40.0
    enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("freq_hz", "q_factor"):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v > 0.0):
                raise NotchFilterError(f"{name}: must be finite and > 0 (got {v!r})")
            object.__setattr__(self, name, v)
        d = float(self.depth_db)
        if not (math.isfinite(d) and d >= 0.0):
            raise NotchFilterError(f"depth_db: must be finite and >= 0 (got {d!r})")
        object.__setattr__(self, "depth_db", d)
        object.__setattr__(self, "enabled", bool(self.enabled))

    @property
    def omega_rad_s(self) -> float:
        return 2.0 * math.pi * self.freq_hz

    @property
    def zeta_pole(self) -> float:
        return 1.0 / (2.0 * self.q_factor)

    @property
    def zeta_zero(self) -> float:
        return self.zeta_pole * 10.0 ** (-self.depth_db / 20.0)


def notch_coefficients(omega_n: float, zeta_zero: float, zeta_pole: float,
                       dt: float) -> Tuple[float, float, float, float, float]:
    """Normalised (b0, b1, b2, a1, a2) of the pre-warped bilinear notch (a0 = 1)."""
    if not (math.isfinite(dt) and dt > 0.0):
        raise NotchFilterError(f"dt: must be finite and > 0 (got {dt!r})")
    if not (math.isfinite(omega_n) and omega_n > 0.0):
        raise NotchFilterError(f"omega_n: must be finite and > 0 (got {omega_n!r})")
    if omega_n * dt >= math.pi:
        raise NotchFilterError(
            f"notch frequency {omega_n / (2 * math.pi):.4g} Hz is at/above Nyquist for dt={dt:g} s")
    k = omega_n / math.tan(0.5 * omega_n * dt)
    k2, w2 = k * k, omega_n * omega_n
    bz, bp = 2.0 * zeta_zero * omega_n, 2.0 * zeta_pole * omega_n
    a0 = k2 + bp * k + w2
    return ((k2 + bz * k + w2) / a0, 2.0 * (w2 - k2) / a0, (k2 - bz * k + w2) / a0,
            2.0 * (w2 - k2) / a0, (k2 - bp * k + w2) / a0)


class NotchFilter:
    """Stateful discrete notch. ``step(x)`` advances one sample of period ``dt``."""

    def __init__(self, config: NotchFilterConfig, dt: float) -> None:
        if not isinstance(config, NotchFilterConfig):
            raise TypeError("config must be a NotchFilterConfig")
        self._config = config
        self._dt = float(dt)
        self._s1 = 0.0
        self._s2 = 0.0
        self._design(config.omega_rad_s)

    # ---- design ------------------------------------------------------------
    def _design(self, omega_n: float) -> None:
        c = self._config
        self._omega_n = float(omega_n)
        self._b0, self._b1, self._b2, self._a1, self._a2 = notch_coefficients(
            self._omega_n, c.zeta_zero, c.zeta_pole, self._dt)

    @property
    def config(self) -> NotchFilterConfig:
        return self._config

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def omega_rad_s(self) -> float:
        """Current notch centre [rad/s] (may differ from config after ``retune``)."""
        return self._omega_n

    @property
    def freq_hz(self) -> float:
        return self._omega_n / (2.0 * math.pi)

    @property
    def coefficients(self) -> Tuple[float, float, float, float, float]:
        return (self._b0, self._b1, self._b2, self._a1, self._a2)

    def retune(self, freq_hz: float) -> None:
        """
        Move the notch centre, keeping q_factor / depth and the filter state.
        Switching coefficients of a transposed-DF-II filter with live state injects a small
        transient; it is negligible for slow scheduling (ω_1 drifts over tens of seconds).
        """
        f = float(freq_hz)
        if not (math.isfinite(f) and f > 0.0):
            raise NotchFilterError(f"freq_hz: must be finite and > 0 (got {freq_hz!r})")
        self._design(2.0 * math.pi * f)

    # ---- state -------------------------------------------------------------
    def reset(self) -> None:
        self._s1 = 0.0
        self._s2 = 0.0

    def prime(self, x0: float) -> None:
        """Set the state to the DC steady state for a constant input x0 (no start-up transient)."""
        x0 = float(x0)
        self._s1 = (1.0 - self._b0) * x0                    # unity DC gain: y0 = x0
        self._s2 = (self._b2 - self._a2) * x0

    def step(self, x: float) -> float:
        x = float(x)
        if not self._config.enabled:
            return x
        y = self._b0 * x + self._s1
        self._s1 = self._b1 * x - self._a1 * y + self._s2
        self._s2 = self._b2 * x - self._a2 * y
        return y

    # ---- analysis ----------------------------------------------------------
    def frequency_response(self, omega_rad_s: float) -> complex:
        """H(e^{j ω dt}) of the DISCRETE filter at ω [rad/s]."""
        zi = complex(math.cos(omega_rad_s * self._dt), -math.sin(omega_rad_s * self._dt))   # z^-1
        num = self._b0 + self._b1 * zi + self._b2 * zi * zi
        den = 1.0 + self._a1 * zi + self._a2 * zi * zi
        return num / den

    def gain(self, omega_rad_s: float) -> float:
        return abs(self.frequency_response(omega_rad_s)) if self._config.enabled else 1.0

    def attenuation_db(self, omega_rad_s: float) -> float:
        """-20 log10 |H| at ω (positive = attenuating); capped at 400 dB for an exact null."""
        g = self.gain(omega_rad_s)
        return 400.0 if g <= 1.0e-20 else -20.0 * math.log10(g)