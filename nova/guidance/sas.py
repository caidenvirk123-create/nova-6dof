"""
nova.guidance.sas
==================
Stability Augmentation System (SAS) for Project NOVA.

Architectural role
------------------
Phase 11 — Guidance Subsystem.
Pipeline stage: Stage 1 augmentation (pre-controller). The SAS reads the
vehicle's angular rates (p, q, r) from the current VehicleState (or IMU-sensed
rates with aeroelastic bending pickup) and computes rate-damping corrections
that are blended with the pilot's control input before the combined signal
reaches the Vehicle Controller (Stage 2).

v3.0.0 Stage 3 & Stage 4 extensions:
  - Optional 2nd-order notch filter on the pitch-rate channel (``NotchFilterConfig``)
    with dynamic frequency retuning via ``set_notch_frequency_hz``, runtime bypass
    via ``set_notch_enabled``, and live status via ``notch_status``.
  - Optional TVC gimbal rate-damping routing (``SASTVCConfig``).
  - Optional ``sensed_rates`` argument in ``step()`` for strapped-down IMU flex pickup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from nova.core.pipeline import ControlInput
from nova.core.state_vector import VehicleState
from nova.guidance.notch_filter import NotchFilter, NotchFilterConfig, NotchFilterError


# ---------------------------------------------------------------------------
# SASAxisConfig — per-axis PID gains and limits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SASAxisConfig:
    """
    PID gains and authority limits for one SAS axis.

    Attributes
    ----------
    kp : float
        Proportional gain [normalised / (rad s⁻¹)]. Must be ≥ 0.
    ki : float
        Integral gain [normalised / rad]. Must be ≥ 0.
    kd : float
        Derivative gain [normalised / (rad s⁻²)]. Must be ≥ 0.
    max_authority : float
        Maximum SAS correction magnitude [0, 1]. Clamps the SAS output
        before blending with pilot command. Default 0.3.
    integrator_limit : float
        Anti-windup clamp for the integrator state [rad]. Must be > 0.
        Default 1.0 rad·s (≈ 57°·s accumulated error).
    """

    kp: float = 0.1
    ki: float = 0.01
    kd: float = 0.005
    max_authority: float = 0.3
    integrator_limit: float = 1.0

    def __post_init__(self) -> None:
        for attr in ("kp", "ki", "kd"):
            val = float(getattr(self, attr))
            if val < 0.0:
                raise ValueError(f"{attr} must be ≥ 0; got {val:.6g}")
            object.__setattr__(self, attr, val)

        auth = float(self.max_authority)
        if not (0.0 <= auth <= 1.0):
            raise ValueError(
                f"max_authority must be in [0, 1]; got {auth:.6g}"
            )
        object.__setattr__(self, "max_authority", auth)

        ilim = float(self.integrator_limit)
        if ilim <= 0.0:
            raise ValueError(
                f"integrator_limit must be positive; got {ilim:.6g}"
            )
        object.__setattr__(self, "integrator_limit", ilim)


@dataclass(frozen=True)
class SASTVCConfig:
    """
    Optional routing of SAS pitch/yaw corrections to engine TVC gimbal angles [rad].

    Propulsion's R_y(+g) on an aft nozzle produces a negative (nose-down) pitch
    moment and R_z(+g) a negative yaw moment, so the default signs are -1.0:

        gimbal_pitch += pitch_sign * pitch_gain_rad * pitch_correction
        gimbal_yaw   += yaw_sign   * yaw_gain_rad   * yaw_correction
    """
    pitch_gain_rad: float = 0.0
    yaw_gain_rad: float = 0.0
    pitch_sign: float = -1.0
    yaw_sign: float = -1.0
    max_gimbal_rad: Optional[float] = None

    def __post_init__(self) -> None:
        for attr in ("pitch_gain_rad", "yaw_gain_rad"):
            val = float(getattr(self, attr))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{attr} must be finite and >= 0; got {val!r}")
            object.__setattr__(self, attr, val)
        for attr in ("pitch_sign", "yaw_sign"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val == 0.0:
                raise ValueError(f"{attr} must be finite and non-zero; got {val!r}")
            object.__setattr__(self, attr, val)
        if self.max_gimbal_rad is not None:
            mg = float(self.max_gimbal_rad)
            if not (math.isfinite(mg) and mg >= 0.0):
                raise ValueError(f"max_gimbal_rad must be finite and >= 0; got {mg!r}")
            object.__setattr__(self, "max_gimbal_rad", mg)


@dataclass(frozen=True)
class SASConfig:
    """
    Full SAS configuration for all three axes.

    Attributes
    ----------
    roll : SASAxisConfig
        Roll-rate (p) damper configuration.
    pitch : SASAxisConfig
        Pitch-rate (q) damper configuration.
    yaw : SASAxisConfig
        Yaw-rate (r) damper configuration.
    enabled : bool
        Global SAS enable switch. If False, SAS returns pilot command
        unchanged. Default True.
    notch : NotchFilterConfig | None
        Optional 2nd-order notch filter applied to the pitch-rate signal.
    tvc : SASTVCConfig | None
        Optional TVC gimbal rate-damping routing.
    """

    roll: SASAxisConfig = None    # type: ignore[assignment]
    pitch: SASAxisConfig = None   # type: ignore[assignment]
    yaw: SASAxisConfig = None     # type: ignore[assignment]
    enabled: bool = True
    notch: Optional[NotchFilterConfig] = None
    tvc: Optional[SASTVCConfig] = None

    def __post_init__(self) -> None:
        roll = self.roll if self.roll is not None else SASAxisConfig()
        pitch = self.pitch if self.pitch is not None else SASAxisConfig()
        yaw = self.yaw if self.yaw is not None else SASAxisConfig()

        if not isinstance(roll, SASAxisConfig):
            raise TypeError("roll must be a SASAxisConfig")
        if not isinstance(pitch, SASAxisConfig):
            raise TypeError("pitch must be a SASAxisConfig")
        if not isinstance(yaw, SASAxisConfig):
            raise TypeError("yaw must be a SASAxisConfig")
        if self.notch is not None and not isinstance(self.notch, NotchFilterConfig):
            raise TypeError("notch must be a NotchFilterConfig or None")
        if self.tvc is not None and not isinstance(self.tvc, SASTVCConfig):
            raise TypeError("tvc must be a SASTVCConfig or None")

        object.__setattr__(self, "roll", roll)
        object.__setattr__(self, "pitch", pitch)
        object.__setattr__(self, "yaw", yaw)
        object.__setattr__(self, "enabled", bool(self.enabled))


# ---------------------------------------------------------------------------
# SASAxisState — per-axis PID integrator state
# ---------------------------------------------------------------------------

@dataclass
class _SASAxisState:
    """Mutable PID state for one SAS axis."""
    integrator: float = 0.0
    prev_error: float = 0.0
    initialized: bool = False


# ---------------------------------------------------------------------------
# SASDiagnostic — per-tick SAS output record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SASDiagnostic:
    """
    Diagnostic record of SAS activity for one tick.
    """

    roll_correction: float
    pitch_correction: float
    yaw_correction: float
    roll_rate_error: float
    pitch_rate_error: float
    yaw_rate_error: float
    sas_active: bool
    sensed_pitch_rate: float = 0.0
    notch_active: bool = False
    notch_freq_hz: float = 0.0

    def __post_init__(self) -> None:
        for attr in ("roll_correction", "pitch_correction", "yaw_correction",
                     "roll_rate_error", "pitch_rate_error", "yaw_rate_error",
                     "sensed_pitch_rate", "notch_freq_hz"):
            object.__setattr__(self, attr, float(getattr(self, attr)))
        object.__setattr__(self, "sas_active", bool(self.sas_active))
        object.__setattr__(self, "notch_active", bool(self.notch_active))

    def __repr__(self) -> str:
        return (
            f"SASDiagnostic("
            f"Δail={self.roll_correction:+.4f}, "
            f"Δelv={self.pitch_correction:+.4f}, "
            f"Δrud={self.yaw_correction:+.4f}, "
            f"active={self.sas_active})"
        )


# ---------------------------------------------------------------------------
# Pure PID correction function
# ---------------------------------------------------------------------------

def _pid_correction(
    measured_rate: float,
    target_rate: float,
    axis_state: _SASAxisState,
    cfg: SASAxisConfig,
    dt: float,
) -> tuple[float, float]:
    """Compute a single-axis PID rate-damping correction."""
    error = target_rate - measured_rate

    p_term = cfg.kp * error

    axis_state.integrator += error * dt
    axis_state.integrator = float(
        max(-cfg.integrator_limit, min(cfg.integrator_limit, axis_state.integrator))
    )
    i_term = cfg.ki * axis_state.integrator

    if axis_state.initialized:
        d_error = (error - axis_state.prev_error) / dt
    else:
        d_error = 0.0
        axis_state.initialized = True

    d_term = cfg.kd * d_error
    axis_state.prev_error = error

    raw = p_term + i_term + d_term
    clamped = float(max(-cfg.max_authority, min(cfg.max_authority, raw)))
    return clamped, error


# ---------------------------------------------------------------------------
# StabilityAugmentationSystem
# ---------------------------------------------------------------------------

class StabilityAugmentationSystem:
    """
    Proportional-integral-derivative angular-rate damper for all three axes.
    """

    def __init__(self, config: Optional[SASConfig] = None) -> None:
        if config is None:
            config = SASConfig()
        if not isinstance(config, SASConfig):
            raise TypeError("config must be a SASConfig")
        self._config = config

        self._roll_state = _SASAxisState()
        self._pitch_state = _SASAxisState()
        self._yaw_state = _SASAxisState()

        self._notch: Optional[NotchFilter] = None
        self._notch_freq_hz: Optional[float] = (
            config.notch.freq_hz if config.notch is not None else None
        )
        self._notch_enabled: bool = (
            bool(config.notch.enabled) if config.notch is not None else False
        )

    @property
    def config(self) -> SASConfig:
        """Read-only SAS configuration."""
        return self._config

    @property
    def enabled(self) -> bool:
        """True when the SAS is globally enabled."""
        return self._config.enabled

    def set_notch_frequency_hz(self, freq_hz: float) -> None:
        """Schedule/retune the pitch-rate notch centre frequency [Hz]."""
        f = float(freq_hz)
        if not (math.isfinite(f) and f > 0.0):
            raise NotchFilterError(f"freq_hz: must be finite and > 0 (got {freq_hz!r})")
        self._notch_freq_hz = f
        if self._notch is not None:
            self._notch.retune(f)

    def set_notch_enabled(self, enabled: bool) -> None:
        """Enable or bypass the pitch-rate notch filter at run time."""
        en = bool(enabled)
        if en and self._config.notch is None:
            raise NotchFilterError("cannot enable notch: SASConfig.notch is None")
        self._notch_enabled = en

    def notch_status(self, f_hz: float = 0.0) -> Tuple[bool, float, float]:
        """Return (active, centre_hz, attenuation_db_at_f_hz) for telemetry / HUD."""
        if self._config.notch is None or not self._notch_enabled:
            return False, 0.0, 0.0
        nf = self._notch.freq_hz if self._notch is not None else (
            self._notch_freq_hz if self._notch_freq_hz is not None else self._config.notch.freq_hz
        )
        if self._notch is not None and f_hz > 0.0 and math.isfinite(f_hz):
            att = float(self._notch.attenuation_db(2.0 * math.pi * float(f_hz)))
        else:
            att = 0.0
        return True, float(nf), att

    def step(
        self,
        state: VehicleState,
        pilot_cmd: ControlInput,
        dt: float,
        target_rates: Optional[np.ndarray] = None,
        sensed_rates: Optional[np.ndarray] = None,
    ) -> tuple[ControlInput, SASDiagnostic]:
        if not isinstance(state, VehicleState):
            raise TypeError(
                f"state must be a VehicleState; got {type(state).__name__}"
            )
        if not isinstance(pilot_cmd, ControlInput):
            raise TypeError(
                f"pilot_cmd must be a ControlInput; got {type(pilot_cmd).__name__}"
            )
        if dt <= 0.0:
            raise ValueError(f"dt must be positive; got {dt:.6g}")
        for field_name in (
            "throttle", "gimbal_pitch", "gimbal_yaw",
            "elevator", "aileron", "rudder",
        ):
            val = float(getattr(pilot_cmd, field_name))
            if not math.isfinite(val):
                raise ValueError(
                    f"pilot_cmd.{field_name} must be finite; got {val!r}"
                )

        if not self._config.enabled:
            diag = SASDiagnostic(
                roll_correction=0.0, pitch_correction=0.0, yaw_correction=0.0,
                roll_rate_error=0.0, pitch_rate_error=0.0, yaw_rate_error=0.0,
                sas_active=False,
                sensed_pitch_rate=0.0, notch_active=False, notch_freq_hz=0.0,
            )
            return pilot_cmd, diag

        if sensed_rates is None:
            omega = state.omega_body.astype(np.float64)
        else:
            omega = np.asarray(sensed_rates, dtype=np.float64)
            if omega.shape != (3,) or not np.all(np.isfinite(omega)):
                raise ValueError(
                    f"sensed_rates must be a finite shape-(3,) array; got {omega.shape}"
                )
        p_meas, q_raw, r_meas = float(omega[0]), float(omega[1]), float(omega[2])

        if self._config.notch is not None and self._notch_enabled:
            if self._notch is None or self._notch.dt != float(dt):
                cfg_on = self._config.notch if self._config.notch.enabled else NotchFilterConfig(
                    self._config.notch.freq_hz,
                    self._config.notch.q_factor,
                    self._config.notch.depth_db,
                    enabled=True,
                )
                self._notch = NotchFilter(cfg_on, float(dt))
                if (self._notch_freq_hz is not None
                        and self._notch_freq_hz != cfg_on.freq_hz):
                    self._notch.retune(self._notch_freq_hz)
            q_meas = self._notch.step(q_raw)
            notch_active = True
            notch_freq_hz = self._notch.freq_hz
        else:
            q_meas = q_raw
            notch_active = False
            notch_freq_hz = 0.0

        if target_rates is None:
            p_tgt = q_tgt = r_tgt = 0.0
        else:
            tgt = np.asarray(target_rates, dtype=np.float64)
            if tgt.shape != (3,):
                raise ValueError(
                    f"target_rates must have shape (3,); got {tgt.shape}"
                )
            p_tgt, q_tgt, r_tgt = float(tgt[0]), float(tgt[1]), float(tgt[2])

        roll_corr, roll_err = _pid_correction(
            p_meas, p_tgt, self._roll_state, self._config.roll, dt
        )
        pitch_corr, pitch_err = _pid_correction(
            q_meas, q_tgt, self._pitch_state, self._config.pitch, dt
        )
        yaw_corr, yaw_err = _pid_correction(
            r_meas, r_tgt, self._yaw_state, self._config.yaw, dt
        )

        def _blend(pilot: float, correction: float) -> float:
            washout = 1.0 - abs(pilot)
            blended = pilot + correction * washout
            if not math.isfinite(blended):
                raise ValueError(f"blended SAS command must be finite; got {blended!r}")
            return float(max(-1.0, min(1.0, blended)))

        aug_elevator = _blend(pilot_cmd.elevator, pitch_corr)
        aug_aileron = _blend(pilot_cmd.aileron, roll_corr)
        aug_rudder = _blend(pilot_cmd.rudder, yaw_corr)

        aug_gimbal_pitch = pilot_cmd.gimbal_pitch
        aug_gimbal_yaw = pilot_cmd.gimbal_yaw
        if self._config.tvc is not None:
            tvc = self._config.tvc
            aug_gimbal_pitch = float(
                pilot_cmd.gimbal_pitch + tvc.pitch_sign * tvc.pitch_gain_rad * pitch_corr
            )
            aug_gimbal_yaw = float(
                pilot_cmd.gimbal_yaw + tvc.yaw_sign * tvc.yaw_gain_rad * yaw_corr
            )
            if tvc.max_gimbal_rad is not None:
                mg = tvc.max_gimbal_rad
                aug_gimbal_pitch = float(max(-mg, min(mg, aug_gimbal_pitch)))
                aug_gimbal_yaw = float(max(-mg, min(mg, aug_gimbal_yaw)))

        augmented = ControlInput(
            throttle=pilot_cmd.throttle,
            gimbal_pitch=aug_gimbal_pitch,
            gimbal_yaw=aug_gimbal_yaw,
            elevator=aug_elevator,
            aileron=aug_aileron,
            rudder=aug_rudder,
            staging=pilot_cmd.staging,
        )

        any_active = (
            abs(roll_corr) > 1e-10
            or abs(pitch_corr) > 1e-10
            or abs(yaw_corr) > 1e-10
        )
        diag = SASDiagnostic(
            roll_correction=roll_corr,
            pitch_correction=pitch_corr,
            yaw_correction=yaw_corr,
            roll_rate_error=roll_err,
            pitch_rate_error=pitch_err,
            yaw_rate_error=yaw_err,
            sas_active=any_active,
            sensed_pitch_rate=q_raw,
            notch_active=notch_active,
            notch_freq_hz=notch_freq_hz,
        )
        return augmented, diag

    def reset(self) -> None:
        """Reset all PID integrators, derivative states, and any notch filter."""
        self._roll_state = _SASAxisState()
        self._pitch_state = _SASAxisState()
        self._yaw_state = _SASAxisState()
        if self._notch is not None:
            self._notch.reset()

    def __repr__(self) -> str:
        return (
            f"StabilityAugmentationSystem("
            f"enabled={self._config.enabled}, "
            f"kp_roll={self._config.roll.kp:.4f})"
        )