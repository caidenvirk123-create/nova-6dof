"""
nova.structural.flex_ascent
===========================
Pitch-plane flexible-ascent simulation loop (v3.0.0, Stage 4). Binds main.py's ``--flex`` mode
and the closed-loop regression tests to the REAL Stage 1-3 components:

    integrate_state(..., modal=ModalParams)      nova.physics.integrator   (unmodified)
    FlexCoupler.prepare_tick / shapes_at_mass    nova.structural.aeroelastic
    imu_sensed_rates + StabilityAugmentationSystem(+ NotchFilter)   nova.guidance

Why a separate loop instead of ``SimulationPipeline``
-----------------------------------------------------
``integrate_state`` REFUSES a state that carries modal coordinates unless it is given a
``ModalParams`` ("refusing to silently freeze them"). The v2 ``SimulationPipeline.tick`` calls it
without ``modal``, so it cannot host a flexible state. This class is the minimal tick that can:
it is a pitch-plane REFERENCE LOOP, not a replacement for the pipeline. If your Stage-3 pipeline
already hosts modes, swap this class for it (the surface main.py and the tests use is ``state``,
``propellant_mass``, ``tick``, ``registry.latest``, ``_config.dt``, ``sas_enabled``) and keep this
file as the cross-check.

SAS invocation (single owner)
-----------------------------
``tick`` is the ONLY place the SAS runs: once per tick, before the physics, on the
IMU-sensed rates (rigid q + sum phi'_i(x_IMU) eta_dot_i). ``main.py`` must NOT call the SAS
for a flex scenario (it passes the raw pilot ControlInput to ``tick``).

Physics assembled per tick (nothing here re-derives Stage 1-3 math)
------------------------------------------------------------------
* Rigid mass properties: ``FreeFreeBeam.rigid_body_properties(f)``  (mass, x_cg, I_yy about cg).
* Rigid normal force / pitching moment from the SAME ``AeroLoadModel`` the modes see (strip theory):
      N = q (g0 alpha - h0 qr/V),   M_y = q (h0 alpha - h2 qr/V),   g0=int c', h0=int c'(x-xcg), h2=int c'(x-xcg)^2
  plus axial drag q*Cd*S_ref (spec values). No sideslip force (pitch plane only).
* Thrust from ``compute_propulsion`` applied at the nozzle, moment = r_nozzle x F.
* Gravity: Earth point mass (no J2), re-evaluated every RK4 stage as in the v2 pipeline.
* Flex coupling: ``FlexCoupler.prepare_tick`` (ModalParams with generalized_force / rigid_coupling).

Frame assumptions (copied from the v2 pipeline, unverified here): ``T_ENU_to_body(q)`` maps ECI to
body, so ``R_body_to_eci = T_ENU_to_body(q).T``; alpha = atan2(v_body_z, v_body_x) (nose-up positive,
matching "up = -Z_body" in aeroelastic.py).  ``q_scale`` multiplies the dynamic pressure everywhere
(rigid and flexible loads) - a what-if Max-Q overload knob for the stress tests.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Optional

import numpy as np

from nova.core.constants import EARTH_RADIUS_MEAN
from nova.core.pipeline import ControlInput
from nova.core.state_vector import VehicleState, make_state
from nova.frames.transforms import T_ENU_to_body
from nova.physics.atmosphere import atmosphere_from_eci
from nova.physics.integrator import build_deriv_fn, integrate_state
from nova.physics.orbital import EARTH_BODY, gravity_acceleration
from nova.physics.propulsion import EngineConfig, compute_propulsion
from nova.specs.v3_presets import FlexRuntime, FlexScenario, ascent_initial_vectors, build_flex_runtime
from nova.structural.aeroelastic import FlightCondition, ThrustCondition, imu_sensed_rates

__all__ = ["FlexAscentSim", "ALPHA_LIMIT_RAD"]

#: strip theory is linear; beyond ~29 deg it is meaningless, so alpha is clamped
ALPHA_LIMIT_RAD = 0.5


def _engine_with_gimbal(engine: EngineConfig, gimbal_max_rad: float) -> EngineConfig:
    """main.py's ``engine_from_spec`` leaves the gimbal at the EngineConfig default; TVC needs authority."""
    if float(getattr(engine, "gimbal_max_rad", 0.0)) >= gimbal_max_rad:
        return engine
    try:
        return dataclasses.replace(engine, gimbal_max_rad=gimbal_max_rad)
    except TypeError as e:                       # not a dataclass / different field name
        raise RuntimeError(
            "EngineConfig has no settable 'gimbal_max_rad'; construct the engine with a non-zero "
            "gimbal limit explicitly") from e


class FlexAscentSim:
    """Deterministic pitch-plane flexible ascent loop. See module docstring."""

    def __init__(self, runtime: FlexRuntime, state0: VehicleState, propellant_mass_kg: float, *,
                 dt: float = 0.01, q_scale: float = 1.0, sas_enabled: bool = True) -> None:
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be finite and > 0 (got {dt!r})")
        if not (math.isfinite(q_scale) and q_scale >= 0.0):
            raise ValueError(f"q_scale must be finite and >= 0 (got {q_scale!r})")
        n_c = 0 if runtime.coupler is None else runtime.coupler.n_modes
        if state0.n_modes != n_c:
            raise ValueError(f"state has {state0.n_modes} modal coordinates, coupler has {n_c}")
        sc = runtime.scenario
        self._rt = runtime
        self._spec = sc.spec
        self._state = state0
        self._prop = float(propellant_mass_kg)
        self._q_scale = float(q_scale)
        self._bodies = [EARTH_BODY]
        self._engine = _engine_with_gimbal(
            EngineConfig(sc.spec.name, sc.spec.max_thrust_n, sc.spec.isp_s, sc.spec.isp_sl_s),
            math.radians(sc.spec.max_gimbal_deg))
        self._x_noz = float(runtime.beam.x_nozzle_m if runtime.beam.x_nozzle_m is not None else 0.0)
        # zeroth/first/second moments of c'(x) about the nozzle plane (exact enough: fine trapezoid)
        al = runtime.aero_load
        x = np.linspace(float(al.x_knots_m[0]), float(al.x_knots_m[-1]), 2001)
        c = al.evaluate(x)
        dx = np.diff(x)
        trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * dx))   # noqa: E731
        self._m0, self._m1, self._m2 = trap(c), trap(c * x), trap(c * x * x)
        self._tick = 0
        self.sas_enabled = bool(sas_enabled)
        self.last_sas_diag = None
        # --- compatibility surface used by main.py (mirrors SimulationPipeline) -------------
        self._config = SimpleNamespace(dt=float(dt))
        self._latest = SimpleNamespace(position_eci=state0.position_eci, velocity_eci=state0.velocity_eci)
        self.registry = SimpleNamespace(latest=self._latest)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_runtime(cls, runtime: FlexRuntime, *, dt: float = 0.01, q_scale: float = 1.0,
                     alpha_deg: Optional[float] = None, earth_position_eci=None,
                     sas_enabled: bool = True) -> "FlexAscentSim":
        sc = runtime.scenario
        if alpha_deg is not None:
            sc = dataclasses.replace(sc, gust_alpha_deg=float(alpha_deg))
        r, v = ascent_initial_vectors(
            sc, np.zeros(3) if earth_position_eci is None else earth_position_eci, EARTH_RADIUS_MEAN)
        m = 0 if runtime.coupler is None else runtime.coupler.n_modes
        state0 = make_state(
            position_eci=r, velocity_eci=v, quaternion=[1.0, 0.0, 0.0, 0.0], omega_body=[0.0, 0.0, 0.0],
            mass=sc.initial_mass_kg, time=0.0,
            eta=np.zeros(m) if m else None, eta_dot=np.zeros(m) if m else None)
        return cls(runtime, state0, sc.initial_propellant_kg, dt=dt, q_scale=q_scale, sas_enabled=sas_enabled)

    @classmethod
    def from_scenario(cls, scenario: FlexScenario, **kw) -> "FlexAscentSim":
        build_kw = {k: kw.pop(k) for k in ("notch_enabled", "coupling_enabled") if k in kw}
        return cls.from_runtime(build_flex_runtime(scenario, **build_kw), **kw)

    # ------------------------------------------------------------------ read-only surface
    @property
    def state(self) -> VehicleState:
        return self._state

    @property
    def propellant_mass(self) -> float:
        return self._prop

    @property
    def tick_count(self) -> int:
        return self._tick

    @property
    def runtime(self) -> FlexRuntime:
        return self._rt

    # ------------------------------------------------------------------ one tick
    def tick(self, control: ControlInput = ControlInput()) -> VehicleState:
        s, rt, spec = self._state, self._rt, self._spec
        dt = self._config.dt
        coupler = rt.coupler

        f = 0.0 if spec.propellant_mass_kg <= 0.0 else min(max(self._prop / spec.propellant_mass_kg, 0.0), 1.0)
        _, x_cg, i_cg = rt.beam.rigid_body_properties(f)
        shapes = coupler.shapes_at_mass(self._prop) if coupler is not None else None

        # ---- SAS: the single call site (see module docstring) ----------------------------
        cmd = control
        if self.sas_enabled:
            sensed = None
            if shapes is not None:
                sensed = imu_sensed_rates(s.omega_body, shapes.dphi_imu, s.eta_dot)
                rt.sas.set_notch_frequency_hz(float(shapes.freq_hz[0]))     # schedule notch on f1(t)
            cmd, self.last_sas_diag = rt.sas.step(s, control, dt, sensed_rates=sensed)
        else:
            self.last_sas_diag = None

        # ---- atmosphere / flight condition ---------------------------------------------
        t_enu = T_ENU_to_body(s.quaternion)
        r_b2e = t_enu.T
        atm = atmosphere_from_eci(s.position_eci, EARTH_RADIUS_MEAN)
        speed = s.speed
        q_dyn = self._q_scale * float(atm.dynamic_pressure_at_speed(speed))
        v_body = t_enu @ s.velocity_eci
        alpha = 0.0
        if speed > 1.0:
            alpha = float(np.clip(math.atan2(v_body[2], v_body[0]), -ALPHA_LIMIT_RAD, ALPHA_LIMIT_RAD))
        rate = float(s.omega_body[1])

        # ---- rigid aero (strip theory on the shared AeroLoadModel) ---------------------------
        g0 = self._m0
        h0 = self._m1 - x_cg * self._m0
        h2 = self._m2 - 2.0 * x_cg * self._m1 + x_cg * x_cg * self._m0
        if speed > 0.01:
            n_up = q_dyn * (g0 * alpha - h0 * rate / speed)
            m_y = q_dyn * (h0 * alpha - h2 * rate / speed)
        else:
            n_up = m_y = 0.0
        drag = q_dyn * spec.cd * spec.ref_area_m2
        f_aero_body = np.array([-drag, 0.0, -n_up])
        tau_aero = np.array([0.0, m_y, 0.0])

        # ---- propulsion ----------------------------------------------------------------
        prop = compute_propulsion(
            self._engine, throttle=cmd.throttle, atm_pressure=atm.pressure,
            gimbal_pitch=cmd.gimbal_pitch, gimbal_yaw=cmd.gimbal_yaw, propellant_remaining=self._prop)
        f_thrust_body = np.asarray(prop.thrust_body, dtype=np.float64) if prop.is_active else np.zeros(3)
        r_noz = np.array([self._x_noz - x_cg, 0.0, 0.0])
        tau_thrust = np.cross(r_noz, f_thrust_body)

        # ---- assemble + integrate --------------------------------------------------------
        inertia = np.diag([0.5 * s.mass * (0.5 * spec.diameter_m) ** 2, i_cg, i_cg])
        f_nongrav_eci = r_b2e @ (f_thrust_body + f_aero_body)
        bodies = self._bodies
        deriv = build_deriv_fn(f_nongrav_eci, tau_thrust + tau_aero, inertia, s.mass,
                               accel_fn=lambda r: gravity_acceleration(r, bodies, include_j2=False))

        dm = prop.mass_flow_rate * dt if prop.is_active else 0.0
        new_prop = max(0.0, self._prop - dm)
        new_mass = s.mass - (self._prop - new_prop)

        modal = None
        if coupler is not None:
            thrust = (ThrustCondition(float(np.linalg.norm(f_thrust_body)),
                                      float(prop.gimbal_angle_pitch), float(prop.gimbal_angle_yaw))
                      if prop.is_active else None)
            modal = coupler.prepare_tick(
                shapes, flight=FlightCondition(q_dyn, alpha, speed), thrust=thrust, mass_kg=s.mass,
                inertia_inv_body=np.linalg.inv(inertia), r_body_to_eci=r_b2e, r_nozzle_body=r_noz,
                x_cg_m=x_cg)

        new_state = integrate_state(deriv, s, dt, new_mass=new_mass, modal=modal)

        self._state, self._prop = new_state, new_prop
        self._tick += 1
        self._latest.position_eci, self._latest.velocity_eci = new_state.position_eci, new_state.velocity_eci
        return new_state