"""
Stage 4 (Milestone 4) – telemetry, HUD helpers and closed-loop regression for v3.0.0.

Two groups
----------
A. SELF-CONTAINED (run against the real Stage 1-3 code, no pipeline needed):
   telemetry builder, frequency schedule, stress threshold, notch states, HUD geometry/format,
   headless drawing, warp limit, rigid-body (n_modes == 0) defaults.
B. CLOSED-LOOP (tests 1-3 of the milestone + backward compat). Bound to
   ``nova.structural.flex_ascent.FlexAscentSim`` (real integrator + Stage-3 coupler + SAS/notch).
   NEVER EXECUTED by the author (no repo access): expect first-run tuning.

Thresholds marked TUNE are first guesses; the SAS gains they depend on are untuned (v3_presets).
"""
from __future__ import annotations

import dataclasses
import math
import os
from types import SimpleNamespace
from typing import List

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from nova.core.pipeline import ControlInput
from nova.rendering import flex_hud as hud
from nova.structural.flex_ascent import FlexAscentSim
from nova.specs.v3_presets import V3_SCENARIOS, build_flex_runtime
from nova.structural.flex_telemetry import (
    NO_FLEX, FlexTelemetry, FlexTelemetryProbe, build_flex_telemetry, max_stable_warp,
    WARN_UTILIZATION,
)

SCENARIO = V3_SCENARIOS["maxq_flex"]


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runtime():
    return build_flex_runtime(SCENARIO)


@pytest.fixture(scope="module")
def coupler(runtime):
    return runtime.coupler


@pytest.fixture(scope="module")
def font():
    pygame.font.init()
    return pygame.font.Font(None, 14)


def _prop_full() -> float:
    return SCENARIO.spec.propellant_mass_kg


def _sas(active: bool, f_hz: float = 0.0):
    return SimpleNamespace(notch_active=active, notch_freq_hz=f_hz)


def _tm(coupler, eta, prop=None, sas_diag=None):
    prop = _prop_full() if prop is None else prop
    return build_flex_telemetry(coupler, eta, np.zeros(len(eta)), prop, sas_diag=sas_diag)


def _unit_eta(coupler):
    e = np.zeros(coupler.n_modes)
    e[0] = 1.0
    return e


# ---------------------------------------------------------------------------
# A1  rigid-body defaults / backward compatibility (n_modes == 0)
# ---------------------------------------------------------------------------

def test_no_modes_gives_safe_rigid_defaults():
    for tm in (NO_FLEX,
               build_flex_telemetry(None, None, None, math.inf),
               FlexTelemetryProbe(None).sample(SimpleNamespace(), math.inf)):
        assert tm.n_modes == 0 and not tm.active
        assert tm.status == "RIGID" and tm.notch_state == "RIGID"
        assert tm.w_max_m == 0.0 and tm.peak_sigma_pa == 0.0 and not tm.structural_failure
        assert tm.eta.size == 0 and tm.x_profile_m.size == 0 and tm.freq_hz.size == 0
        assert not tm.eta.flags.writeable


def test_state_without_modal_coordinates_returns_no_flex(coupler):
    probe = FlexTelemetryProbe(coupler)
    assert probe.sample(SimpleNamespace(omega_body=np.zeros(3)), 1e5) is NO_FLEX
    assert probe.sample(SimpleNamespace(eta=np.zeros(0), eta_dot=np.zeros(0)), 1e5) is NO_FLEX


def test_rigid_hud_rows_and_no_overlay(font):
    rows = hud.panel_rows(NO_FLEX)
    assert dict((r[0], r[1]) for r in rows)["SAS NOTCH"] == "RIGID"
    surf = pygame.Surface((300, 200), pygame.SRCALPHA)
    before = pygame.image.tostring(surf, "RGBA")
    applied = hud.draw_flexed_airframe(surf, NO_FLEX, origin_px=(150, 100), heading_rad=0.0, m2px=3.0,
                                       length_m=57.5, radius_m_at=lambda x: 2.0)
    assert applied == 0.0
    assert pygame.image.tostring(surf, "RGBA") == before     # untouched: straight rigid sprite only


# ---------------------------------------------------------------------------
# A2  frequency schedule during propellant burn
# ---------------------------------------------------------------------------

def test_frequencies_climb_smoothly_as_propellant_depletes(coupler):
    masses = np.linspace(_prop_full(), 0.0, 400)
    e = _unit_eta(coupler)
    f1 = np.array([_tm(coupler, e, m).f1_hz for m in masses])
    f2 = np.array([_tm(coupler, e, m).f2_hz for m in masses])
    assert np.all(np.isfinite(f1)) and np.all(f1 > 0.0)
    assert np.all(f2 > f1)
    assert np.all(np.diff(f1) >= -1e-9), "f1 must not fall while propellant is burned"
    assert np.max(np.abs(np.diff(f1) / f1[:-1])) < 0.05, "f1(m) must be smooth, no jumps"
    assert f1[-1] / f1[0] > 2.0, "dry/wet frequency ratio should be large for a ~15:1 mass ratio"


def test_telemetry_frequencies_match_mode_table(coupler):
    e = _unit_eta(coupler)
    for f in (0.0, 0.25, 0.7, 1.0):
        tm = _tm(coupler, e, f * _prop_full())
        np.testing.assert_allclose(tm.freq_hz, coupler.table.at(f).freq_hz, rtol=1e-12)
        assert tm.prop_fraction == pytest.approx(f)


# ---------------------------------------------------------------------------
# A3  deflection profile vs an independent beam solve
# ---------------------------------------------------------------------------

def test_profile_matches_direct_beam_solve_at_a_grid_fraction(coupler):
    table = coupler.table
    f = float(table.fractions[8])                       # on the interpolation grid -> exact mode data
    modes = table.beam.solve(coupler.n_modes, f)
    eta = np.array([0.02, -0.01, 0.004])[:coupler.n_modes]
    tm = _tm(coupler, eta, f * _prop_full())
    L = table.beam.length_m
    assert tm.x_profile_m[0] == pytest.approx(0.0) and tm.x_profile_m[-1] == pytest.approx(L)
    assert np.all(np.diff(tm.x_profile_m) > 0.0)
    w_ref = modes.shape(tm.x_profile_m) @ eta
    scale = max(np.max(np.abs(w_ref)), 1e-12)
    np.testing.assert_allclose(tm.w_profile_m, w_ref, atol=2e-2 * scale)
    assert tm.w_max_m >= abs(tm.w_tip_m) - 1e-15
    assert tm.w_max_mm == pytest.approx(tm.w_max_m * 1e3)


def test_zero_modal_state_is_straight_and_unstressed(coupler):
    tm = _tm(coupler, np.zeros(coupler.n_modes))
    assert tm.valid and tm.w_max_m == 0.0 and tm.peak_sigma_pa == 0.0
    assert tm.status == "NOMINAL" and not tm.structural_failure
    assert tm.modal_energy_j == 0.0
    assert tm.margin_pct == hud.MARGIN_PCT_CAP


# ---------------------------------------------------------------------------
# A4  stress / margin / failure flag (analytic threshold – σ is linear in η)
# ---------------------------------------------------------------------------

def test_failure_flag_flips_exactly_at_allowable(coupler):
    unit = _tm(coupler, _unit_eta(coupler))
    assert unit.stress_available and unit.peak_sigma_pa > 0.0
    k_allow = unit.allowable_pa / unit.peak_sigma_pa            # η scale at σ = allowable
    below = _tm(coupler, _unit_eta(coupler) * 0.99 * k_allow)
    above = _tm(coupler, _unit_eta(coupler) * 1.01 * k_allow)
    assert not below.structural_failure and below.status == "WARNING"
    assert below.utilization == pytest.approx(0.99, rel=1e-6) and below.margin_pct > 0.0
    assert above.structural_failure and above.status == "FAILURE"
    assert above.utilization == pytest.approx(1.01, rel=1e-6) and above.margin_pct < 0.0
    assert above.safety_factor < 1.0 < below.safety_factor
    assert not above.yield_exceeded                              # allowable = yield / 1.25
    over_yield = _tm(coupler, _unit_eta(coupler) * 1.30 * k_allow)
    assert over_yield.yield_exceeded and over_yield.structural_failure


def test_nominal_below_warning_threshold(coupler):
    unit = _tm(coupler, _unit_eta(coupler))
    tm = _tm(coupler, _unit_eta(coupler) * 0.5 * unit.allowable_pa / unit.peak_sigma_pa)
    assert tm.utilization < WARN_UTILIZATION and tm.status == "NOMINAL"


def test_nonfinite_modal_state_is_flagged_not_raised(coupler):
    e = _unit_eta(coupler)
    e[0] = np.nan
    tm = _tm(coupler, e)
    assert not tm.valid and tm.status == "DIVERGED"
    assert np.isfinite(tm.allowable_pa) and not tm.structural_failure
    assert hud.panel_rows(tm)[3][1] == "MODAL STATE DIVERGED"


def test_modal_energy_formula(coupler):
    e = np.array([0.01, 0.0, 0.0])[:coupler.n_modes]
    ed = np.array([0.02, 0.0, 0.0])[:coupler.n_modes]
    tm = build_flex_telemetry(coupler, e, ed, _prop_full())
    w1 = 2.0 * math.pi * tm.f1_hz
    assert tm.modal_energy_j == pytest.approx(0.5 * (ed[0] ** 2 + (w1 * e[0]) ** 2), rel=1e-12)


# ---------------------------------------------------------------------------
# A5  SAS notch status mapping
# ---------------------------------------------------------------------------

def test_notch_status_mapping(coupler):
    e = np.zeros(coupler.n_modes)
    f1 = _tm(coupler, e).f1_hz
    act = _tm(coupler, e, sas_diag=_sas(True, f1 * 1.02))
    assert act.notch_state == "ACTIVE" and act.notch_detune_pct == pytest.approx(2.0, abs=1e-6)
    assert dict((r[0], r[1]) for r in hud.panel_rows(act))["SAS NOTCH"].startswith("ACTIVE @")
    assert hud.panel_rows(act)[-1][2] == "NOMINAL"
    det = _tm(coupler, e, sas_diag=_sas(True, f1 * 1.3))
    assert "DETUNED" in hud.panel_rows(det)[-1][1] and hud.panel_rows(det)[-1][2] == "WARNING"
    byp = _tm(coupler, e, sas_diag=_sas(False))
    assert byp.notch_state == "BYPASSED" and hud.panel_rows(byp)[-1][1] == "BYPASSED"
    assert _tm(coupler, e, sas_diag=None).notch_state == "NO SAS"


# ---------------------------------------------------------------------------
# A6  HUD pure helpers + headless drawing (milestone test 4)
# ---------------------------------------------------------------------------

def test_format_helpers():
    assert hud.format_deflection(0.0124) == "12.40 mm"
    assert hud.format_deflection(-0.35) == "35.0 cm"
    assert hud.format_deflection(2.5) == "2.50 m"
    assert hud.format_stress_mpa(143.26e6) == "143.3 MPa"
    assert hud.scale_label(30.0) == "x30" and hud.scale_label(0.0) == "AUTO"


def test_status_and_util_colors_are_distinct():
    cols = {hud.util_color(0.1), hud.util_color(0.9), hud.util_color(1.1)}
    assert len(cols) == 3
    assert hud.status_color("NOMINAL") == hud.util_color(0.1)
    assert hud.status_color("FAILURE") == hud.status_color("DIVERGED") == hud.util_color(1.1)


def test_effective_visual_scale_clamps():
    L = 57.5
    assert hud.effective_visual_scale(1e6, 1e-3, L) == pytest.approx(hud.MAX_VISUAL_SCALE)
    s = hud.effective_visual_scale(50.0, 1.0, L)                       # 1 m tip would be 50 m -> capped
    assert s == pytest.approx(hud.MAX_BEND_FRACTION * L / 1.0)
    assert s * 1.0 <= hud.MAX_BEND_FRACTION * L + 1e-9
    assert hud.effective_visual_scale(0.0, 0.0, L) == 1.0               # AUTO, nothing to show
    a = hud.effective_visual_scale(0.0, 0.01, L)                        # AUTO magnifies small bending
    assert a == pytest.approx(hud.AUTO_TARGET_FRACTION * L / 0.01) and a > hud.MAX_VISUAL_SCALE
    assert hud.effective_visual_scale(30.0, float("nan"), L) == 1.0


def test_centerline_geometry():
    x = np.linspace(0.0, 50.0, 11)
    w = np.sin(np.pi * x / 50.0) * 0.1
    straight = hud.flex_centerline_px(x, w, 50.0, (100.0, 100.0), 0.0, 4.0, 0.0)
    assert np.allclose(straight[:, 1], 100.0)
    assert np.hypot(*(straight[-1] - straight[0])) == pytest.approx(50.0 * 4.0)
    bent = hud.flex_centerline_px(x, w, 50.0, (100.0, 100.0), 0.0, 4.0, 30.0)
    assert bent[5, 1] == pytest.approx(100.0 - 0.1 * 30.0 * 4.0)         # mid-span, toward screen-up
    assert bent[0, 1] == pytest.approx(100.0) and bent[-1, 1] == pytest.approx(100.0, abs=1e-9)
    twice = hud.flex_centerline_px(x, w, 50.0, (100.0, 100.0), 0.0, 4.0, 60.0)
    assert (100.0 - twice[5, 1]) == pytest.approx(2.0 * (100.0 - bent[5, 1]))   # linear in scale
    up = hud.flex_centerline_px(x, w, 50.0, (0.0, 0.0), -math.pi / 2, 4.0, 0.0)   # nose up on screen
    assert up[-1, 1] < up[0, 1]


def test_panel_draws_headless(coupler, font):
    unit = _tm(coupler, _unit_eta(coupler))
    tm = _tm(coupler, _unit_eta(coupler) * 1.2 * unit.allowable_pa / unit.peak_sigma_pa,
             sas_diag=_sas(True, unit.f1_hz))
    surf = pygame.Surface((400, 320), pygame.SRCALPHA)
    rect = hud.draw_structural_panel(surf, (10, 10), tm, font, scale_text="x30", coupling_on=True)
    assert rect.width == 236 and rect.height > 100 and surf.get_rect().contains(rect)
    assert pygame.mask.from_surface(surf).count() > 500


def test_flexed_airframe_draws_and_respects_clamp(coupler):
    unit = _tm(coupler, _unit_eta(coupler))
    tm = _tm(coupler, _unit_eta(coupler) * 0.8 * unit.allowable_pa / unit.peak_sigma_pa)
    surf = pygame.Surface((400, 400), pygame.SRCALPHA)
    L = tm.length_m
    applied = hud.draw_flexed_airframe(surf, tm, origin_px=(200, 200), heading_rad=-math.pi / 2,
                                       m2px=4.0, length_m=L, radius_m_at=lambda x: 1.8,
                                       requested_scale=50.0)
    assert 0.0 < applied <= hud.MAX_VISUAL_SCALE
    assert applied * tm.w_max_m <= hud.MAX_BEND_FRACTION * L + 1e-9
    assert pygame.mask.from_surface(surf).count() > 100
    tiny = pygame.Surface((50, 50), pygame.SRCALPHA)                    # zoomed out: suppressed
    assert hud.draw_flexed_airframe(tiny, tm, origin_px=(25, 25), heading_rad=0.0, m2px=0.1,
                                    length_m=L, radius_m_at=lambda x: 1.0) == 0.0


def test_max_stable_warp(coupler):
    w_max = float(np.max(coupler.table.at(0.0).omega_rad_s))
    for dt in (0.01, 0.002):
        w = max_stable_warp(coupler, dt)
        assert w >= 1 and (w & (w - 1)) == 0
        assert w * dt * w_max <= 1.0 or w == 1
        assert 2 * w * dt * w_max > 1.0
    assert max_stable_warp(None, 0.01) > 10 ** 6


# ---------------------------------------------------------------------------
# B  CLOSED-LOOP – bind this ONE function to your Stage-3 pipeline
# ---------------------------------------------------------------------------

def run_closed_loop(*, n_modes: int = 3, notch: bool = True, sas_gain_scale: float = 1.0,
                    q_scale: float = 1.0, alpha_deg: float = 2.0,
                    n_ticks: int = 4000, stride: int = 10) -> List[FlexTelemetry]:
    """Run ``maxq_flex`` closed loop (dt = 0.01 s) and return one FlexTelemetry every ``stride`` ticks."""
    sc = dataclasses.replace(SCENARIO, n_modes=n_modes, notch_enabled=notch,
                             sas_gain_scale=sas_gain_scale)
    sim = FlexAscentSim.from_scenario(sc, q_scale=q_scale, alpha_deg=alpha_deg)
    probe = FlexTelemetryProbe(sim.runtime.coupler)
    out: List[FlexTelemetry] = []
    for i in range(n_ticks):
        sim.tick(ControlInput(throttle=1.0))
        if i % stride == 0:
            out.append(probe.sample(sim.state, sim.propellant_mass, sas=sim.runtime.sas))
    return out


@pytest.fixture
def closed_loop():
    return run_closed_loop


def _energy(tms):
    return np.array([t.modal_energy_j for t in tms])


ENERGY_GROWTH_LIMIT = 25.0     # TUNE: later peak / early peak allowed during a notched ascent
F1_SAMPLE_STEP_LIMIT = 2e-2    # TUNE: max relative f1 change between samples (10 ticks) during burn


def test_closed_loop_notched_ascent_is_bounded_and_smooth(closed_loop):          # milestone test 1
    tms = closed_loop(notch=True)
    assert len(tms) > 100
    assert all(t.valid and t.n_modes > 0 for t in tms)
    for t in tms:
        assert np.all(np.isfinite(t.eta)) and np.isfinite(t.modal_energy_j) and np.isfinite(t.w_max_m)
        assert np.all(np.diff(t.x_profile_m) > 0.0)
    e = _energy(tms)
    early = max(float(np.max(e[: len(e) // 4])), 1e-12)
    assert float(np.max(e)) <= ENERGY_GROWTH_LIMIT * early
    assert not any(t.structural_failure for t in tms)
    f1 = np.array([t.f1_hz for t in tms])
    assert np.all(np.diff(f1) >= -1e-9) and f1[-1] > f1[0]
    assert np.max(np.abs(np.diff(f1) / f1[:-1])) < F1_SAMPLE_STEP_LIMIT
    assert all(t.notch_state == "ACTIVE" for t in tms)


def test_closed_loop_notch_bypass_increases_modal_response(closed_loop):          # milestone test 2
    on = closed_loop(notch=True, sas_gain_scale=4.0)
    off = closed_loop(notch=False, sas_gain_scale=4.0)
    for run in (on, off):
        assert all(t.valid for t in run), "bypassed or not, the run must not produce NaNs"
    assert all(t.notch_state == "BYPASSED" for t in off)

    def rms_tip(run):
        w = np.array([t.w_tip_m for t in run[len(run) // 2:]])
        return float(np.sqrt(np.mean(w ** 2)))

    assert rms_tip(off) > rms_tip(on)


def test_closed_loop_max_q_overload_triggers_failure_cleanly(closed_loop):        # milestone test 3
    tms = closed_loop(notch=True, q_scale=6.0, alpha_deg=8.0)
    first = next((i for i, t in enumerate(tms) if t.structural_failure), None)
    assert first is not None, "overload did not exceed the allowable stress (re-tune q_scale/alpha)"
    assert all(t.valid for t in tms[: first + 1])
    assert tms[first].status == "FAILURE" and tms[first].margin_pct < 0.0
    assert tms[first].utilization > 1.0 and tms[first].peak_sigma_pa > tms[first].allowable_pa
    assert all(t.margin_pct >= 0.0 for t in tms[:first])


def test_closed_loop_rigid_matches_no_flex(closed_loop):                          # backward compat
    tms = closed_loop(n_modes=0)
    assert len(tms) > 0 and all(t.n_modes == 0 and t.status == "RIGID" for t in tms)


# ---------------------------------------------------------------------------
# B2  loop wiring: SAS ownership, bookkeeping, coupling-off == rigid
# ---------------------------------------------------------------------------

def test_sas_is_called_exactly_once_per_tick():
    sim = FlexAscentSim.from_scenario(SCENARIO)
    orig, calls = sim.runtime.sas.step, []
    sim.runtime.sas.step = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    for _ in range(25):
        sim.tick(ControlInput(throttle=1.0))
    assert len(calls) == 25 == sim.tick_count


def test_sas_not_called_when_disabled():
    sim = FlexAscentSim.from_scenario(SCENARIO, sas_enabled=False)
    calls = []
    sim.runtime.sas.step = lambda *a, **k: calls.append(1)
    sim.tick(ControlInput(throttle=1.0))
    assert calls == [] and sim.last_sas_diag is None


def test_mass_and_propellant_bookkeeping():
    sim = FlexAscentSim.from_scenario(SCENARIO)
    p0 = sim.propellant_mass
    for _ in range(100):
        sim.tick(ControlInput(throttle=1.0))
    assert sim.propellant_mass < p0
    assert sim.state.mass == pytest.approx(SCENARIO.spec.dry_mass_kg + sim.propellant_mass, rel=1e-9)
    assert sim.state.n_modes == 3 and np.all(np.isfinite(sim.state.eta))


def test_coupling_off_and_notch_off_reproduces_rigid_trajectory():
    base = dataclasses.replace(SCENARIO, notch_enabled=False)
    flex = FlexAscentSim.from_scenario(base, coupling_enabled=False)
    rigid = FlexAscentSim.from_scenario(dataclasses.replace(base, n_modes=0))
    for _ in range(200):
        flex.tick(ControlInput(throttle=1.0))
        rigid.tick(ControlInput(throttle=1.0))
    np.testing.assert_allclose(flex.state.position_eci, rigid.state.position_eci, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(flex.state.omega_body, rigid.state.omega_body, rtol=1e-9, atol=1e-12)
    assert rigid.state.n_modes == 0


def test_sas_object_source_reports_attenuation_and_bypass():
    sim = FlexAscentSim.from_scenario(SCENARIO)
    probe = FlexTelemetryProbe(sim.runtime.coupler)
    for _ in range(5):
        sim.tick(ControlInput(throttle=1.0))
    on = probe.sample(sim.state, sim.propellant_mass, sas=sim.runtime.sas)
    assert on.notch_state == "ACTIVE" and on.notch_attenuation_db > 0.0
    assert any(r[0] == "NOTCH @ f1" for r in hud.panel_rows(on))
    sim.runtime.sas.set_notch_enabled(False)
    sim.tick(ControlInput(throttle=1.0))
    off = probe.sample(sim.state, sim.propellant_mass, sas=sim.runtime.sas)
    assert off.notch_state == "BYPASSED" and off.notch_attenuation_db == 0.0