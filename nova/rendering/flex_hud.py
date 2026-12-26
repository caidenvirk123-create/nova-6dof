"""
nova.rendering.flex_hud
=======================
Structural / aeroelastic HUD panel and exaggerated airframe-bending overlay (v3.0.0, Stage 4).

Design
------
* Everything that can be decided without a display (text rows, colours, unit formatting, visual
  scale clamping, centre-line geometry) is a PURE function and unit-tested headless.
* The two draw functions only need a ``pygame.Surface`` (an off-screen SRCALPHA surface works)
  and a ``pygame.font.Font``; no ``pygame.display`` is required.
* The existing rocket sprite is NOT warped (draw_vehicle_marker's geometry is its own business).
  The bent airframe is drawn as a wireframe overlay on top of the rigid sprite: sprite = undeformed
  reference, wireframe = deformed shape, coloured by local stress utilisation.

Visual-scale constants
----------------------
FLEX_VISUAL_SCALES        (20.0, 30.0, 50.0, AUTO)   cycled with V          (AUTO = 0.0)
DEFAULT_VISUAL_SCALE      30.0
MAX_VISUAL_SCALE          50.0    hard clamp for any numeric request
MAX_BEND_FRACTION         0.12    peak lateral offset never exceeds 12 % of the drawn length
AUTO_TARGET_FRACTION      0.05    AUTO aims for a 5 % peak offset ...
AUTO_MAX_SCALE            1000.0  ... but never magnifies more than this
MIN_DRAW_PX               24.0    overlay suppressed if the airframe is shorter than this on screen

Keep in mind that real deflections are small: 20-50x of a 10 mm nominal tip deflection on a 57 m
vehicle is ~0.5 m (≈ 1 % of length) and barely visible; AUTO exists for that case and the HUD
always prints the scale actually applied so the picture is never mistaken for true geometry.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np
import pygame

from nova.structural.flex_telemetry import (
    FlexTelemetry, NOTCH_DETUNE_WARN_PCT, MARGIN_PCT_CAP, WARN_UTILIZATION,
)

__all__ = [
    "FLEX_VISUAL_SCALES", "DEFAULT_VISUAL_SCALE", "MAX_VISUAL_SCALE", "MAX_BEND_FRACTION",
    "AUTO_TARGET_FRACTION", "AUTO_MAX_SCALE", "MIN_DRAW_PX",
    "status_color", "util_color", "format_deflection", "format_stress_mpa", "format_margin",
    "scale_label", "panel_rows", "effective_visual_scale", "flex_centerline_px",
    "draw_structural_panel", "draw_flexed_airframe",
]

AUTO = 0.0
FLEX_VISUAL_SCALES: Tuple[float, ...] = (20.0, 30.0, 50.0, AUTO)
DEFAULT_VISUAL_SCALE = 30.0
MAX_VISUAL_SCALE = 50.0
MAX_BEND_FRACTION = 0.12
AUTO_TARGET_FRACTION = 0.05
AUTO_MAX_SCALE = 1000.0
MIN_DRAW_PX = 24.0

Color = Tuple[int, int, int]
COL_NOMINAL: Color = (60, 220, 140)
COL_WARN: Color = (255, 196, 64)
COL_FAIL: Color = (255, 84, 92)
COL_RIGID: Color = (140, 146, 158)
COL_TEXT: Color = (228, 232, 240)
COL_MUTED: Color = (130, 138, 150)
COL_WIRE: Color = (50, 255, 255)

_STATUS_COLORS = {
    "NOMINAL": COL_NOMINAL, "WARNING": COL_WARN, "FAILURE": COL_FAIL,
    "DIVERGED": COL_FAIL, "RIGID": COL_RIGID,
}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def status_color(status: str) -> Color:
    return _STATUS_COLORS.get(status, COL_TEXT)


def util_color(utilization: float) -> Color:
    """σ/σ_allow -> nominal / warning / failure colour."""
    if utilization > 1.0:
        return COL_FAIL
    if utilization >= WARN_UTILIZATION:
        return COL_WARN
    return COL_NOMINAL


def format_deflection(w_m: float) -> str:
    """|w| as mm (< 10 cm), cm (< 1 m) or m."""
    a = abs(float(w_m))
    if a < 0.1:
        return f"{a * 1e3:.2f} mm"
    if a < 1.0:
        return f"{a * 1e2:.1f} cm"
    return f"{a:.2f} m"


def format_stress_mpa(sigma_pa: float) -> str:
    return f"{sigma_pa / 1e6:.1f} MPa"


def format_margin(tm: FlexTelemetry) -> str:
    if not tm.stress_available:
        return "N/A"
    if tm.structural_failure:
        return f"OVER ALLOW  MS {tm.margin_pct:+.0f}%"
    if tm.margin_pct >= MARGIN_PCT_CAP:
        return f"MS >+{MARGIN_PCT_CAP:.0f}%"
    return f"MS {tm.margin_pct:+.0f}%"


def scale_label(scale: float) -> str:
    return "AUTO" if scale <= 0.0 else f"x{scale:g}"


def panel_rows(tm: FlexTelemetry) -> List[Tuple[str, str, str]]:
    """(label, value, status) rows of the structural panel. Pure; no pygame needed."""
    if tm.n_modes == 0:
        return [("MODE 1 / 2", "-- / -- Hz", "RIGID"), ("TIP DEFL", "--", "RIGID"),
                ("MAX BEND", "--", "RIGID"), ("MARGIN", "RIGID AIRFRAME", "RIGID"),
                ("SAS NOTCH", "RIGID", "RIGID")]
    if not tm.valid:
        return [("MODE 1 / 2", "--", "DIVERGED"), ("TIP DEFL", "NON-FINITE", "DIVERGED"),
                ("MAX BEND", "--", "DIVERGED"), ("MARGIN", "MODAL STATE DIVERGED", "DIVERGED"),
                ("SAS NOTCH", tm.notch_state, "WARNING")]
    f2 = f"{tm.f2_hz:.2f}" if tm.n_modes > 1 else "--"
    bend = (f"{format_stress_mpa(tm.peak_sigma_pa)} @ {tm.worst_x_m:.0f} m"
            if tm.stress_available else "N/A")
    if tm.notch_state == "ACTIVE":
        det = abs(tm.notch_detune_pct) > NOTCH_DETUNE_WARN_PCT
        notch = f"ACTIVE @ {tm.notch_freq_hz:.2f} Hz" + (" DETUNED" if det else "")
        notch_status = "WARNING" if det else "NOMINAL"
    elif tm.notch_state == "BYPASSED":
        notch, notch_status = "BYPASSED", "WARNING"
    else:
        notch, notch_status = tm.notch_state, "RIGID"
    rows = [
        ("MODE 1 / 2", f"{tm.f1_hz:.2f} / {f2} Hz", "NOMINAL"),
        ("TIP DEFL", format_deflection(tm.w_max_m), "NOMINAL"),
        ("MAX BEND", bend, tm.status if tm.stress_available else "NOMINAL"),
        ("MARGIN", format_margin(tm), tm.status if tm.stress_available else "NOMINAL"),
    ]
    if tm.notch_state == "ACTIVE" and tm.notch_attenuation_db > 0.0:
        rows.append(("NOTCH @ f1", f"{tm.notch_attenuation_db:.0f} dB",
                     "NOMINAL" if tm.notch_attenuation_db >= 20.0 else "WARNING"))
    rows.append(("SAS NOTCH", notch, notch_status))
    return rows


def effective_visual_scale(requested: float, w_max_m: float, length_m: float) -> float:
    """
    Visual magnification actually applied to the deflection.

    numeric request -> min(request, MAX_VISUAL_SCALE, MAX_BEND_FRACTION·L / w_max)
    AUTO (<= 0)     -> clamp(AUTO_TARGET_FRACTION·L / w_max, 1, AUTO_MAX_SCALE) (then the bend cap)
    """
    if not (math.isfinite(w_max_m) and math.isfinite(length_m)) or length_m <= 0.0:
        return 1.0
    w = abs(w_max_m)
    if requested <= 0.0:
        s = 1.0 if w < 1e-12 else min(AUTO_MAX_SCALE, max(1.0, AUTO_TARGET_FRACTION * length_m / w))
    else:
        s = min(float(requested), MAX_VISUAL_SCALE)
    if w > 1e-12:
        s = min(s, MAX_BEND_FRACTION * length_m / w)
    return float(max(s, 0.0))


def flex_centerline_px(x_m, w_m, length_m: float, origin_px: Tuple[float, float],
                       heading_rad: float, m2px: float, scale: float) -> np.ndarray:
    """
    Screen-space (N, 2) centre line of the (exaggerated) deformed airframe.

    The undeformed axis is centred on ``origin_px`` and runs along ``heading_rad`` (screen angle,
    y down) with the nose at x = L. Positive w (UP in the beam model) is drawn toward the LEFT
    of the heading direction. ``scale = 0`` gives the straight rigid axis.
    """
    x = np.asarray(x_m, dtype=np.float64)
    w = np.asarray(w_m, dtype=np.float64)
    u = np.array([math.cos(heading_rad), math.sin(heading_rad)])
    n = np.array([math.sin(heading_rad), -math.cos(heading_rad)])
    s = (x - 0.5 * length_m) * m2px
    lat = w * scale * m2px
    return np.asarray(origin_px, dtype=np.float64) + s[:, None] * u + lat[:, None] * n


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_structural_panel(surface: pygame.Surface, topleft: Tuple[int, int], tm: FlexTelemetry,
                          font: pygame.font.Font, *, font_head: Optional[pygame.font.Font] = None,
                          scale_text: str = "x30", coupling_on: bool = True,
                          width: int = 236) -> pygame.Rect:
    """Draw the STRUCTURE / AEROELASTIC panel; returns its rect."""
    font_head = font_head or font
    rows = panel_rows(tm)
    row_h = font.get_linesize() + 3
    head_h = font_head.get_linesize() + 8
    bar_h = 18
    foot_h = 2 * (font.get_linesize() + 1) + 8
    height = head_h + len(rows) * row_h + bar_h + foot_h
    x, y = int(topleft[0]), int(topleft[1])
    rect = pygame.Rect(x, y, width, height)

    bg = pygame.Surface((width, height), pygame.SRCALPHA)
    bg.fill((6, 8, 12, 205))
    pygame.draw.rect(bg, (210, 215, 225, 150), bg.get_rect(), 1)
    surface.blit(bg, rect.topleft)

    surface.blit(font_head.render("STRUCTURE / AEROELASTIC", True, COL_MUTED), (x + 12, y + 6))
    cy = y + head_h
    for label, value, status in rows:
        surface.blit(font.render(label, True, COL_MUTED), (x + 12, cy))
        v = font.render(value, True, status_color(status))
        surface.blit(v, (x + width - 12 - v.get_width(), cy))
        cy += row_h

    # utilisation bar 0 .. 125 % of allowable, ticks at WARN and 100 %
    bx, bw = x + 12, width - 24
    pygame.draw.rect(surface, (30, 34, 42), (bx, cy + 4, bw, 6))
    if tm.n_modes > 0 and tm.valid and tm.stress_available:
        fill = int(bw * min(tm.utilization, 1.25) / 1.25)
        pygame.draw.rect(surface, util_color(tm.utilization), (bx, cy + 4, fill, 6))
    for frac in (WARN_UTILIZATION, 1.0):
        tx = bx + int(bw * frac / 1.25)
        pygame.draw.line(surface, COL_TEXT, (tx, cy + 2), (tx, cy + 12), 1)
    cy += bar_h

    foot = (f"VIS {scale_text} [V]   COUPLING {'ON' if coupling_on else 'OFF'} [F]",
            "NOTCH TOGGLE [N]   HIDE [H]")
    for line in foot:
        surface.blit(font.render(line, True, COL_MUTED), (x + 12, cy))
        cy += font.get_linesize() + 1
    return rect


def draw_flexed_airframe(surface: pygame.Surface, tm: FlexTelemetry, *,
                         origin_px: Tuple[float, float], heading_rad: float, m2px: float,
                         length_m: float, radius_m_at: Callable[[float], float],
                         requested_scale: float = DEFAULT_VISUAL_SCALE,
                         n_draw: int = 33) -> float:
    """
    Draw the exaggerated deformed airframe wireframe over the rigid sprite.

    Returns the visual scale actually applied, or 0.0 when nothing was drawn (rigid airframe,
    diverged state, or airframe too small on screen) – in which case the straight rigid sprite
    the caller already drew is the whole picture.
    """
    if tm.n_modes == 0 or not tm.valid or tm.x_profile_m.size < 2:
        return 0.0
    if not (math.isfinite(m2px) and m2px > 0.0) or length_m * m2px < MIN_DRAW_PX:
        return 0.0
    scale = effective_visual_scale(requested_scale, tm.w_max_m, length_m)

    # resample the profile on a uniform grid so outline width / stress colouring are even
    xs = np.linspace(float(tm.x_profile_m[0]), float(tm.x_profile_m[-1]), max(int(n_draw), 3))
    ws = np.interp(xs, tm.x_profile_m, tm.w_profile_m)
    p = flex_centerline_px(xs, ws, length_m, origin_px, heading_rad, m2px, scale)
    if not np.all(np.isfinite(p)):
        return 0.0

    t = np.gradient(p, axis=0)
    nrm = np.hypot(t[:, 0], t[:, 1])
    nrm[nrm < 1e-9] = 1.0
    t = t / nrm[:, None]
    nvec = np.stack([-t[:, 1], t[:, 0]], axis=1)
    r_px = np.maximum(1.5, np.array([radius_m_at(float(x)) for x in xs]) * m2px)
    left = p + nvec * r_px[:, None]
    right = p - nvec * r_px[:, None]

    pygame.draw.lines(surface, COL_WIRE, False, [tuple(q) for q in left], 1)
    pygame.draw.lines(surface, COL_WIRE, False, [tuple(q) for q in right], 1)
    for i in (0, -1):
        pygame.draw.line(surface, COL_WIRE, tuple(left[i]), tuple(right[i]), 1)

    if tm.stress_available and tm.allowable_pa > 0.0 and tm.x_stress_m.size > 1:
        util = np.interp(xs, tm.x_stress_m, tm.sigma_stress_pa) / tm.allowable_pa
    else:
        util = np.zeros_like(xs)
    for i in range(len(xs) - 1):
        pygame.draw.line(surface, util_color(float(util[i])), tuple(p[i]), tuple(p[i + 1]), 2)
    return scale