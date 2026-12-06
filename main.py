"""
Project NOVA — Main Entry Point
===============================
Production 6-DoF aerospace flight simulator interactive engine.
Fully implements N-body rendering, dual control modes, navball, and mission conditions.
v2.1.0: modular Kerbal-style rocket builder, SpaceX/NASA styles, zoom scaling,
custom .json/.toml import/export, and launch-failure pad handling.
"""
import re
import subprocess
import sys
import math
import random
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pygame

# --- STRICT NOVA PIPELINE IMPORTS ---
from nova.core.pipeline import SimulationPipeline, PipelineConfig, ControlInput
from nova.core.state_vector import VehicleState
from nova.core.constants import EARTH_MU, EARTH_RADIUS_EQ
from nova.physics.propulsion import EngineConfig
from nova.physics.aerodynamics import AeroConfig
from nova.physics.orbital import GravBody, elements_from_state
from nova.vehicle.mass_model import point_mass
from nova.vehicle.component_graph import ComponentGraph, ComponentNode
from nova.rendering.viewport import (
    Viewport,
    ViewportConfig,
    SpaceBackdrop,
    SpacePalette,
    compute_camera_zoom_scale,
    load_space_grotesk_font,
    load_headline_font,
    load_body_font,
    draw_glass_panel,
    draw_space_headline,
    draw_ui_button,
    draw_builder_ui,
)
from nova.rendering.vehicle_render import draw_vehicle_marker
from nova.rendering.celestial import (
    CelestialRenderer, CelestialConfig, CelestialBodyDef, project_eci_to_screen, _camera_basis
)
from nova.specs.rocket_spec import (
    RocketSpec, RocketSpecError, PRESETS, CUSTOM_DEFAULTS,
    PART_CATALOG, VALID_VISUAL_STYLES, VISUAL_STYLE_LABELS,
)

# --- PHYSICAL CONSTANTS & SYSTEM DICTIONARIES ---
AU = 1.495978707e11
CUSTOM_DIR = Path(__file__).resolve().parent / "custom_rockets"

BODY_RADII_M = {
    "Sun":     696000e3,
    "Mercury": 2440e3,
    "Venus":   6052e3,
    "Earth":   6371e3,
    "Moon":    1737e3,
    "Mars":    3390e3,
    "Jupiter": 69911e3,
    "Saturn":  58232e3,
    "Uranus":  25362e3,
    "Neptune": 24622e3
}

SOLAR_SYSTEM = [
    {"name": "Sun",     "mu": 1.327e20,   "pos": [0.0, 0.0, 0.0],                    "col": (255, 255, 0)},
    {"name": "Mercury", "mu": 2.203e13,   "pos": [0.0, 57.9e9, 0.0],                 "col": (169, 169, 169)},
    {"name": "Venus",   "mu": 3.248e14,   "pos": [0.0, 108.2e9, 0.0],                "col": (255, 220, 100)},
    {"name": "Earth",   "mu": 3.986e14,   "pos": [0.0, 149.6e9, 0.0],                "col": (0, 100, 255)},
    {"name": "Moon",    "mu": 4.902e12,   "pos": [384400e3, 149.6e9, 0.0],           "col": (200, 200, 200)},
    {"name": "Mars",    "mu": 4.282e13,   "pos": [0.0, 227.9e9, 0.0],                "col": (188, 74, 40)},
    {"name": "Jupiter", "mu": 1.266e17,   "pos": [0.0, 778.5e9, 0.0],                "col": (210, 150, 100)},
    {"name": "Saturn",  "mu": 3.793e16,   "pos": [0.0, 1432e9, 0.0],                 "col": (210, 190, 130)},
    {"name": "Uranus",  "mu": 5.793e15,   "pos": [0.0, 2867e9, 0.0],                 "col": (100, 220, 220)},
    {"name": "Neptune", "mu": 6.836e15,   "pos": [0.0, 4515e9, 0.0],                 "col": (63, 84, 186)}
]

def fmt_time(t_sec: float) -> str:
    d = int(t_sec / 86400)
    h = int((t_sec % 86400) / 3600)
    m = int((t_sec % 3600) / 60)
    return f"T+ {d}d {h}h {m}m"

def create_graph(mass: float) -> ComponentGraph:
    graph = ComponentGraph()
    mc = point_mass("core", mass, [0.0, 0.0, 0.0])
    graph.add_node(ComponentNode("root", "Core Payload", mc, "core"))
    graph.calculate_mass_properties()
    return graph

def engine_from_spec(spec: RocketSpec) -> EngineConfig:
    # Same positional layout as the v2.0.0 presets: (name, thrust, isp_vac, isp_sl)
    return EngineConfig(spec.name, spec.max_thrust_n, spec.isp_s, spec.isp_sl_s)

# ==============================================================================
# UI Displays and Configuration Pre-Flights
# ==============================================================================

def draw_compass(screen, cx: float, cy: float, radius: float, az_deg: float, el_deg: float, font):
    pygame.draw.circle(screen, (6, 7, 10), (int(cx), int(cy)), int(radius))
    pygame.draw.circle(screen, (210, 215, 225), (int(cx), int(cy)), int(radius), 1)
    pygame.draw.circle(screen, (65, 70, 82), (int(cx), int(cy)), int(radius * 0.62), 1)
    pygame.draw.line(screen, (65, 70, 82), (cx - radius, cy), (cx + radius, cy), 1)
    pygame.draw.line(screen, (65, 70, 82), (cx, cy - radius), (cx, cy + radius), 1)
    for txt, ox, oy in [("N", 0, -radius - 14), ("E", radius + 14, 0), ("S", 0, radius + 14), ("W", -radius - 14, 0)]:
        t = font.render(txt, True, SpacePalette.TEXT_SECONDARY)
        screen.blit(t, (cx + ox - t.get_width() // 2, cy + oy - t.get_height() // 2))
    px = cx + (radius - 6) * math.cos(math.radians(az_deg - 90))
    py = cy + (radius - 6) * math.sin(math.radians(az_deg - 90))
    pygame.draw.line(screen, SpacePalette.STAR_WHITE, (cx, cy), (px, py), 2)
    pygame.draw.circle(screen, SpacePalette.EMERALD, (int(px), int(py)), 4)

def title_splash_loop(screen, w: int, h: int, font_hero, font_sub, font_prompt) -> None:
    """Minimalist deep-black futuristic NOVA loading/title screen."""
    backdrop = SpaceBackdrop(w, h, starfield=True, horizon=False)
    clk = pygame.time.Clock()
    rng = random.Random(90125)
    drift_stars = [
        [rng.uniform(0, w), rng.uniform(0, h), rng.uniform(6.0, 22.0), rng.randint(120, 255)]
        for _ in range(95)
    ]
    cx, cy = w // 2, h // 2 - 20
    t = 0.0

    while True:
        dt = clk.tick(60) / 1000.0
        t += dt
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            if ev.type in (pygame.MOUSEBUTTONDOWN, pygame.KEYDOWN):
                return

        backdrop.draw(screen)

        for st in drift_stars:
            st[0] = (st[0] - st[2] * dt) % w
            b = int(st[3] * (0.72 + 0.28 * math.sin(t * 1.2 + st[0] * 0.015)))
            b = max(40, min(255, b))
            screen.set_at((int(st[0]), int(st[1])), (b, b, b))

        reticle = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.line(reticle, (255, 255, 255, 26), (120, cy), (cx - 230, cy), 1)
        pygame.draw.line(reticle, (255, 255, 255, 26), (cx + 230, cy), (w - 120, cy), 1)
        pygame.draw.line(reticle, (255, 255, 255, 20), (cx, 60), (cx, cy - 110), 1)
        pygame.draw.line(reticle, (255, 255, 255, 20), (cx, cy + 120), (cx, h - 140), 1)
        for dx in range(-420, 421, 60):
            if abs(dx) >= 240:
                pygame.draw.line(reticle, (255, 255, 255, 45), (cx + dx, cy - 4), (cx + dx, cy + 4), 1)
        screen.blit(reticle, (0, 0))

        meta = font_prompt.render("PROJECT NOVA   //   6-DOF ORBITAL FLIGHT ENGINE", True, SpacePalette.TEXT_MUTED)
        screen.blit(meta, (cx - meta.get_width() // 2, cy - 96))

        draw_space_headline(
            screen, font_hero, "NOVA", cx, cy - 60,
            color=SpacePalette.STAR_WHITE,
            glow_color=SpacePalette.STAR_WHITE,
            tracking=14,
            underline_width=340,
            centered=True,
        )

        sub_txt = "N-Body Trajectory & Rigid-Body Attitude Simulation"
        sub_surf = font_sub.render(sub_txt, True, SpacePalette.TEXT_SECONDARY)
        screen.blit(sub_surf, (cx - sub_surf.get_width() // 2, cy + 58))

        pulse = int(160 + 90 * (0.5 + 0.5 * math.sin(t * 2.4)))
        prompt_rect = pygame.Rect(cx - 210, h - 104, 420, 38)
        draw_glass_panel(screen, prompt_rect, radius=0, corner_ticks=True)
        prompt_surf = font_prompt.render("CLICK ANYWHERE OR PRESS ANY KEY TO CONTINUE",
                                         True, (pulse, pulse, pulse))
        screen.blit(prompt_surf, (prompt_rect.centerx - prompt_surf.get_width() // 2,
                                  prompt_rect.centery - prompt_surf.get_height() // 2))

        pygame.display.flip()

# --- Native file picker, run in a separate process so it can never touch the
# --- Pygame/SDL event loop (Tk and SDL both want the macOS main thread).
_TK_PICKER = (
    "import tkinter as tk\n"
    "from tkinter import filedialog\n"
    "r = tk.Tk(); r.withdraw()\n"
    "print(filedialog.askopenfilename(title='Select NOVA rocket spec',"
    " filetypes=[('Rocket spec', '*.json *.toml')]))\n"
)

def native_pick_file(screen, font, font_head=None) -> Optional[Path]:
    """Returns the chosen path, None if cancelled. Raises RocketSpecError on failure."""
    if sys.platform == "darwin":
        cmd = ["osascript", "-e",
               'POSIX path of (choose file with prompt "Select NOVA rocket spec" of type {"json","toml"})']
    else:
        cmd = [sys.executable, "-c", _TK_PICKER]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError as e:
        raise RocketSpecError(f"Cannot open file picker: {e}")

    clk = pygame.time.Clock()
    w, h = screen.get_size()
    backdrop = SpaceBackdrop(w, h, starfield=True, horizon=False)
    cancel_rect = pygame.Rect(w // 2 - 90, h // 2 + 24, 180, 40)
    while proc.poll() is None:
        mpos = pygame.mouse.get_pos()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                proc.kill()
                sys.exit(0)
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                proc.terminate()
                return None
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and cancel_rect.collidepoint(ev.pos):
                proc.terminate()
                return None
        backdrop.draw(screen)
        draw_glass_panel(screen, (w // 2 - 260, h // 2 - 80, 520, 170), radius=0)
        if font_head is not None:
            draw_space_headline(screen, font_head, "FILE DIALOG ACTIVE", w // 2, h // 2 - 52, centered=True)
        else:
            t = font.render("FILE DIALOG ACTIVE", True, SpacePalette.STAR_WHITE)
            screen.blit(t, (w // 2 - t.get_width() // 2, h // 2 - 48))
        sub = font.render("Select a .json or .toml rocket specification.", True, SpacePalette.TEXT_SECONDARY)
        screen.blit(sub, (w // 2 - sub.get_width() // 2, h // 2 - 12))
        hov = cancel_rect.collidepoint(mpos)
        pygame.draw.rect(screen, (38, 16, 20) if hov else (16, 8, 10), cancel_rect)
        pygame.draw.rect(screen, SpacePalette.CORAL_RED, cancel_rect, 1)
        lbl = font.render("CANCEL", True, SpacePalette.CORAL_RED)
        screen.blit(lbl, (cancel_rect.centerx - lbl.get_width() // 2,
                          cancel_rect.centery - lbl.get_height() // 2))
        pygame.display.flip()
        clk.tick(30)

    out, err = proc.communicate()
    path = out.strip()
    if proc.returncode != 0 or not path:
        if not err.strip() or "-128" in err:   # user cancelled
            return None
        raise RocketSpecError("File picker failed: " + err.strip().splitlines()[-1])
    return Path(path)

def pre_launch_loop(
    screen,
    w: int,
    h: int,
    font,
    font_head=None,
    font_sm=None,
    start_mode: str = "select",
    initial_custom: Optional[RocketSpec] = None,
) -> Tuple[RocketSpec, float, float]:
    GREEN = SpacePalette.EMERALD
    RED = SpacePalette.CORAL_RED
    WHITE = SpacePalette.TEXT_PRIMARY
    SUB = SpacePalette.TEXT_SECONDARY
    PURE = SpacePalette.STAR_WHITE
    font_head = font_head or font
    font_sm = font_sm or font
    backdrop = SpaceBackdrop(w, h, starfield=True, horizon=False)

    presets = list(PRESETS.values())
    preset_desc = [
        ("01  LUNAR TRANSFER", "Optimised for Earth-Moon transfer, balanced propellant & high Isp"),
        ("02  INNER PLANETS", "High delta-v configuration tuned for Venus & Mars trajectories"),
        ("03  OUTER PLANETS", "Maximum propellant fraction for deep-system long-burn missions"),
        ("04  CUSTOM ROCKET", "Kerbal-style part builder, SpaceX/NASA styles, .json/.toml import & drop"),
    ]
    manual_fields = [
        ("Name", "name"),
        ("Dry Mass (kg)", "dry_mass_kg"),
        ("Propellant (kg)", "propellant_mass_kg"),
        ("Max Thrust (N)", "max_thrust_n"),
        ("Vac Isp (s)", "isp_s"),
    ]
    numeric_chars = set("0123456789.-+eE")

    part_categories = [
        ("nose", "Nose / Command", "1"),
        ("tank", "Core Tank", "2"),
        ("engine", "Main Engine", "3"),
        ("booster", "Side Boosters", "4"),
        ("fins", "Aero / Fins", "5"),
    ]
    part_idx: Dict[str, int] = {"nose": 2, "tank": 1, "engine": 1, "booster": 0, "fins": 2}
    style_idx: int = 1
    selected_builder_row: int = 0
    active_manual_idx: Optional[int] = None

    selected = 3 if (start_mode == "edit" or initial_custom is not None) else 0
    l_az, l_el = 90.0, 0.0
    mode = start_mode if start_mode in ("select", "edit", "browse") else "select"

    def _spec_from_current_parts(name_override: Optional[str] = None) -> RocketSpec:
        nm = (name_override or "Custom Rocket").strip() or "Custom Rocket"
        return RocketSpec.from_parts(
            nose_part=PART_CATALOG["nose"][part_idx["nose"]].name,
            tank_part=PART_CATALOG["tank"][part_idx["tank"]].name,
            engine_part=PART_CATALOG["engine"][part_idx["engine"]].name,
            booster_part=PART_CATALOG["booster"][part_idx["booster"]].name,
            fins_part=PART_CATALOG["fins"][part_idx["fins"]].name,
            name=nm,
            visual_style=VALID_VISUAL_STYLES[style_idx],
        )

    def _buf_from_spec(spec: RocketSpec) -> dict:
        return {
            "name": spec.name,
            "dry_mass_kg": f"{spec.dry_mass_kg:.1f}",
            "propellant_mass_kg": f"{spec.propellant_mass_kg:.1f}",
            "max_thrust_n": f"{spec.max_thrust_n:.1f}",
            "isp_s": f"{spec.isp_s:.1f}",
        }

    def _sync_parts_from_spec(spec: RocketSpec) -> None:
        nonlocal style_idx
        if spec.visual_style in VALID_VISUAL_STYLES:
            style_idx = VALID_VISUAL_STYLES.index(spec.visual_style)
        for cat, _, _ in part_categories:
            pname = getattr(spec, f"{cat}_part", None)
            if pname:
                for idx_p, p in enumerate(PART_CATALOG[cat]):
                    if p.name == pname:
                        part_idx[cat] = idx_p
                        break

    if initial_custom is not None:
        custom_spec: Optional[RocketSpec] = initial_custom
        _sync_parts_from_spec(initial_custom)
    else:
        custom_spec = _spec_from_current_parts("Falcon Heavy Custom")
    manual_buf: Dict[str, str] = _buf_from_spec(custom_spec)

    browse_files: List[Path] = []
    browse_offset = 0
    page_size = 11
    status = ("", WHITE)
    clk = pygame.time.Clock()
    compass_cx, compass_cy, compass_r = w - 210, 236, 90

    def _rebuild_from_parts() -> None:
        nonlocal custom_spec, manual_buf, status
        s = _spec_from_current_parts(manual_buf.get("name"))
        custom_spec = s
        manual_buf = _buf_from_spec(s)
        status = ("", WHITE)

    def _eval_manual_spec() -> Tuple[Optional[RocketSpec], Optional[str]]:
        try:
            base_part_spec = _spec_from_current_parts(manual_buf.get("name"))
            d = {
                "name": manual_buf.get("name", ""),
                "dry_mass_kg": manual_buf.get("dry_mass_kg", ""),
                "propellant_mass_kg": manual_buf.get("propellant_mass_kg", ""),
                "length_m": base_part_spec.length_m,
                "diameter_m": base_part_spec.diameter_m,
                "max_thrust_n": manual_buf.get("max_thrust_n", ""),
                "isp_s": manual_buf.get("isp_s", ""),
                "visual_style": VALID_VISUAL_STYLES[style_idx],
                "nose_part": base_part_spec.nose_part,
                "tank_part": base_part_spec.tank_part,
                "engine_part": base_part_spec.engine_part,
                "booster_part": base_part_spec.booster_part,
                "fins_part": base_part_spec.fins_part,
            }
            return RocketSpec.from_dict(d), None
        except RocketSpecError as e:
            return None, str(e)

    def load_path(p) -> None:
        nonlocal custom_spec, selected, manual_buf, mode, status
        try:
            s = RocketSpec.from_file(p)
        except RocketSpecError as e:
            status = (f"LOAD FAILED: {e}", RED)
            return
        custom_spec = s
        selected = 3
        _sync_parts_from_spec(s)
        manual_buf = _buf_from_spec(s)
        mode = "edit"
        status = (f"Loaded {Path(p).name}", GREEN)

    def open_browse() -> None:
        nonlocal browse_files, browse_offset, mode
        CUSTOM_DIR.mkdir(exist_ok=True)
        browse_files = sorted(p for p in CUSTOM_DIR.iterdir()
                              if p.suffix.lower() in (".json", ".toml"))
        browse_offset, mode = 0, "browse"

    def save_custom(fmt: str) -> None:
        nonlocal custom_spec, status
        s, err = _eval_manual_spec()
        if s is None:
            status = (f"Save failed: {err}", RED)
            return
        try:
            CUSTOM_DIR.mkdir(exist_ok=True)
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", s.name).strip("_") or "rocket"
            target = CUSTOM_DIR / f"{slug}.{fmt}"
            existed = target.exists()
            if fmt == "json":
                s.to_json(target)
            else:
                s.to_toml(target)
            custom_spec = s
            status = (f"Saved {target.name}" + (" (overwrote existing)" if existed else ""), GREEN)
        except (RocketSpecError, OSError) as e:
            status = (f"Save failed: {e}", RED)

    def pick_file() -> None:
        nonlocal status
        try:
            picked = native_pick_file(screen, font, font_head)
            if picked:
                load_path(picked)
        except RocketSpecError as e:
            status = (str(e), RED)

    def launch_from_builder() -> Optional[Tuple[RocketSpec, float, float]]:
        nonlocal custom_spec, selected, status
        s, err = _eval_manual_spec()
        if s is None:
            status = (f"Cannot launch: {err}", RED)
            return None
        custom_spec = s
        selected = 3
        return s, l_az, l_el

    def confirm_launch_select() -> Optional[Tuple[RocketSpec, float, float]]:
        nonlocal mode, status
        if selected < 3:
            return presets[selected], l_az, l_el
        if custom_spec is not None:
            return custom_spec, l_az, l_el
        mode = "edit"
        status = ("Configure or upload a custom rocket first.", RED)
        return None

    def put(text, x, y, col=WHITE, fnt=None):
        fnt = fnt or font
        screen.blit(fnt.render(text, True, col), (x, y))

    while True:
        mpos = pygame.mouse.get_pos()
        click_targets = []
        launch_result: Optional[Tuple[RocketSpec, float, float]] = None

        # ------------------------------ draw ------------------------------
        backdrop.draw(screen)
        if mode == "select":
            draw_space_headline(screen, font_head, "ORBITAL DEPLOYMENT CONTROL",
                                68, 30, underline_width=640)
            put("Select a mission vehicle [1-4], adjust trajectory vector, then launch.", 68, 72, SUB, font_sm)

            draw_glass_panel(screen, (68, 102, 810, 290))
            put("MISSION VEHICLE CONFIGURATION", 88, 116, SUB, font_sm)

            for i, (title, desc) in enumerate(preset_desc):
                row_rect = pygame.Rect(86, 146 + 52 * i, 774, 46)
                is_sel = (i == selected)
                is_hov = row_rect.collidepoint(mpos)
                if is_sel or is_hov:
                    rs = pygame.Surface((row_rect.w, row_rect.h), pygame.SRCALPHA)
                    rs.fill((255, 255, 255, 26) if is_sel else (255, 255, 255, 12))
                    pygame.draw.rect(rs, (255, 255, 255, 220 if is_sel else 110),
                                     (0, 0, row_rect.w, row_rect.h), 1)
                    screen.blit(rs, row_rect.topleft)
                put(title, 100, 149 + 52 * i, PURE if is_sel else WHITE, font)
                put(desc, 100, 172 + 52 * i, SUB, font_sm)

                def _pick_preset(idx=i):
                    nonlocal selected, mode
                    selected = idx
                    if idx == 3:
                        mode = "edit"

                click_targets.append((row_rect, _pick_preset))

            sp = presets[selected] if selected < 3 else custom_spec
            summary_y = 362
            if sp:
                put(f"ACTIVE  //  {sp.name}   |   Wet {sp.wet_mass_kg:,.0f} kg   |   Thrust {sp.max_thrust_n:,.0f} N   |   "
                    f"Isp {sp.isp_s:,.0f} s   |   TWR {sp.thrust_to_weight:.2f}", 88, summary_y, GREEN, font_sm)
            else:
                put("ACTIVE  //  Custom vehicle not configured yet", 88, summary_y, SpacePalette.GOLD_ACCENT, font_sm)

            draw_glass_panel(screen, (w - 350, 102, 282, 290))
            put("DEPARTURE VECTOR", w - 330, 116, SUB, font_sm)
            draw_compass(screen, compass_cx, compass_cy, compass_r, l_az, l_el, font_sm)
            put(f"AZ {l_az:3.0f}°   EL {l_el:3.0f}°", compass_cx - 56, compass_cy + compass_r + 24, PURE, font_sm)
            compass_rect = pygame.Rect(compass_cx - compass_r - 12, compass_cy - compass_r - 12,
                                       (compass_r + 12) * 2, (compass_r + 12) * 2)

            def _click_compass(pos=None):
                nonlocal l_az
                mx, my = pygame.mouse.get_pos() if pos is None else pos
                ang = (math.degrees(math.atan2(my - compass_cy, mx - compass_cx)) + 90.0) % 360.0
                l_az = round(ang / 5.0) * 5.0 % 360.0

            click_targets.append((compass_rect, _click_compass))

            draw_glass_panel(screen, (68, 410, 810, 114))
            put("LAUNCH TRAJECTORY CONTROLS", 88, 422, SUB, font_sm)
            put(f"Azimuth     {l_az:3.0f} °", 88, 450, PURE)
            put(f"Elevation   {l_el:3.0f} °", 88, 486, PURE)

            def _adj_az(delta: float):
                nonlocal l_az
                l_az = (l_az + delta) % 360.0

            def _adj_el(delta: float):
                nonlocal l_el
                l_el = max(-90.0, min(90.0, l_el + delta))

            for k, (lbl, d) in enumerate([("-15°", -15.0), ("-5°", -5.0), ("+5°", 5.0), ("+15°", 15.0)]):
                draw_ui_button(screen, click_targets, mpos, font,
                               pygame.Rect(290 + k * 72, 446, 62, 28), lbl, lambda d=d: _adj_az(d))
                draw_ui_button(screen, click_targets, mpos, font,
                               pygame.Rect(290 + k * 72, 482, 62, 28), lbl, lambda d=d: _adj_el(d))

            def _do_launch():
                nonlocal launch_result
                launch_result = confirm_launch_select()

            def _open_edit():
                nonlocal selected, mode
                selected, mode = 3, "edit"

            draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(68, 544, 280, 42),
                           "CONFIRM & LAUNCH [Enter]", _do_launch,
                           bg=(12, 34, 20), bg_hover=(22, 60, 36), border=GREEN, text_col=GREEN)
            draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(366, 544, 270, 42),
                           "CUSTOM ROCKET [4 / C]", _open_edit)
            draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(654, 544, 224, 42),
                           "UPLOAD SPEC FILE...", pick_file)

        elif mode == "edit":
            preview_spec, spec_err = _eval_manual_spec()

            part_rows = [
                {
                    "shortcut": sc,
                    "label": lbl,
                    "value_label": PART_CATALOG[cat][part_idx[cat]].name,
                }
                for cat, lbl, sc in part_categories
            ]
            part_rows.append({
                "shortcut": "6",
                "label": "Hull Style",
                "value_label": VISUAL_STYLE_LABELS[VALID_VISUAL_STYLES[style_idx]],
            })

            def _on_select_row(idx: int) -> None:
                nonlocal selected_builder_row, active_manual_idx
                selected_builder_row = idx
                active_manual_idx = None

            def _on_cycle_part(idx: int, step: int) -> None:
                nonlocal selected_builder_row, active_manual_idx, style_idx
                selected_builder_row = idx
                active_manual_idx = None
                if idx < len(part_categories):
                    cat = part_categories[idx][0]
                    part_idx[cat] = (part_idx[cat] + step) % len(PART_CATALOG[cat])
                else:
                    style_idx = (style_idx + step) % len(VALID_VISUAL_STYLES)
                _rebuild_from_parts()

            def _on_select_manual(idx: int) -> None:
                nonlocal active_manual_idx
                active_manual_idx = idx

            def _on_clear_manual(idx: int, key: str) -> None:
                nonlocal active_manual_idx
                active_manual_idx = idx
                manual_buf[key] = ""

            def _preview_draw(pspec, center_px, heading_rad) -> None:
                px_scale = min(4.2, 260.0 / max(15.0, float(pspec.length_m)))
                draw_vehicle_marker(
                    screen,
                    center_px,
                    heading_rad,
                    pspec,
                    throttle=0.75 if pspec.thrust_to_weight > 0.0 else 0.0,
                    meters_to_pixels=px_scale,
                    camera_zoom=1.0,
                    grounded_failure=False,
                )

            def _do_builder_launch() -> None:
                nonlocal launch_result
                launch_result = launch_from_builder()

            def _back_select() -> None:
                nonlocal mode
                mode = "select"

            click_targets = draw_builder_ui(
                screen, w, h, mpos,
                font_head=font_head,
                font_md=font,
                font_sm=font_sm,
                part_rows=part_rows,
                selected_row_idx=selected_builder_row,
                manual_fields=manual_fields,
                manual_buf=manual_buf,
                active_manual_idx=active_manual_idx,
                preview_spec=preview_spec,
                spec_error=spec_err,
                preview_draw_fn=_preview_draw,
                on_select_row=_on_select_row,
                on_cycle_part=_on_cycle_part,
                on_select_manual=_on_select_manual,
                on_clear_manual=_on_clear_manual,
                on_launch=_do_builder_launch,
                on_save_json=lambda: save_custom("json"),
                on_save_toml=lambda: save_custom("toml"),
                on_browse=open_browse,
                on_upload=pick_file,
                on_back=_back_select,
                status=status,
            )

        else:  # browse
            draw_space_headline(screen, font_head, f"SPEC ARCHIVE  //  {CUSTOM_DIR.name.upper()}",
                                68, 30, underline_width=520)
            put("Click any specification file below to load it immediately.", 68, 72, SUB, font_sm)
            draw_glass_panel(screen, (68, 102, 760, 434))
            visible_files = browse_files[browse_offset:browse_offset + page_size]
            if not browse_files:
                put("(no .json / .toml files found — click UPLOAD FILE... or drop a file)", 90, 128, SUB)
            for idx, f in enumerate(visible_files):
                row_rect = pygame.Rect(84, 116 + 36 * idx, 728, 32)
                hov = row_rect.collidepoint(mpos)
                if hov:
                    rs = pygame.Surface((row_rect.w, row_rect.h), pygame.SRCALPHA)
                    rs.fill((255, 255, 255, 22))
                    pygame.draw.rect(rs, (255, 255, 255, 200), (0, 0, row_rect.w, row_rect.h), 1)
                    screen.blit(rs, row_rect.topleft)
                put((">  " if hov else "   ") + f.name, 94, 122 + 36 * idx, PURE if hov else WHITE)
                click_targets.append((row_rect, lambda p=f: load_path(p)))

            if len(browse_files) > page_size:
                def _prev_page():
                    nonlocal browse_offset
                    browse_offset = max(0, browse_offset - page_size)

                def _next_page():
                    nonlocal browse_offset
                    if browse_offset + page_size < len(browse_files):
                        browse_offset += page_size

                draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(68, 554, 120, 40), "PREV", _prev_page)
                draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(202, 554, 120, 40), "NEXT", _next_page)

            def _back_edit():
                nonlocal mode
                mode = "edit"

            draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(348, 554, 215, 40), "UPLOAD FILE...", pick_file)
            draw_ui_button(screen, click_targets, mpos, font, pygame.Rect(579, 554, 145, 40), "BACK [Esc]", _back_edit,
                           bg=(24, 12, 14), bg_hover=(50, 20, 24), border=RED, text_col=RED)

        if mode != "edit" and status[0]:
            draw_glass_panel(screen, (68, h - 72, w - 136, 40), radius=0, corner_ticks=False)
            put(status[0][:110], 86, h - 60, status[1], font_sm)
        pygame.display.flip()

        # ----------------------------- events -----------------------------
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                sys.exit(0)
            if ev.type == pygame.DROPFILE:
                load_path(ev.file)
                continue
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                for rect, action in reversed(click_targets):
                    if rect.collidepoint(ev.pos):
                        action()
                        break
                if launch_result is not None:
                    return launch_result
                continue
            if ev.type == pygame.MOUSEWHEEL and mode == "browse" and len(browse_files) > page_size:
                browse_offset = max(0, min(len(browse_files) - page_size,
                                           browse_offset - ev.y * 3))
                continue
            if ev.type != pygame.KEYDOWN:
                continue

            if mode == "select":
                if ev.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    selected = ev.key - pygame.K_1
                elif ev.key in (pygame.K_4, pygame.K_c):
                    selected, mode = 3, "edit"
                elif ev.key == pygame.K_RETURN:
                    res = confirm_launch_select()
                    if res is not None:
                        return res

            elif mode == "edit":
                if ev.key == pygame.K_ESCAPE:
                    if active_manual_idx is not None:
                        active_manual_idx = None
                    else:
                        mode = "select"
                elif ev.key == pygame.K_RETURN:
                    res = launch_from_builder()
                    if res is not None:
                        return res
                elif active_manual_idx is not None:
                    mkey = manual_fields[active_manual_idx][1]
                    if ev.key == pygame.K_TAB:
                        active_manual_idx = (active_manual_idx + 1) % len(manual_fields)
                    elif ev.key == pygame.K_BACKSPACE:
                        manual_buf[mkey] = manual_buf[mkey][:-1]
                    elif ev.unicode and ev.unicode.isprintable():
                        if mkey == "name":
                            if len(manual_buf[mkey]) < 40:
                                manual_buf[mkey] += ev.unicode
                        elif ev.unicode in numeric_chars and len(manual_buf[mkey]) < 24:
                            manual_buf[mkey] += ev.unicode
                else:
                    if ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6):
                        idx = ev.key - pygame.K_1
                        selected_builder_row = idx
                        if idx < len(part_categories):
                            cat = part_categories[idx][0]
                            part_idx[cat] = (part_idx[cat] + 1) % len(PART_CATALOG[cat])
                        else:
                            style_idx = (style_idx + 1) % len(VALID_VISUAL_STYLES)
                        _rebuild_from_parts()
                    elif ev.key == pygame.K_TAB:
                        active_manual_idx = 0

            else:  # browse
                if ev.key == pygame.K_ESCAPE:
                    mode = "edit"
        clk.tick(30)

# ==============================================================================
# Master Execution & Rendering Loop
# ==============================================================================

def main():
    pygame.init()
    sw, sh = 1280, 720
    screen = pygame.display.set_mode((sw, sh))
    pygame.display.set_caption("NOVA System - 6-DoF Physics Engine")

    font_sm = load_space_grotesk_font(13, weight=300)
    font_md = load_space_grotesk_font(17, weight=500)
    font_head_md = load_space_grotesk_font(23, weight=600)
    font_lg = load_space_grotesk_font(36, weight=700)
    font_hero = load_space_grotesk_font(88, weight=700)
    end_backdrop = SpaceBackdrop(sw, sh, starfield=True, horizon=False)
    clock = pygame.time.Clock()

    title_splash_loop(screen, sw, sh, font_hero, font_md, font_sm)

    next_start_mode = "select"
    last_custom_spec: Optional[RocketSpec] = None

    while True: # Outer restart wrapper
        spec, az, el = pre_launch_loop(
            screen, sw, sh, font_md, font_head_md, font_sm,
            start_mode=next_start_mode,
            initial_custom=last_custom_spec,
        )
        next_start_mode = "select"
        if spec.visual_style != "triangle" or spec.nose_part is not None:
            last_custom_spec = spec

        pygame.display.set_caption(f"NOVA System - {spec.name}")

        # Launch failure check (TWR <= 1.0, 0 thrust, or 0 propellant)
        launch_fail_reason: Optional[str] = None
        if spec.propellant_mass_kg <= 0.0:
            launch_fail_reason = "LAUNCH FAILED: Missing Propellant (0 kg Fuel)"
        elif spec.max_thrust_n <= 0.0:
            launch_fail_reason = "LAUNCH FAILED: No Engine Thrust (0 N)"
        elif spec.thrust_to_weight <= 1.0:
            launch_fail_reason = (
                f"LAUNCH FAILED: Insufficient Thrust-to-Weight Ratio "
                f"(TWR = {spec.thrust_to_weight:.2f} <= 1.0)"
            )

        bodies = []
        rend_bodies = []
        for b in SOLAR_SYSTEM:
            bodies.append(GravBody(name=b["name"], mu=b["mu"], position_eci=np.array(b["pos"], dtype=np.float64)))
            rend_bodies.append(CelestialBodyDef(name=b["name"], radius_m=BODY_RADII_M[b["name"]], position_eci=np.array(b["pos"], dtype=np.float64), color=b["col"]))

        eng, m0 = engine_from_spec(spec), spec.wet_mass_kg
        pipe_cfg = PipelineConfig(dt=0.01, enable_aerodynamics=False, enable_j2=False, engine_config=eng, gravity_bodies=bodies)

        earth = next(x for x in bodies if x.name == "Earth")
        earth_surf = earth.position_eci + np.array([BODY_RADII_M[earth.name] + 150000.0, 0, 0], dtype=np.float64)
        vel_mag = math.sqrt(earth.mu / np.linalg.norm(earth_surf - earth.position_eci))

        la_rad, le_rad = math.radians(az), math.radians(el)
        init_vel = np.array(getattr(earth, 'velocity_eci', np.zeros(3)), dtype=np.float64).copy()
        if launch_fail_reason is None:
            init_vel += np.array([math.cos(la_rad)*math.cos(le_rad), math.sin(la_rad)*math.cos(le_rad), math.sin(le_rad)]) * vel_mag

        v_st = VehicleState(position_eci=earth_surf, velocity_eci=init_vel, quaternion=np.array([1,0,0,0], dtype=np.float64), omega_body=np.zeros(3), mass=m0, time=0.0)
        pipeline = SimulationPipeline(pipe_cfg, v_st, create_graph(m0))
        viewport = Viewport(pipeline.registry, ViewportConfig(width_px=sw, height_px=sh))

        bg_stars_3d = []
        for _ in range(2500):
            vc = np.array([random.gauss(0,1) for _ in range(3)])
            norm = np.linalg.norm(vc)
            if norm > 1e-10: bg_stars_3d.append(vc / norm)

        targets_list = ["Free", "Ship", "Earth", "Moon"] + [b["name"] for b in SOLAR_SYSTEM if b["name"] not in ("Earth", "Moon")]
        tgt_id = 1
        pilot_mode = True

        cam_free_pos = np.array(earth_surf) + np.array([1e5, 0, 0], dtype=np.float64)
        cam_az, cam_el = 0.0, 0.4
        cam_dist = 200.0 if (spec.visual_style != "triangle" and launch_fail_reason is not None) else 50e3
        cam_spd = 50000.0

        traj_points = []
        draw_traj = True
        is_map_view = False
        sas_enabled = False

        throttle_cmd = 1.0 if launch_fail_reason is not None else 0.0
        warp_rate = 1
        paused = False
        is_drag = False
        m_start = (0, 0)
        base_dt = 0.01

        sim_t, sys_time_acc = 0.0, 0.0
        max_alt, max_spd = 0.0, 0.0
        outcome = None
        return_to_builder_requested = False
        staging_flag = False
        ele = None

        stage_anim_time = 0.0
        sas_anim_time = 0.0
        smoke_phase = 0.0

        while not outcome and not return_to_builder_requested:
            d_real = clock.tick(60) / 1000.0
            smoke_phase += d_real
            kp = pygame.key.get_pressed()
            staging_flag = False
            mpos = pygame.mouse.get_pos()

            ret_btn_rect = pygame.Rect(sw // 2 - 140, 128, 280, 38)

            # --- Inputs Processing ---
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit(0)
                elif ev.type == pygame.KEYDOWN:
                    if launch_fail_reason is not None and ev.key in (pygame.K_RETURN, pygame.K_r, pygame.K_ESCAPE):
                        return_to_builder_requested = True
                        next_start_mode = "edit"
                        last_custom_spec = spec
                        break
                    if ev.key == pygame.K_SPACE:
                        if pilot_mode:
                            staging_flag = True
                            stage_anim_time = 2.0
                        else:
                            paused = not paused
                    elif ev.key == pygame.K_t:
                        if pilot_mode:
                            sas_enabled = not sas_enabled
                            sas_anim_time = 1.5
                        else:
                            draw_traj = not draw_traj
                    elif ev.key == pygame.K_p:
                        pilot_mode = not pilot_mode
                    elif ev.key == pygame.K_m:
                        is_map_view = not is_map_view
                    elif ev.key == pygame.K_u:
                        pilot_mode = False
                        tgt_id = 0
                    elif ev.key == pygame.K_l:
                        tgt_id = (tgt_id + 1) % len(targets_list)
                        if targets_list[tgt_id] == "Ship": pilot_mode = True
                        else: pilot_mode = False
                    elif ev.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_PERIOD):
                        warp_rate = min(100000, warp_rate * 2)
                    elif ev.key in (pygame.K_MINUS, pygame.K_UNDERSCORE, pygame.K_COMMA):
                        warp_rate = max(1, warp_rate // 2)
                    elif ev.key == pygame.K_z:
                        if pilot_mode:
                            throttle_cmd = 1.0; warp_rate = 1
                    elif ev.key == pygame.K_x:
                        if pilot_mode:
                            throttle_cmd = 0.0; warp_rate = 1
                    elif ev.key == pygame.K_RIGHTBRACKET:
                        if tgt_id == 0: cam_spd *= 1.5
                        else: cam_dist *= 1.5
                    elif ev.key == pygame.K_LEFTBRACKET:
                        if tgt_id == 0: cam_spd /= 1.5
                        else: cam_dist /= 1.5

                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 1:
                        if launch_fail_reason is not None and ret_btn_rect.collidepoint(ev.pos):
                            return_to_builder_requested = True
                            next_start_mode = "edit"
                            last_custom_spec = spec
                            break
                        is_drag, m_start = True, ev.pos
                elif ev.type == pygame.MOUSEBUTTONUP:
                    if ev.button == 1: is_drag = False
                elif ev.type == pygame.MOUSEMOTION and is_drag:
                    rx, ry = ev.pos[0] - m_start[0], ev.pos[1] - m_start[1]
                    cam_az -= rx * 0.006
                    cam_el = max(-math.pi/2 + 0.001, min(math.pi/2 - 0.001, cam_el + ry * 0.006))
                    m_start = ev.pos
                elif ev.type == pygame.MOUSEWHEEL:
                    if tgt_id == 0: cam_spd *= (1.2 if ev.y > 0 else 1/1.2)
                    else: cam_dist *= (1.2 if ev.y < 0 else 1/1.2)

            if return_to_builder_requested:
                break

            btn_rect = pygame.Rect(28, 106, 148, 24)
            if pygame.mouse.get_pressed()[0] and btn_rect.collidepoint(mpos):
                draw_traj = not draw_traj

            # --- Pilot Continuous Updates ---
            gb_p, gb_y, rll = 0.0, 0.0, 0.0
            cb = _camera_basis(cam_az, cam_el)

            sprint_mult = 10.0 if (kp[pygame.K_LSHIFT] and not pilot_mode) else 1.0

            if tgt_id == 0 and not pilot_mode:
                dr = np.zeros(3)
                if kp[pygame.K_w]: dr += cb[:, 2]
                if kp[pygame.K_s]: dr -= cb[:, 2]
                if kp[pygame.K_a]: dr -= cb[:, 0]
                if kp[pygame.K_d]: dr += cb[:, 0]
                if kp[pygame.K_q]: dr += cb[:, 1]
                if kp[pygame.K_e]: dr -= cb[:, 1]
                if np.linalg.norm(dr) > 1e-6:
                    cam_free_pos += (dr/np.linalg.norm(dr)) * cam_spd * sprint_mult * d_real

            elif pilot_mode and launch_fail_reason is None:
                if kp[pygame.K_w]: gb_p = 0.5
                if kp[pygame.K_s]: gb_p = -0.5
                if kp[pygame.K_a]: gb_y = 0.5
                if kp[pygame.K_d]: gb_y = -0.5
                if kp[pygame.K_q]: rll = -1.0
                if kp[pygame.K_e]: rll = 1.0

                if kp[pygame.K_LSHIFT]:
                    throttle_cmd = min(1.0, throttle_cmd + 0.05)
                    warp_rate = 1
                if kp[pygame.K_LCTRL]:
                    throttle_cmd = max(0.0, throttle_cmd - 0.05)
                    warp_rate = 1

                if sas_enabled:
                    omg = pipeline.state.omega_body
                    gb_p = np.clip(gb_p - omg[1] * 2.0, -1.0, 1.0)
                    gb_y = np.clip(gb_y - omg[2] * 2.0, -1.0, 1.0)
                    rll  = np.clip(rll - omg[0] * 2.0, -1.0, 1.0)

            # --- Pipeline Progression Syncing (frozen on pad if launch failed) ---
            if not paused and launch_fail_reason is None:
                pipeline._config.dt = base_dt * warp_rate
                if sim_t > sys_time_acc:
                    sys_time_acc = sim_t
                sys_time_acc += d_real * warp_rate

                while sim_t < sys_time_acc:
                    cmd = ControlInput(throttle=throttle_cmd, gimbal_pitch=gb_p, gimbal_yaw=gb_y, aileron=rll, staging=staging_flag)
                    pipeline.tick(cmd)
                    sim_t += pipeline._config.dt
                    staging_flag = False

                    s_r = pipeline.state.position_eci.copy()
                    if len(traj_points) == 0 or np.linalg.norm(s_r - traj_points[-1]) > 50000.0:
                        traj_points.append(s_r)
                        if len(traj_points) > 500: traj_points.pop(0)

            c_ship_p = pipeline.state.position_eci
            v_eci = pipeline.state.velocity_eci
            v_mag = np.linalg.norm(v_eci)
            max_spd = max(max_spd, v_mag)

            # --- Dynamic Camera Base Positions ---
            trg_n = targets_list[tgt_id]
            t_base_pos = cam_free_pos
            r_clamp = 1000e3

            if is_map_view:
                t_base_pos = np.zeros(3)
                cam_dist = max(cam_dist, 500 * AU)
            else:
                if trg_n != "Free":
                    if trg_n == "Ship":
                        t_base_pos, r_clamp = c_ship_p, 20.0
                    else:
                        for b in rend_bodies:
                            if b.name == trg_n:
                                t_base_pos, r_clamp = b.position_eci, BODY_RADII_M[b.name] * 2.0
                                break

                min_zoom = r_clamp
                max_zoom = r_clamp * 500.0 if trg_n != "Free" else 1000 * AU
                cam_dist = min(max(cam_dist, min_zoom), max_zoom)

            final_cam_pos = t_base_pos if trg_n == "Free" else t_base_pos - cb[:, 2] * cam_dist
            f_len = cam_dist * 2.0

            screen.fill((0, 0, 2))

            def do_proj(vt):
                return project_eci_to_screen(vt, final_cam_pos, cb, f_len, (sw/2, sh/2), sh/max(10.0, cam_dist))

            for sd in bg_stars_3d:
                xc = float(np.dot(sd, cb[:, 0]))
                yc = float(np.dot(sd, cb[:, 1]))
                zc = float(np.dot(sd, cb[:, 2]))
                if zc > 1e-4:
                    sx = int((xc / zc) * f_len * (sh/max(10.0, cam_dist)) + (sw/2))
                    sy = int(-(yc / zc) * f_len * (sh/max(10.0, cam_dist)) + (sh/2))
                    if 0 <= sx < sw and 0 <= sy < sh:
                        screen.set_at((sx, sy), (255, 255, 255))

            for bx in rend_bodies:
                rx = BODY_RADII_M[bx.name]
                if is_map_view and bx.name != "Sun":
                    rad_orb = np.linalg.norm(bx.position_eci)
                    o_pts = []
                    for k in range(120):
                        ang = 2.0 * math.pi * k / 120
                        ov = np.array([rad_orb * math.cos(ang), rad_orb * math.sin(ang), 0.0])
                        opj = do_proj(ov)
                        if opj: o_pts.append(opj)
                    if len(o_pts) > 1: pygame.draw.lines(screen, (50, 50, 80), True, o_pts, 1)

                cpx, cpy, cpz = bx.position_eci
                for idx in range(12):
                    l_t = 2.0 * math.pi * idx / 12
                    c_lx = []
                    for k in range(37):
                        phi = -math.pi / 2.0 + math.pi * k / 36.0
                        vx = np.array([cpx + rx*math.cos(phi)*math.cos(l_t), cpy + rx*math.cos(phi)*math.sin(l_t), cpz + rx*math.sin(phi)])
                        prj = do_proj(vx)
                        if prj: c_lx.append(prj)
                    if len(c_lx) > 1: pygame.draw.lines(screen, bx.color, False, c_lx, 1)

                tx_proj = do_proj(bx.position_eci)
                if tx_proj and 0 <= tx_proj[0] < sw and 0 <= tx_proj[1] < sh:
                    txt = font_sm.render(bx.name, True, (255,255,255))
                    screen.blit(txt, (tx_proj[0]+5, tx_proj[1]-15))

            if draw_traj and len(traj_points) > 1:
                trk = [do_proj(pt) for pt in traj_points]
                vt = [v for v in trk if v]
                if len(vt) > 1: pygame.draw.lines(screen, (255,255,255), False, vt, 2)

            # --- Ship, Multi-Part Silhouette, Plume & Zoom Scaling ---
            sp1 = do_proj(c_ship_p)
            if sp1:
                heading_ax = -math.pi / 2.0
                if v_mag > 1e-5:
                    sp2 = do_proj(c_ship_p + v_eci * 0.01)
                    if sp2:
                        heading_ax = math.atan2(sp2[1] - sp1[1], sp2[0] - sp1[0])

                sx, sy = sp1
                m2px, cam_zoom = compute_camera_zoom_scale(sh, cam_dist)
                draw_vehicle_marker(
                    screen,
                    (sx, sy),
                    heading_ax,
                    spec,
                    throttle=throttle_cmd,
                    meters_to_pixels=m2px,
                    camera_zoom=cam_zoom,
                    gimbal_pitch=gb_p,
                    gimbal_yaw=gb_y,
                    smoke_phase=smoke_phase,
                    grounded_failure=(launch_fail_reason is not None),
                )

                if sas_enabled:
                    pulse = math.sin(pygame.time.get_ticks() * 0.005) * 3
                    r_sas = max(1, int(25 + pulse))
                    pygame.draw.arc(screen, (50, 255, 255), (int(sx-r_sas), int(sy-r_sas), r_sas*2, r_sas*2), 0, math.pi/2, 2)
                    pygame.draw.arc(screen, (50, 255, 255), (int(sx-r_sas), int(sy-r_sas), r_sas*2, r_sas*2), math.pi, math.pi*1.5, 2)
                    pygame.draw.line(screen, (50, 255, 255), (sx-r_sas-5, sy), (sx-r_sas+5, sy), 1)
                    pygame.draw.line(screen, (50, 255, 255), (sx+r_sas-5, sy), (sx+r_sas+5, sy), 1)
                    pygame.draw.line(screen, (50, 255, 255), (sx, sy-r_sas-5), (sx, sy-r_sas+5), 1)
                    pygame.draw.line(screen, (50, 255, 255), (sx, sy+r_sas-5), (sx, sy+r_sas+5), 1)

                if stage_anim_time > 0:
                    stage_anim_time -= d_real
                    progress = 1.0 - (stage_anim_time / 2.0)
                    r_stg = max(1, int(10 + progress * 100))
                    pygame.draw.circle(screen, (255, 150, 50), (int(sx), int(sy)), r_stg, 2)
                    pygame.draw.circle(screen, (200, 200, 255), (int(sx), int(sy)), r_stg + 5, 1)

                if v_mag > 1e-5:
                    pr = do_proj(c_ship_p + (v_eci/v_mag) * cam_dist*0.2)
                    re_pt = do_proj(c_ship_p - (v_eci/v_mag) * cam_dist*0.2)
                    if pr:
                        pygame.draw.circle(screen, (255,255,0), (int(pr[0]), int(pr[1])), 6, 0)
                    if re_pt:
                        r_i, r_j = int(re_pt[0]), int(re_pt[1])
                        pygame.draw.circle(screen, (255,255,0), (r_i, r_j), 6, 1)
                        pygame.draw.line(screen, (255,255,0), (r_i-5, r_j-5), (r_i+5, r_j+5), 2)
                        pygame.draw.line(screen, (255,255,0), (r_i+5, r_j-5), (r_i-5, r_j+5), 2)

            # --- Launch Failure Overlay Banner ---
            if launch_fail_reason is not None:
                draw_glass_panel(screen, (sw // 2 - 410, 22, 820, 156), radius=0, border=(255, 95, 105, 220))
                draw_space_headline(screen, font_head_md, launch_fail_reason, sw // 2, 42,
                                    color=SpacePalette.CORAL_RED, glow_color=SpacePalette.CORAL_RED,
                                    centered=True)
                sub_fail = font_sm.render(
                    "Vehicle grounded on launch pad. Adjust parts or thrust/mass in the Custom Rocket Builder.",
                    True, SpacePalette.TEXT_PRIMARY,
                )
                screen.blit(sub_fail, (sw // 2 - sub_fail.get_width() // 2, 84))
                hov = ret_btn_rect.collidepoint(mpos)
                pygame.draw.rect(screen, (45, 18, 22) if hov else (20, 10, 12), ret_btn_rect)
                pygame.draw.rect(screen, SpacePalette.CORAL_RED, ret_btn_rect, 1)
                rtxt = font_md.render("Return to Builder", True, SpacePalette.STAR_WHITE)
                screen.blit(rtxt, (ret_btn_rect.centerx - rtxt.get_width() // 2,
                                   ret_btn_rect.centery - rtxt.get_height() // 2))

            if stage_anim_time > 1.0:
                draw_space_headline(screen, font_lg, "STAGING CONFIRMED", sw // 2, sh // 4,
                                    color=SpacePalette.STAR_WHITE, glow_color=SpacePalette.STAR_WHITE,
                                    centered=True)

            if sas_anim_time > 0:
                sas_anim_time -= d_real
                msg = "SAS ENABLED" if sas_enabled else "SAS DISABLED"
                col = SpacePalette.EMERALD if sas_enabled else SpacePalette.CORAL_RED
                draw_space_headline(screen, font_lg, msg, sw // 2, sh // 4 + 54,
                                    color=col, glow_color=col, centered=True)

            # --- Navball Interface Processing (Bottom Center) ---
            nx, ny, n_rad = sw // 2, sh - 80, 60
            pygame.draw.circle(screen, (30, 40, 50), (nx, ny), n_rad)
            pygame.draw.circle(screen, (150, 150, 150), (nx, ny), n_rad, 2)

            if v_mag > 1e-5:
                v_dir = v_eci / v_mag
                h_dir = np.cross(c_ship_p, v_eci)
                if np.linalg.norm(h_dir) > 1e-6:
                    h_dir /= np.linalg.norm(h_dir)
                r_out = np.cross(v_dir, h_dir)

                mrks = [
                    (v_dir, (255,255,0), "pro"), (-v_dir, (255,255,0), "ret"),
                    (h_dir, (200,50,200), "nrm"), (-h_dir, (200,50,200), "anrm"),
                    (r_out, (0,255,255), "rout"), (-r_out, (0,255,255), "rin")
                ]
                for vec, col, m_t in mrks:
                    vx_c = np.dot(vec, cb[:, 0])
                    vy_c = np.dot(vec, cb[:, 1])
                    vz_c = np.dot(vec, cb[:, 2])
                    if vz_c > 0:
                        px = nx + vx_c * n_rad
                        py = ny - vy_c * n_rad
                        if m_t in ["pro", "rin", "rout"]: pygame.draw.circle(screen, col, (int(px), int(py)), 4)
                        elif m_t == "ret":
                            pygame.draw.line(screen, col, (px-4,py-4),(px+4,py+4), 2)
                            pygame.draw.line(screen, col, (px+4,py-4),(px-4,py+4), 2)
                        else:
                            pygame.draw.polygon(screen, col, [(px, py-5), (px-4, py+3), (px+4, py+3)])

            # --- HUD Texts & Control Blocks (sharp monochrome cards) ---
            draw_glass_panel(screen, (16, 16, 250, 122), radius=0)
            tl = [
                f"{fmt_time(pipeline.state.time)}  |  {warp_rate}x",
                f"Target: {targets_list[tgt_id]}",
                f"Mode: {'PILOT' if pilot_mode else 'FREE CAM'}",
                f"SAS: {'ACTIVE' if sas_enabled else 'STANDBY'}" if pilot_mode else ""
            ]
            for ix, txt in enumerate(tl):
                if not txt: continue
                c = SpacePalette.EMERALD if "PILOT" in txt else (SpacePalette.GOLD_ACCENT if "FREE" in txt else SpacePalette.TEXT_PRIMARY)
                screen.blit(font_sm.render(txt, True, c), (28, 24 + ix * 20))

            snap = pipeline.registry.latest
            if snap:
                ele = elements_from_state(snap.position_eci, snap.velocity_eci, EARTH_MU)
                draw_glass_panel(screen, (sw - 236, 16, 220, 166), radius=0)
                screen.blit(font_sm.render("ORBITAL ELEMENTS", True, SpacePalette.TEXT_SECONDARY), (sw - 222, 24))
                rt_t = [
                    f"Ap:  {ele.apoapsis/1000:.1f} km",
                    f"Pe:  {ele.periapsis/1000:.1f} km",
                    f"Ecc: {ele.eccentricity:.4f}",
                    f"Inc: {math.degrees(ele.inclination):.1f}°",
                    f"Per: {ele.period/60:.1f} m",
                    f"TrA: {math.degrees(ele.true_anomaly):.1f}°"
                ]
                for ix, txt in enumerate(rt_t):
                    screen.blit(font_sm.render(txt, True, SpacePalette.TEXT_PRIMARY), (sw - 222, 48 + ix * 20))

            draw_glass_panel(screen, (16, sh - 166, 240, 150), radius=0)
            cst = "Red" if throttle_cmd > 0.66 else ("Yellow" if throttle_cmd > 0.33 else "Green")
            bc = SpacePalette.CORAL_RED if cst=="Red" else (SpacePalette.GOLD_ACCENT if cst=="Yellow" else SpacePalette.EMERALD)
            bl = [
                f"Throttle: {throttle_cmd*100:3.0f}%",
                f"Gimbal P/Y: {gb_p:.1f} | {gb_y:.1f}",
                f"Velocity: {v_mag:.1f} m/s",
                f"Altitude: {(np.linalg.norm(c_ship_p)-EARTH_RADIUS_EQ)/1000:.1f} km",
                f"Mass: {pipeline.state.mass:.0f} kg",
                f"Cam Speed: {cam_spd:.1f} m/s" if not pilot_mode else ""
            ]
            for ix, txt in enumerate(bl):
                if not txt: continue
                screen.blit(font_sm.render(txt, True, bc if "Throttle" in txt else SpacePalette.TEXT_PRIMARY), (28, sh - 156 + ix * 22))

            leg_h = font_sm.render("PILOT: W/S Pitch  A/D Yaw  Q/E Roll  Shift/Ctrl Throttle  Z/X Full/Cut  Space Stage  T SAS  P Mode", True, SpacePalette.TEXT_MUTED)
            leg_f = font_sm.render("CAMERA: WASDQE Move  Drag Look  Scroll/[] Zoom  L Lock  U Free  M Map  +/- Warp", True, SpacePalette.TEXT_MUTED)
            screen.blit(leg_h, (sw - leg_h.get_width() - 16, sh - 44))
            screen.blit(leg_f, (sw - leg_f.get_width() - 16, sh - 24))

            trj_col = SpacePalette.EMERALD if draw_traj else SpacePalette.CORAL_RED
            trj_txt = "TRAJECTORY: ON" if draw_traj else "TRAJECTORY: OFF"
            pygame.draw.rect(screen, (8, 9, 12), (28, 106, 148, 24))
            pygame.draw.rect(screen, trj_col, (28, 106, 148, 24), 1)
            screen.blit(font_sm.render(trj_txt, True, trj_col), (36, 110))

            if paused:
                draw_space_headline(screen, font_lg, "PAUSED", sw // 2, sh // 2 + 150,
                                    color=SpacePalette.CORAL_RED, glow_color=SpacePalette.CORAL_RED,
                                    centered=True)

            pygame.display.flip()

            if launch_fail_reason is None:
                s_alt = np.linalg.norm(c_ship_p)
                max_alt = max(max_alt, s_alt)
                for b in rend_bodies:
                    dist = np.linalg.norm(c_ship_p - b.position_eci)
                    rad = BODY_RADII_M[b.name]
                    if dist < rad:
                        outcome = f"FAIL_{b.name}"
                        break
                    elif (b.name not in ("Sun", "Earth") and dist < rad * 2.0
                          and ele is not None and ele.eccentricity < 0.5):
                        outcome = f"SUCC_{b.name}"
                        break

        while outcome:
            end_backdrop.draw(screen)
            is_fail = "FAIL" in outcome
            bnm = outcome.split('_')[1].upper()
            accent = SpacePalette.CORAL_RED if is_fail else SpacePalette.EMERALD
            draw_glass_panel(screen, (sw // 2 - 420, sh // 2 - 150, 840, 290),
                             radius=0, border=(*accent, 190))
            tl = f"MISSION {'FAILURE' if is_fail else 'ACCOMPLISHED'}  //  {bnm}"
            draw_space_headline(screen, font_lg, tl, sw // 2, sh // 2 - 115,
                                color=SpacePalette.STAR_WHITE, glow_color=accent,
                                underline_width=520, centered=True)

            stxt = f"Elapsed: {fmt_time(pipeline.state.time)}   |   Peak Velocity: {max_spd:,.1f} m/s   |   Peak Altitude: {max_alt/1000:,.1f} km"
            r_t2 = font_md.render(stxt, True, SpacePalette.TEXT_PRIMARY)
            screen.blit(r_t2, (sw // 2 - r_t2.get_width() // 2, sh // 2 - 18))

            mpos = pygame.mouse.get_pos()
            rst_rect = pygame.Rect(sw // 2 - 190, sh // 2 + 46, 175, 44)
            quit_rect = pygame.Rect(sw // 2 + 15, sh // 2 + 46, 175, 44)
            for rect, lbl, col in (
                (rst_rect, "RESTART", SpacePalette.EMERALD),
                (quit_rect, "QUIT", SpacePalette.CORAL_RED),
            ):
                hov = rect.collidepoint(mpos)
                pygame.draw.rect(screen, (26, 28, 34) if hov else (10, 11, 14), rect)
                pygame.draw.rect(screen, col, rect, 1)
                t = font_md.render(lbl, True, col)
                screen.blit(t, (rect.centerx - t.get_width() // 2, rect.centery - t.get_height() // 2))

            pygame.display.flip()
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT: sys.exit(0)
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    if rst_rect.collidepoint(ev.pos): outcome = None
                    elif quit_rect.collidepoint(ev.pos): sys.exit(0)
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE: sys.exit(0)
                    elif ev.key == pygame.K_r:
                        outcome = None

if __name__ == "__main__":
    main()