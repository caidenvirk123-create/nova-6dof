"""
nova.rendering.viewport
========================
Variable-rate render loop manager, deep-black space theme, and Custom Rocket
Builder UI layout for Project NOVA (v2.1.0).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from nova.core.telemetry_registry import TelemetryRegistry, TelemetrySnapshot

# ---------------------------------------------------------------------------
# Pygame availability guard
# ---------------------------------------------------------------------------

try:
    import pygame as _pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    _pygame = None          # type: ignore[assignment]
    _PYGAME_AVAILABLE = False


def pygame_available() -> bool:
    """Return True if Pygame is importable in this environment."""
    return _PYGAME_AVAILABLE


# ---------------------------------------------------------------------------
# Monochrome Futuristic Space Palette & Simple Verified Font Loading
# ---------------------------------------------------------------------------

class SpacePalette:
    """Sharp black-and-white futuristic aerospace palette with restrained accents."""

    VOID_BLACK: Tuple[int, int, int] = (2, 2, 4)
    VOID_DEEP: Tuple[int, int, int] = (5, 6, 9)

    PANEL_BG: Tuple[int, int, int, int] = (6, 7, 10, 210)
    PANEL_BG_ALT: Tuple[int, int, int, int] = (12, 14, 18, 225)
    PANEL_BORDER: Tuple[int, int, int, int] = (255, 255, 255, 62)
    PANEL_HIGHLIGHT: Tuple[int, int, int, int] = (255, 255, 255, 140)

    STAR_WHITE: Tuple[int, int, int] = (255, 255, 255)
    TEXT_PRIMARY: Tuple[int, int, int] = (242, 244, 248)
    TEXT_SECONDARY: Tuple[int, int, int] = (165, 172, 184)
    TEXT_MUTED: Tuple[int, int, int] = (108, 115, 128)

    CYAN_GLOW: Tuple[int, int, int] = (210, 235, 255)
    GOLD_ACCENT: Tuple[int, int, int] = (245, 210, 125)
    EMERALD: Tuple[int, int, int] = (120, 245, 170)
    CORAL_RED: Tuple[int, int, int] = (255, 95, 105)


_FONT_CACHE: Dict[Tuple[int, int], object] = {}

_WEIGHT_TAGS: Dict[int, Tuple[str, ...]] = {
    700: ("700", "bold", "semibold"),
    600: ("600", "semibold", "bold", "medium"),
    500: ("500", "medium", "regular"),
    400: ("400", "regular", "normal", "medium"),
    300: ("300", "light", "regular"),
}


def _weight_to_num(weight) -> int:
    if isinstance(weight, int):
        return min((300, 400, 500, 600, 700), key=lambda w: abs(w - weight))
    return {
        "light": 300,
        "regular": 400,
        "normal": 400,
        "medium": 500,
        "semibold": 600,
        "bold": 700,
    }.get(str(weight).lower(), 400)


def _find_space_grotesk_ttf(weight_num: int) -> Optional[Path]:
    """Search project ``assets/fonts`` and user font folders for static Space Grotesk TTF/OTF."""
    root = Path(__file__).resolve().parents[2]
    search_dirs = [
        root / "assets" / "fonts",
        root / "assets" / "fonts" / "static",
        root / "fonts",
        root / "fonts" / "static",
        Path.home() / "Library" / "Fonts",
        Path("/Library/Fonts"),
        Path.home() / ".local" / "share" / "fonts",
    ]
    candidates: List[Path] = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in (".ttf", ".otf"):
                    norm = p.stem.lower().replace(" ", "").replace("-", "").replace("_", "")
                    if "spacegrotesk" in norm and "variable" not in norm and "[wght]" not in p.name.lower():
                        candidates.append(p)
        except OSError:
            continue

    if not candidates:
        return None

    tags = _WEIGHT_TAGS.get(weight_num, ("regular",))
    for tag in tags:
        for p in candidates:
            if tag in p.stem.lower():
                return p
    return candidates[0]


def _ensure_font_init() -> None:
    if _PYGAME_AVAILABLE and not _pygame.font.get_init():
        _pygame.font.init()


def _font_renders_cleanly(fnt) -> bool:
    """Reject any font that renders 'O' as a solid opaque block."""
    try:
        s = fnt.render("O", True, (255, 255, 255))
        w, h = s.get_size()
        if w < 3 or h < 3:
            return False
        return (s.get_at((w // 2, h // 2)).a < 128) or (s.get_at((0, 0)).a < 128)
    except Exception:
        return False


def load_space_grotesk_font(size: int, weight=400):
    """
    Load Space Grotesk (or clean system sans-serif fallback) safely without
    synthetic-bold block artifacts. Returns None in headless mode.
    """
    if not _PYGAME_AVAILABLE:
        return None
    _ensure_font_init()
    w_num = _weight_to_num(weight)
    key = (int(size), w_num)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    ttf = _find_space_grotesk_ttf(w_num)
    if ttf is not None:
        try:
            fnt = _pygame.font.Font(str(ttf), int(size))
            if _font_renders_cleanly(fnt):
                _FONT_CACHE[key] = fnt
                return fnt
        except OSError:
            pass

    for family in ("spacegrotesk", "helveticaneue", "helvetica", "arial"):
        fnt = _pygame.font.SysFont(family, int(size), bold=False)
        if _font_renders_cleanly(fnt):
            _FONT_CACHE[key] = fnt
            return fnt

    fnt = _pygame.font.Font(None, int(size))
    _FONT_CACHE[key] = fnt
    return fnt


def load_headline_font(size: int, bold: bool = True):
    """Load clean Space Grotesk headline font (uses same verified pipeline as body text)."""
    return load_space_grotesk_font(size, weight=700 if bold else 600)


def load_body_font(size: int, bold: bool = False):
    """Load Space Grotesk at lighter weights (300 for small, 400-500 for medium)."""
    w = 500 if bold else (300 if size <= 15 else 400)
    return load_space_grotesk_font(size, weight=w)


# ---------------------------------------------------------------------------
# Camera Zoom / Scale Helper
# ---------------------------------------------------------------------------

def compute_camera_zoom_scale(
    screen_height_px: int,
    camera_distance_m: float,
    base_reference_distance_m: float = 50_000.0,
) -> Tuple[float, float]:
    """
    Compute ``(meters_to_pixels, camera_zoom)`` for ``vehicle_render``.
    """
    dist = max(10.0, float(camera_distance_m))
    ref = max(10.0, float(base_reference_distance_m))
    meters_to_pixels = (2.0 * float(screen_height_px)) / ref
    camera_zoom = ref / dist
    return meters_to_pixels, camera_zoom


# ---------------------------------------------------------------------------
# Deep-Black Space Backdrop & Sharp Monochrome UI Primitives
# ---------------------------------------------------------------------------

class SpaceBackdrop:
    """Cached offscreen deep-black space backdrop (#020204)."""

    def __init__(self, width: int, height: int, *, starfield: bool = True, horizon: bool = False) -> None:
        self._w = int(width)
        self._h = int(height)
        self._starfield = bool(starfield)
        self._surface = None

    def get_surface(self):
        if not _PYGAME_AVAILABLE:
            return None
        if self._surface is None:
            self._surface = self._build_surface()
        return self._surface

    def draw(self, target_surface) -> None:
        surf = self.get_surface()
        if surf is not None and target_surface is not None:
            target_surface.blit(surf, (0, 0))

    def _build_surface(self):
        w, h = self._w, self._h
        surf = _pygame.Surface((w, h)).convert()
        surf.fill(SpacePalette.VOID_BLACK)

        if self._starfield:
            rng = random.Random(20260704)
            star_layer = _pygame.Surface((w, h), _pygame.SRCALPHA)
            spectra = [
                (255, 255, 255),
                (230, 236, 245),
                (205, 220, 245),
                (245, 238, 222),
            ]
            for _ in range(320):
                sx = rng.randrange(0, w)
                sy = rng.randrange(0, h)
                mag = rng.random()
                sc = spectra[rng.randrange(len(spectra))]
                alpha = int(55 + 200 * (mag ** 1.6))
                if mag > 0.94:
                    _pygame.draw.circle(star_layer, (*sc, alpha), (sx, sy), 1)
                    if mag > 0.982:
                        arm = rng.randint(3, 5)
                        _pygame.draw.line(star_layer, (*sc, 110), (sx - arm, sy), (sx + arm, sy), 1)
                        _pygame.draw.line(star_layer, (*sc, 110), (sx, sy - arm), (sx, sy + arm), 1)
                else:
                    star_layer.set_at((sx, sy), (*sc, alpha))
            surf.blit(star_layer, (0, 0))

        frame = _pygame.Surface((w, h), _pygame.SRCALPHA)
        m, arm = 20, 16
        bc = (255, 255, 255, 65)
        for (x0, y0, dx, dy) in (
            (m, m, 1, 1),
            (w - m, m, -1, 1),
            (m, h - m, 1, -1),
            (w - m, h - m, -1, -1),
        ):
            _pygame.draw.line(frame, bc, (x0, y0), (x0 + dx * arm, y0), 1)
            _pygame.draw.line(frame, bc, (x0, y0), (x0, y0 + dy * arm), 1)
        surf.blit(frame, (0, 0))
        return surf


def draw_glass_panel(
    surface,
    rect,
    *,
    bg: Tuple[int, int, int, int] = SpacePalette.PANEL_BG,
    border: Tuple[int, int, int, int] = SpacePalette.PANEL_BORDER,
    highlight: Tuple[int, int, int, int] = SpacePalette.PANEL_HIGHLIGHT,
    radius: int = 0,
    corner_ticks: bool = True,
) -> None:
    """Draw a sharp-edged obsidian panel with a crisp 1px border and corner ticks."""
    if not _PYGAME_AVAILABLE or surface is None:
        return
    r = _pygame.Rect(rect)
    panel = _pygame.Surface((r.w, r.h), _pygame.SRCALPHA)
    _pygame.draw.rect(panel, bg, (0, 0, r.w, r.h), border_radius=radius)
    _pygame.draw.rect(panel, border, (0, 0, r.w, r.h), 1, border_radius=radius)
    if corner_ticks and r.w > 20 and r.h > 20:
        tc = highlight
        _pygame.draw.line(panel, tc, (0, 0), (8, 0), 1)
        _pygame.draw.line(panel, tc, (0, 0), (0, 8), 1)
        _pygame.draw.line(panel, tc, (r.w - 9, 0), (r.w - 1, 0), 1)
        _pygame.draw.line(panel, tc, (r.w - 1, 0), (r.w - 1, 8), 1)
        _pygame.draw.line(panel, tc, (0, r.h - 1), (8, r.h - 1), 1)
        _pygame.draw.line(panel, tc, (0, r.h - 9), (0, r.h - 1), 1)
        _pygame.draw.line(panel, tc, (r.w - 9, r.h - 1), (r.w - 1, r.h - 1), 1)
        _pygame.draw.line(panel, tc, (r.w - 1, r.h - 9), (r.w - 1, r.h - 1), 1)
    surface.blit(panel, r.topleft)


def draw_space_headline(
    surface,
    font,
    text: str,
    x: int,
    y: int,
    *,
    color: Tuple[int, int, int] = SpacePalette.STAR_WHITE,
    glow_color: Tuple[int, int, int] = (255, 255, 255),
    tracking: int = 0,
    underline_width: int = 0,
    centered: bool = False,
) -> int:
    """
    Simple, direct headline rendering using ``font.render(text, True, color)``
    (exact same pipeline as body text — zero extra overlays or redactions).
    """
    if not _PYGAME_AVAILABLE or surface is None or font is None:
        return 0
    surf = font.render(str(text), True, color)
    px = x - surf.get_width() // 2 if centered else x
    surface.blit(surf, (px, y))

    if underline_width > 0:
        uy = y + surf.get_height() + 6
        ux = x - underline_width // 2 if centered else x
        _pygame.draw.line(surface, (85, 92, 104), (ux, uy), (ux + underline_width, uy), 1)
        accent_w = min(underline_width, 64)
        ax = (x - accent_w // 2) if centered else ux
        _pygame.draw.line(surface, glow_color, (ax, uy), (ax + accent_w, uy), 1)
    return surf.get_width()


def draw_ui_button(
    surface,
    targets: list,
    mpos: Tuple[int, int],
    font,
    rect,
    label: str,
    action: Callable[[], None],
    *,
    bg: Tuple[int, int, int] = (10, 11, 14),
    bg_hover: Tuple[int, int, int] = (28, 30, 36),
    border: Tuple[int, int, int] = (180, 185, 195),
    text_col: Tuple[int, int, int] = SpacePalette.STAR_WHITE,
) -> None:
    """Draw a sharp-edged button and register it in *targets*."""
    if not _PYGAME_AVAILABLE or surface is None:
        return
    r = _pygame.Rect(rect)
    hovered = r.collidepoint(mpos)
    btn_surf = _pygame.Surface((r.w, r.h), _pygame.SRCALPHA)
    fill = (*bg_hover, 235) if hovered else (*bg, 215)
    _pygame.draw.rect(btn_surf, fill, (0, 0, r.w, r.h))
    _pygame.draw.rect(btn_surf, (*border, 240 if hovered else 125), (0, 0, r.w, r.h), 1)
    surface.blit(btn_surf, r.topleft)
    txt = font.render(label, True, text_col)
    surface.blit(txt, (r.centerx - txt.get_width() // 2, r.centery - txt.get_height() // 2))
    targets.append((r, action))


# ---------------------------------------------------------------------------
# Kerbal-Style Custom Rocket Builder UI Layout
# ---------------------------------------------------------------------------

def draw_builder_ui(
    surface,
    w: int,
    h: int,
    mpos: Tuple[int, int],
    *,
    font_head,
    font_md,
    font_sm,
    part_rows: List[dict],
    selected_row_idx: int,
    manual_fields: List[Tuple[str, str]],
    manual_buf: Dict[str, str],
    active_manual_idx: Optional[int],
    preview_spec,
    spec_error: Optional[str],
    preview_draw_fn: Callable[[object, Tuple[int, int], float], None],
    on_select_row: Callable[[int], None],
    on_cycle_part: Callable[[int, int], None],
    on_select_manual: Callable[[int], None],
    on_clear_manual: Callable[[int, str], None],
    on_launch: Callable[[], None],
    on_save_json: Callable[[], None],
    on_save_toml: Callable[[], None],
    on_browse: Callable[[], None],
    on_upload: Callable[[], None],
    on_back: Callable[[], None],
    status: Tuple[str, Tuple[int, int, int]],
) -> list:
    """
    Render the full Kerbal-style Custom Rocket Builder UI and return clickable
    ``(pygame.Rect, callback)`` targets.
    """
    if not _PYGAME_AVAILABLE or surface is None:
        return []

    PURE = SpacePalette.STAR_WHITE
    SUB = SpacePalette.TEXT_SECONDARY
    GREEN = SpacePalette.EMERALD
    RED = SpacePalette.CORAL_RED
    targets: list = []

    draw_space_headline(surface, font_head, "CUSTOM VEHICLE ASSEMBLY", 44, 24, underline_width=520)
    surface.blit(
        font_sm.render("Select parts [1-6], adjust values, or import .json / .toml (drag-and-drop supported).", True, SUB),
        (44, 64),
    )

    draw_glass_panel(surface, (44, 92, 540, 276))
    surface.blit(font_sm.render("MODULAR PART CATALOG", True, SUB), (60, 102))

    for i, row in enumerate(part_rows):
        y = 128 + 38 * i
        is_sel = (active_manual_idx is None and i == selected_row_idx)
        row_rect = _pygame.Rect(56, y, 516, 32)
        hov = row_rect.collidepoint(mpos)
        if is_sel or hov:
            rs = _pygame.Surface((row_rect.w, row_rect.h), _pygame.SRCALPHA)
            rs.fill((255, 255, 255, 22) if is_sel else (255, 255, 255, 10))
            _pygame.draw.rect(rs, (255, 255, 255, 200 if is_sel else 90), (0, 0, row_rect.w, row_rect.h), 1)
            surface.blit(rs, row_rect.topleft)

        shortcut = row.get("shortcut", str(i + 1))
        label_surf = font_sm.render(f"[{shortcut}] {row['label']}", True, PURE if is_sel else SUB)
        surface.blit(label_surf, (66, y + 7))

        val_rect = _pygame.Rect(246, y + 3, 256, 26)
        val_txt = font_sm.render(row["value_label"][:28], True, PURE)
        surface.blit(val_txt, (val_rect.x + 6, y + 7))

        targets.append((row_rect, lambda idx=i: on_select_row(idx)))
        draw_ui_button(surface, targets, mpos, font_sm, _pygame.Rect(214, y + 3, 26, 26),
                       "<", lambda idx=i: on_cycle_part(idx, -1))
        draw_ui_button(surface, targets, mpos, font_sm, _pygame.Rect(508, y + 3, 26, 26),
                       ">", lambda idx=i: on_cycle_part(idx, +1))

    draw_glass_panel(surface, (44, 380, 540, 214))
    surface.blit(font_sm.render("FINE-TUNE PARAMETERS (click field to edit)", True, SUB), (60, 390))
    for i, (mlabel, mkey) in enumerate(manual_fields):
        y = 414 + 34 * i
        active = (active_manual_idx == i)
        box_rect = _pygame.Rect(240, y, 272, 26)
        clr_rect = _pygame.Rect(518, y, 48, 26)
        bhov = box_rect.collidepoint(mpos)

        surface.blit(font_sm.render(mlabel, True, PURE if active else SUB), (60, y + 4))
        _pygame.draw.rect(surface, (28, 30, 36) if active else ((18, 20, 26) if bhov else (10, 11, 14)), box_rect)
        _pygame.draw.rect(surface, PURE if active else (75, 82, 92), box_rect, 1)
        val_s = manual_buf.get(mkey, "") + ("|" if active else "")
        surface.blit(font_sm.render(val_s[:28], True, PURE), (box_rect.x + 8, y + 4))

        targets.append((box_rect, lambda idx=i: on_select_manual(idx)))
        draw_ui_button(surface, targets, mpos, font_sm, clr_rect, "CLR",
                       lambda idx=i, k=mkey: on_clear_manual(idx, k),
                       bg=(24, 12, 14), bg_hover=(48, 20, 24), border=RED, text_col=RED)

    draw_glass_panel(surface, (600, 92, 270, 502))
    surface.blit(font_sm.render("LIVE VEHICLE PREVIEW", True, SUB), (618, 102))
    if preview_spec is not None:
        style_tag = getattr(preview_spec, "visual_style", "triangle").upper()
        surface.blit(font_sm.render(f"STYLE: {style_tag}", True, SUB), (618, 124))
        preview_draw_fn(preview_spec, (735, 345), -math.pi / 2.0)
    else:
        surface.blit(font_sm.render("INVALID PARAMETERS", True, RED), (650, 330))

    draw_glass_panel(surface, (886, 92, w - 930, 502))
    surface.blit(font_sm.render("LIVE VEHICLE TELEMETRY", True, SUB), (904, 102))

    if preview_spec is not None:
        twr = preview_spec.thrust_to_weight
        dv = preview_spec.delta_v_m_s
        ixx, iyy, izz = preview_spec.inertia_diag_kgm2
        rows = [
            ("Wet Mass", f"{preview_spec.wet_mass_kg:,.0f} kg", PURE),
            ("Dry Mass", f"{preview_spec.dry_mass_kg:,.0f} kg", PURE),
            ("Propellant", f"{preview_spec.propellant_mass_kg:,.0f} kg", PURE),
            ("Total Thrust", f"{preview_spec.max_thrust_n / 1e3:,.1f} kN", PURE),
            ("Vacuum Isp", f"{preview_spec.isp_s:,.1f} s", PURE),
            ("Launch TWR", f"{twr:.2f}", GREEN if twr > 1.0 else RED),
            ("Delta-V", f"{dv:,.0f} m/s", PURE),
            ("Dimensions", f"{preview_spec.length_m:.1f} m  x  {preview_spec.diameter_m:.1f} m", SUB),
            ("Ref Area", f"{preview_spec.ref_area_m2:.2f} m^2", SUB),
            ("Inertia Ixx", f"{ixx:.2e} kg·m^2", SUB),
            ("Inertia Iyy/zz", f"{iyy:.2e} kg·m^2", SUB),
        ]
        for idx_r, (k_lbl, v_lbl, v_col) in enumerate(rows):
            ry = 136 + idx_r * 31
            surface.blit(font_sm.render(k_lbl, True, SUB), (904, ry))
            v_surf = font_sm.render(v_lbl, True, v_col)
            surface.blit(v_surf, (w - 62 - v_surf.get_width(), ry))

        if preview_spec.propellant_mass_kg <= 0.0:
            warn_msg = "WARNING: 0 kg propellant — cannot ignite"
            warn_col = RED
        elif preview_spec.max_thrust_n <= 0.0:
            warn_msg = "WARNING: 0 N thrust — no propulsion"
            warn_col = RED
        elif twr <= 1.0:
            warn_msg = "WARNING: TWR <= 1.0 — Rocket will not lift off"
            warn_col = RED
        else:
            warn_msg = "FLIGHT READY — Launch TWR Nominal"
            warn_col = GREEN

        warn_rect = _pygame.Rect(904, 520, w - 966, 54)
        _pygame.draw.rect(surface, (28, 10, 12) if warn_col == RED else (10, 26, 16), warn_rect)
        _pygame.draw.rect(surface, warn_col, warn_rect, 1)
        surface.blit(font_sm.render(warn_msg[:38], True, warn_col), (914, 538))
    else:
        surface.blit(font_sm.render("INVALID SPECIFICATION", True, RED), (904, 140))
        if spec_error:
            surface.blit(font_sm.render(spec_error[:38], True, RED), (904, 170))

    draw_ui_button(surface, targets, mpos, font_md, _pygame.Rect(44, 608, 190, 42),
                   "LAUNCH [Enter]", on_launch,
                   bg=(12, 34, 20), bg_hover=(22, 60, 36), border=GREEN, text_col=GREEN)
    draw_ui_button(surface, targets, mpos, font_md, _pygame.Rect(248, 608, 165, 42),
                   "SAVE .JSON", on_save_json)
    draw_ui_button(surface, targets, mpos, font_md, _pygame.Rect(427, 608, 165, 42),
                   "SAVE .TOML", on_save_toml)
    draw_ui_button(surface, targets, mpos, font_md, _pygame.Rect(606, 608, 190, 42),
                   "BROWSE FOLDER", on_browse)
    draw_ui_button(surface, targets, mpos, font_md, _pygame.Rect(810, 608, 195, 42),
                   "UPLOAD FILE...", on_upload)
    draw_ui_button(surface, targets, mpos, font_md, _pygame.Rect(1019, 608, 140, 42),
                   "BACK [Esc]", on_back,
                   bg=(24, 12, 14), bg_hover=(50, 20, 24), border=RED, text_col=RED)

    if status[0]:
        draw_glass_panel(surface, (44, h - 52, w - 88, 34), radius=0, corner_ticks=False)
        surface.blit(font_sm.render(status[0][:120], True, status[1]), (58, h - 44))

    return targets


# ---------------------------------------------------------------------------
# ViewportConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ViewportConfig:
    """Display configuration for the render viewport."""

    width_px: int = 1280
    height_px: int = 720
    target_fps: float = 60.0
    title: str = "NOVA Flight Simulation"
    background_color: Tuple[int, int, int] = (2, 2, 4)
    show_hud: bool = True
    near_clip: float = 0.1
    far_clip: float = 1.0e9
    fov_deg: float = 60.0
    use_space_backdrop: bool = True

    def __post_init__(self) -> None:
        if self.width_px <= 0:
            raise ValueError(f"width_px must be positive; got {self.width_px}")
        if self.height_px <= 0:
            raise ValueError(f"height_px must be positive; got {self.height_px}")
        if self.target_fps <= 0.0:
            raise ValueError(f"target_fps must be positive; got {self.target_fps:.6g}")
        r, g, b = self.background_color
        for ch, name in ((r, 'R'), (g, 'G'), (b, 'B')):
            if not (0 <= ch <= 255):
                raise ValueError(f"background_color {name} must be in [0,255]; got {ch}")
        if self.near_clip <= 0.0:
            raise ValueError(f"near_clip must be positive; got {self.near_clip:.6g}")
        if self.far_clip <= self.near_clip:
            raise ValueError(
                f"far_clip ({self.far_clip:.6g}) must exceed near_clip ({self.near_clip:.6g})"
            )
        if not (0.0 < self.fov_deg < 180.0):
            raise ValueError(f"fov_deg must be in (0, 180); got {self.fov_deg:.6g}")
        object.__setattr__(self, "use_space_backdrop", bool(self.use_space_backdrop))

    @property
    def aspect_ratio(self) -> float:
        return self.width_px / self.height_px

    @property
    def frame_budget_s(self) -> float:
        return 1.0 / self.target_fps

    @property
    def center_px(self) -> Tuple[int, int]:
        return (self.width_px // 2, self.height_px // 2)


# ---------------------------------------------------------------------------
# RenderFrame — interpolated state for one display frame
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderFrame:
    """Interpolated telemetry snapshot ready for a single display frame."""

    position_eci: np.ndarray
    velocity_eci: np.ndarray
    quaternion: np.ndarray
    omega_body: np.ndarray
    mass: float
    mission_time: float
    altitude: float
    speed: float
    mach: float
    throttle: float
    thrust_magnitude: float
    alpha: float
    dynamic_pressure: float
    semi_major_axis: float
    eccentricity: float
    inclination: float
    apoapsis: float
    periapsis: float
    any_structural_failure: bool
    alpha_blend: float
    earlier_snap_time: float
    later_snap_time: float

    def __post_init__(self) -> None:
        for attr in ("position_eci", "velocity_eci", "quaternion", "omega_body"):
            arr = np.asarray(getattr(self, attr), dtype=np.float64)
            object.__setattr__(self, attr, arr)
        for attr in ("mass", "mission_time", "altitude", "speed", "mach",
                     "throttle", "thrust_magnitude", "alpha", "dynamic_pressure",
                     "semi_major_axis", "eccentricity", "inclination",
                     "apoapsis", "periapsis", "alpha_blend",
                     "earlier_snap_time", "later_snap_time"):
            object.__setattr__(self, attr, float(getattr(self, attr)))
        object.__setattr__(self, "any_structural_failure",
                           bool(self.any_structural_failure))

    @property
    def altitude_km(self) -> float:
        return self.altitude / 1_000.0

    @property
    def speed_km_s(self) -> float:
        return self.speed / 1_000.0

    def __repr__(self) -> str:
        return (
            f"RenderFrame(t={self.mission_time:.3f}s, "
            f"alt={self.altitude_km:.2f}km, "
            f"v={self.speed:.1f}m/s, "
            f"α={self.alpha_blend:.3f})"
        )


# ---------------------------------------------------------------------------
# Pure interpolation helpers
# ---------------------------------------------------------------------------

def _lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def _lerp_vec(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + t * (b - a)


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, dot)
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    result = s0 * q0 + s1 * q1
    norm = float(np.linalg.norm(result))
    if norm < 1.0e-12:
        return q0.copy()
    return result / norm


def interpolate_snapshots(
    snap_a: TelemetrySnapshot,
    snap_b: TelemetrySnapshot,
    t: float,
) -> RenderFrame:
    t = float(max(0.0, min(1.0, t)))

    def L(a: float, b: float) -> float:
        return _lerp(a, b, t)

    va = snap_a.vehicle_state
    vb = snap_b.vehicle_state
    pos = _lerp_vec(va.position_eci, vb.position_eci, t)
    vel = _lerp_vec(va.velocity_eci, vb.velocity_eci, t)
    quat = _slerp(va.quaternion, vb.quaternion, t)
    omega = _lerp_vec(va.omega_body, vb.omega_body, t)

    return RenderFrame(
        position_eci=pos,
        velocity_eci=vel,
        quaternion=quat,
        omega_body=omega,
        mass=L(va.mass, vb.mass),
        mission_time=L(snap_a.mission_time, snap_b.mission_time),
        altitude=L(snap_a.altitude, snap_b.altitude),
        speed=L(snap_a.speed, snap_b.speed),
        mach=L(snap_a.mach, snap_b.mach),
        throttle=L(snap_a.throttle, snap_b.throttle),
        thrust_magnitude=L(snap_a.thrust_magnitude, snap_b.thrust_magnitude),
        alpha=L(snap_a.alpha, snap_b.alpha),
        dynamic_pressure=L(snap_a.dynamic_pressure, snap_b.dynamic_pressure),
        semi_major_axis=L(snap_a.semi_major_axis, snap_b.semi_major_axis),
        eccentricity=L(snap_a.eccentricity, snap_b.eccentricity),
        inclination=L(snap_a.inclination, snap_b.inclination),
        apoapsis=L(snap_a.apoapsis, snap_b.apoapsis),
        periapsis=L(snap_a.periapsis, snap_b.periapsis),
        any_structural_failure=(
            snap_a.any_structural_failure or snap_b.any_structural_failure
        ),
        alpha_blend=t,
        earlier_snap_time=float(snap_a.mission_time),
        later_snap_time=float(snap_b.mission_time),
    )


# ---------------------------------------------------------------------------
# Viewport — render loop manager
# ---------------------------------------------------------------------------

class Viewport:
    """Variable-rate render loop manager."""

    def __init__(
        self,
        registry: TelemetryRegistry,
        config: Optional[ViewportConfig] = None,
    ) -> None:
        if not isinstance(registry, TelemetryRegistry):
            raise TypeError("registry must be a TelemetryRegistry")
        self._registry = registry
        self._config = config if config is not None else ViewportConfig()
        if not isinstance(self._config, ViewportConfig):
            raise TypeError("config must be a ViewportConfig")

        self._surface = None
        self._clock = None
        self._backdrop = SpaceBackdrop(
            self._config.width_px,
            self._config.height_px,
            starfield=True,
            horizon=False,
        )
        self._display_open = False
        self._frame_count: int = 0
        self._last_render_time: float = 0.0
        self._cam_pos_eci: Optional[np.ndarray] = None
        self._cam_basis: Optional[np.ndarray] = None
        self._focal_length: float = 100_000.0
        self._camera_distance_m: float = 50_000.0

    @property
    def config(self) -> ViewportConfig:
        return self._config

    @property
    def registry(self) -> TelemetryRegistry:
        return self._registry

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def display_open(self) -> bool:
        return self._display_open

    def set_camera_view(
        self,
        cam_pos_eci: np.ndarray,
        cam_basis: np.ndarray,
        focal_length: float,
        camera_distance_m: float,
    ) -> None:
        """Store active 3-D camera view, zoom, and projection parameters."""
        self._cam_pos_eci = np.asarray(cam_pos_eci, dtype=np.float64)
        self._cam_basis = np.asarray(cam_basis, dtype=np.float64)
        self._focal_length = float(focal_length)
        self._camera_distance_m = max(10.0, float(camera_distance_m))

    def camera_view_params(self) -> Dict[str, object]:
        """Return camera view, zoom, and projection kwargs for ``draw_vehicle_marker``."""
        dist = self._camera_distance_m
        m2px, cz = compute_camera_zoom_scale(self._config.height_px, dist)
        return {
            "cam_pos_eci": self._cam_pos_eci,
            "cam_basis": self._cam_basis,
            "focal_length": self._focal_length,
            "proj_scale": self._config.height_px / max(10.0, dist),
            "screen_center": (self._config.width_px * 0.5, self._config.height_px * 0.5),
            "meters_to_pixels": m2px,
            "camera_zoom": cz,
            "near_plane": self._config.near_clip,
        }

    def open_display(self) -> bool:
        if not _PYGAME_AVAILABLE:
            return False
        if self._display_open:
            return True
        _pygame.init()
        self._surface = _pygame.display.set_mode(
            (self._config.width_px, self._config.height_px)
        )
        _pygame.display.set_caption(self._config.title)
        self._clock = _pygame.time.Clock()
        self._display_open = True
        return True

    def close_display(self) -> None:
        if _PYGAME_AVAILABLE and self._display_open:
            _pygame.quit()
        self._surface = None
        self._clock = None
        self._display_open = False

    def get_render_frame(
        self,
        display_time: Optional[float] = None,
    ) -> Optional[RenderFrame]:
        history = self._registry.history
        if not history:
            return None
        if len(history) == 1:
            snap = history[0]
            return interpolate_snapshots(snap, snap, 1.0)
        if display_time is None:
            snap_b = history[-1]
            snap_a = history[-2]
            t = 1.0
        else:
            snap_a, snap_b, t = _find_bounding_pair(history, display_time)

        self._frame_count += 1
        self._last_render_time = float(
            snap_a.mission_time + t * (snap_b.mission_time - snap_a.mission_time)
        )
        return interpolate_snapshots(snap_a, snap_b, t)

    def tick_display(self) -> None:
        if _PYGAME_AVAILABLE and self._clock is not None:
            self._clock.tick(int(self._config.target_fps))

    def fill_background(self, surface=None) -> None:
        target = surface if surface is not None else self._surface
        if target is not None and _PYGAME_AVAILABLE:
            if self._config.use_space_backdrop:
                self._backdrop.draw(target)
            else:
                target.fill(self._config.background_color)

    def flip(self) -> None:
        if _PYGAME_AVAILABLE and self._display_open:
            _pygame.display.flip()

    def __repr__(self) -> str:
        return (
            f"Viewport({self._config.width_px}×{self._config.height_px}, "
            f"fps={self._config.target_fps:.0f}, "
            f"frames={self._frame_count}, "
            f"headless={not self._display_open})"
        )


def _find_bounding_pair(
    history: List[TelemetrySnapshot],
    display_time: float,
) -> Tuple[TelemetrySnapshot, TelemetrySnapshot, float]:
    times = [s.mission_time for s in history]
    if display_time <= times[0]:
        return history[0], history[0], 0.0
    if display_time >= times[-1]:
        return history[-2], history[-1], 1.0

    lo, hi = 0, len(times) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if times[mid] <= display_time:
            lo = mid
        else:
            hi = mid

    snap_a = history[lo]
    snap_b = history[hi]
    dt_span = times[hi] - times[lo]
    t = 0.0 if dt_span < 1.0e-12 else (display_time - times[lo]) / dt_span
    return snap_a, snap_b, float(t)