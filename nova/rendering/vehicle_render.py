"""
nova.rendering.vehicle_render
==============================
Close-up body-frame vehicle visualizer & rigid 3-D multi-part renderer
for Project NOVA (v2.1.0).

Architectural role
------------------
Phase 12 — Rendering.
Pipeline stage: Stage 12 (Renderer). Manages both:
  1. Headless 3-D body-frame segment geometry (`VehicleRenderer` -> `VehicleScene`)
  2. Single rigid 3-D multi-part rocket mesh projected from attitude & camera
     basis (`draw_vehicle_marker`, `project_rigid_rocket_faces`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from nova.frames.transforms import T_ENU_to_body, T_body_to_ENU
from nova.rendering.viewport import RenderFrame

# ---------------------------------------------------------------------------
# Segment shape types
# ---------------------------------------------------------------------------

SHAPE_CYLINDER = "cylinder"
SHAPE_CONE = "cone"
SHAPE_SPHERE = "sphere"
SHAPE_NOSECONE = "nosecone"

_VALID_SHAPES = {SHAPE_CYLINDER, SHAPE_CONE, SHAPE_SPHERE, SHAPE_NOSECONE}


# ---------------------------------------------------------------------------
# VehicleSegmentConfig — one physical body segment
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VehicleSegmentConfig:
    """Geometric description of one vehicle body segment."""

    segment_id: str
    shape: str
    x_start: float
    x_end: float
    radius_start: float
    radius_end: float
    color: Tuple[int, int, int]
    failure_color: Tuple[int, int, int] = (255, 60, 60)
    n_sides: int = 16
    is_engine: bool = False

    def __post_init__(self) -> None:
        if not self.segment_id.strip():
            raise ValueError("segment_id must be a non-empty string")
        if self.shape not in _VALID_SHAPES:
            raise ValueError(
                f"shape must be one of {sorted(_VALID_SHAPES)}; got '{self.shape}'"
            )
        if self.radius_start < 0.0:
            raise ValueError(f"radius_start must be ≥ 0; got {self.radius_start:.6g}")
        if self.radius_end < 0.0:
            raise ValueError(f"radius_end must be ≥ 0; got {self.radius_end:.6g}")
        if self.n_sides < 3:
            raise ValueError(f"n_sides must be ≥ 3; got {self.n_sides}")
        for rgb_attr in ("color", "failure_color"):
            r, g, b = getattr(self, rgb_attr)
            for ch, name in ((r, 'R'), (g, 'G'), (b, 'B')):
                if not (0 <= ch <= 255):
                    raise ValueError(f"{rgb_attr}.{name} must be in [0,255]; got {ch}")

    @property
    def length(self) -> float:
        return abs(self.x_start - self.x_end)

    @property
    def mean_radius(self) -> float:
        return 0.5 * (self.radius_start + self.radius_end)


# ---------------------------------------------------------------------------
# VehicleRenderConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VehicleRenderConfig:
    """Configuration for the body-frame vehicle renderer."""

    segments: List[VehicleSegmentConfig]
    camera_distance_m: float = 50.0
    camera_azimuth_rad: float = math.pi / 6.0
    camera_elevation_rad: float = math.pi / 8.0
    plume_max_length_m: float = 20.0
    plume_color: Tuple[int, int, int] = (255, 180, 60)
    plume_core_color: Tuple[int, int, int] = (255, 255, 200)
    failed_joint_ids: frozenset = field(default_factory=frozenset)
    show_reference_axes: bool = True

    def __post_init__(self) -> None:
        segs = list(self.segments)
        if not segs:
            raise ValueError("segments must be a non-empty list")
        for s in segs:
            if not isinstance(s, VehicleSegmentConfig):
                raise TypeError(f"All segments must be VehicleSegmentConfig; got {type(s)}")
        object.__setattr__(self, "segments", segs)

        if self.camera_distance_m <= 0.0:
            raise ValueError(
                f"camera_distance_m must be positive; got {self.camera_distance_m:.6g}"
            )
        if self.plume_max_length_m < 0.0:
            raise ValueError(
                f"plume_max_length_m must be ≥ 0; got {self.plume_max_length_m:.6g}"
            )
        object.__setattr__(self, "failed_joint_ids", frozenset(self.failed_joint_ids))


# ---------------------------------------------------------------------------
# Geometry output dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SegmentGeometry:
    segment_id: str
    outline_px: List[Tuple[float, float]]
    color: Tuple[int, int, int]
    is_failed: bool
    visible: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "segment_id", str(self.segment_id))
        object.__setattr__(self, "is_failed", bool(self.is_failed))
        object.__setattr__(self, "visible", bool(self.visible))


@dataclass(frozen=True)
class PlumeGeometry:
    active: bool
    length_m: float
    outline_px: List[Tuple[float, float]]
    core_px: List[Tuple[float, float]]
    nozzle_pos_body: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "active", bool(self.active))
        object.__setattr__(self, "length_m", float(self.length_m))
        arr = np.asarray(self.nozzle_pos_body, dtype=np.float64)
        object.__setattr__(self, "nozzle_pos_body", arr)


@dataclass(frozen=True)
class ReferenceAxis:
    label: str
    start_px: Tuple[float, float]
    end_px: Tuple[float, float]
    color: Tuple[int, int, int]


@dataclass(frozen=True)
class VehicleScene:
    segments: List[SegmentGeometry]
    plume: PlumeGeometry
    reference_axes: List[ReferenceAxis]
    camera_pos_body: np.ndarray
    render_time: float
    throttle: float
    any_structural_failure: bool

    def __post_init__(self) -> None:
        arr = np.asarray(self.camera_pos_body, dtype=np.float64)
        object.__setattr__(self, "camera_pos_body", arr)
        object.__setattr__(self, "render_time", float(self.render_time))
        object.__setattr__(self, "throttle", float(self.throttle))
        object.__setattr__(self, "any_structural_failure", bool(self.any_structural_failure))

    @property
    def visible_segments(self) -> List[SegmentGeometry]:
        return [s for s in self.segments if s.visible]

    @property
    def failed_segments(self) -> List[SegmentGeometry]:
        return [s for s in self.segments if s.is_failed]

    def __repr__(self) -> str:
        return (
            f"VehicleScene(t={self.render_time:.2f}s, "
            f"segments={len(self.segments)}, "
            f"visible={len(self.visible_segments)}, "
            f"plume_active={self.plume.active})"
        )


# ---------------------------------------------------------------------------
# Pure geometry helpers
# ---------------------------------------------------------------------------

def _body_camera_basis(azimuth: float, elevation: float) -> np.ndarray:
    sa, ca = math.sin(azimuth), math.cos(azimuth)
    se, ce = math.sin(elevation), math.cos(elevation)
    forward = np.array([-ca * ce, -sa * ce, -se], dtype=np.float64)
    world_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    rn = float(np.linalg.norm(right))
    if rn < 1.0e-10:
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    up = np.cross(right, forward)
    up /= float(np.linalg.norm(up))
    return np.column_stack([right, up, forward])


def _project_body(
    point_body: np.ndarray,
    cam_pos_body: np.ndarray,
    basis: np.ndarray,
    focal_length: float,
    screen_cx: float,
    screen_cy: float,
    scale: float,
) -> Optional[Tuple[float, float]]:
    delta = np.asarray(point_body, dtype=np.float64) - cam_pos_body
    x_cam = float(np.dot(delta, basis[:, 0]))
    y_cam = float(np.dot(delta, basis[:, 1]))
    z_cam = float(np.dot(delta, basis[:, 2]))
    if z_cam <= 0.01:
        return None
    px = x_cam / z_cam * focal_length * scale + screen_cx
    py = -y_cam / z_cam * focal_length * scale + screen_cy
    return (px, py)


def _segment_outline(
    seg: VehicleSegmentConfig,
    cam_pos: np.ndarray,
    basis: np.ndarray,
    focal_length: float,
    cx: float,
    cy: float,
    scale: float,
) -> List[Tuple[float, float]]:
    n = seg.n_sides
    outline: List[Tuple[float, float]] = []
    for x, r in ((seg.x_start, seg.radius_start), (seg.x_end, seg.radius_end)):
        ring = []
        for i in range(n):
            angle = 2.0 * math.pi * i / n
            y = r * math.cos(angle)
            z = r * math.sin(angle)
            pt = np.array([x, y, z], dtype=np.float64)
            px = _project_body(pt, cam_pos, basis, focal_length, cx, cy, scale)
            if px is not None:
                ring.append(px)
        outline.extend(ring)
    return outline


def _plume_outline(
    nozzle_x: float,
    nozzle_radius: float,
    plume_length: float,
    cam_pos: np.ndarray,
    basis: np.ndarray,
    focal_length: float,
    cx: float,
    cy: float,
    scale: float,
    n_sides: int = 12,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    outer: List[Tuple[float, float]] = []
    inner: List[Tuple[float, float]] = []
    for i in range(n_sides + 1):
        frac = i / n_sides
        x = nozzle_x - frac * plume_length
        r = nozzle_radius * (1.0 - frac)
        angle = 2.0 * math.pi * i / n_sides
        y = r * math.cos(angle)
        z = r * math.sin(angle)
        pt = np.array([x, y, z], dtype=np.float64)
        px = _project_body(pt, cam_pos, basis, focal_length, cx, cy, scale)
        if px is not None:
            outer.append(px)
    core_len = plume_length * 0.4
    for i in range(n_sides + 1):
        frac = i / n_sides
        x = nozzle_x - frac * core_len
        r = nozzle_radius * 0.35 * (1.0 - frac)
        angle = 2.0 * math.pi * i / n_sides
        y = r * math.cos(angle)
        z = r * math.sin(angle)
        pt = np.array([x, y, z], dtype=np.float64)
        px = _project_body(pt, cam_pos, basis, focal_length, cx, cy, scale)
        if px is not None:
            inner.append(px)
    return outer, inner


# ---------------------------------------------------------------------------
# VehicleRenderer
# ---------------------------------------------------------------------------

class VehicleRenderer:
    """Body-frame vehicle renderer: converts RenderFrame → VehicleScene."""

    def __init__(
        self,
        config: VehicleRenderConfig,
        screen_width: int = 1280,
        screen_height: int = 720,
    ) -> None:
        if not isinstance(config, VehicleRenderConfig):
            raise TypeError("config must be a VehicleRenderConfig")
        if screen_width <= 0 or screen_height <= 0:
            raise ValueError("screen dimensions must be positive")
        self._config = config
        self._sw = screen_width
        self._sh = screen_height

    @property
    def config(self) -> VehicleRenderConfig:
        return self._config

    def build(self, frame: RenderFrame) -> VehicleScene:
        if not isinstance(frame, RenderFrame):
            raise TypeError(f"frame must be a RenderFrame; got {type(frame).__name__}")

        cfg = self._config
        cx, cy = self._sw / 2.0, self._sh / 2.0

        az = cfg.camera_azimuth_rad
        el = cfg.camera_elevation_rad
        dist = cfg.camera_distance_m
        cam_pos = np.array([
            dist * math.cos(el) * math.cos(az),
            dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
        ], dtype=np.float64)
        basis = _body_camera_basis(az, el)

        total_length = max(
            (abs(s.x_start) + abs(s.x_end) for s in cfg.segments),
            default=10.0,
        )
        focal_length = dist * 0.8
        scale = min(self._sw, self._sh) / max(total_length * 2.0, 1.0)

        failed_ids = cfg.failed_joint_ids
        any_fail = False
        segment_geoms: List[SegmentGeometry] = []

        for seg in cfg.segments:
            is_failed = seg.segment_id in failed_ids
            if is_failed:
                any_fail = True
            color = seg.failure_color if is_failed else seg.color
            outline = _segment_outline(seg, cam_pos, basis, focal_length, cx, cy, scale)
            visible = len(outline) > 0
            segment_geoms.append(SegmentGeometry(
                segment_id=seg.segment_id,
                outline_px=outline,
                color=color,
                is_failed=is_failed,
                visible=visible,
            ))

        engine_seg = next((s for s in cfg.segments if s.is_engine), None)
        throttle = float(frame.throttle)
        plume_active = throttle > 1.0e-3 and engine_seg is not None
        plume_length = 0.0
        outer_pts: List[Tuple[float, float]] = []
        inner_pts: List[Tuple[float, float]] = []
        nozzle_pos = np.zeros(3, dtype=np.float64)

        if engine_seg is not None:
            nozzle_x = engine_seg.x_end
            nozzle_r = engine_seg.radius_end
            nozzle_pos = np.array([nozzle_x, 0.0, 0.0], dtype=np.float64)

            if plume_active:
                mach_factor = max(0.1, 1.0 - 0.05 * max(0.0, frame.mach))
                plume_length = cfg.plume_max_length_m * throttle * mach_factor
                outer_pts, inner_pts = _plume_outline(
                    nozzle_x, nozzle_r, plume_length,
                    cam_pos, basis, focal_length, cx, cy, scale,
                )

        plume = PlumeGeometry(
            active=plume_active,
            length_m=plume_length,
            outline_px=outer_pts,
            core_px=inner_pts,
            nozzle_pos_body=nozzle_pos,
        )

        ref_axes: List[ReferenceAxis] = []
        if cfg.show_reference_axes:
            axis_len = total_length * 0.25
            origin = np.zeros(3, dtype=np.float64)
            for direction, label, color in (
                (np.array([1, 0, 0], dtype=np.float64), "+X", (255, 80, 80)),
                (np.array([0, 1, 0], dtype=np.float64), "+Y", (80, 255, 80)),
                (np.array([0, 0, 1], dtype=np.float64), "+Z", (80, 80, 255)),
            ):
                tip = direction * axis_len
                p0 = _project_body(origin, cam_pos, basis, focal_length, cx, cy, scale)
                p1 = _project_body(tip, cam_pos, basis, focal_length, cx, cy, scale)
                if p0 is not None and p1 is not None:
                    ref_axes.append(ReferenceAxis(
                        label=label,
                        start_px=p0,
                        end_px=p1,
                        color=color,
                    ))

        return VehicleScene(
            segments=segment_geoms,
            plume=plume,
            reference_axes=ref_axes,
            camera_pos_body=cam_pos,
            render_time=frame.mission_time,
            throttle=throttle,
            any_structural_failure=any_fail,
        )

    def __repr__(self) -> str:
        return (
            f"VehicleRenderer(segments={len(self._config.segments)}, "
            f"{self._sw}×{self._sh}px)"
        )


def default_rocket_config(
    total_length_m: float = 40.0,
    max_radius_m: float = 1.85,
) -> VehicleRenderConfig:
    """Build a VehicleRenderConfig representing a two-stage rocket."""
    L = total_length_m
    R = max_radius_m

    segments = [
        VehicleSegmentConfig(
            segment_id="nose_cone",
            shape=SHAPE_NOSECONE,
            x_start=L,
            x_end=L * 0.85,
            radius_start=0.0,
            radius_end=R * 0.6,
            color=(220, 220, 220),
        ),
        VehicleSegmentConfig(
            segment_id="payload_fairing",
            shape=SHAPE_CYLINDER,
            x_start=L * 0.85,
            x_end=L * 0.65,
            radius_start=R * 0.6,
            radius_end=R * 0.6,
            color=(200, 200, 200),
        ),
        VehicleSegmentConfig(
            segment_id="inter_stage",
            shape=SHAPE_CONE,
            x_start=L * 0.65,
            x_end=L * 0.60,
            radius_start=R * 0.6,
            radius_end=R,
            color=(160, 160, 160),
        ),
        VehicleSegmentConfig(
            segment_id="first_stage_body",
            shape=SHAPE_CYLINDER,
            x_start=L * 0.60,
            x_end=L * 0.10,
            radius_start=R,
            radius_end=R,
            color=(240, 240, 245),
        ),
        VehicleSegmentConfig(
            segment_id="engine_section",
            shape=SHAPE_CONE,
            x_start=L * 0.10,
            x_end=0.0,
            radius_start=R,
            radius_end=R * 0.55,
            color=(80, 80, 80),
            is_engine=True,
        ),
    ]

    return VehicleRenderConfig(
        segments=segments,
        camera_distance_m=total_length_m * 2.0,
        plume_max_length_m=total_length_m * 0.5,
    )


# ---------------------------------------------------------------------------
# Rigid 3-D Body-Frame Rocket Mesh, Attitude/Camera Projection & Shading
# ---------------------------------------------------------------------------

try:
    import pygame as _pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    _pygame = None          # type: ignore[assignment]
    _PYGAME_AVAILABLE = False


_Face3D = Tuple[List[np.ndarray], Tuple[int, int, int], bool, bool]


def _frustum_faces(
    x0: float,
    x1: float,
    r0: float,
    r1: float,
    color: Tuple[int, int, int],
    *,
    n_sides: int = 12,
    oy: float = 0.0,
    oz: float = 0.0,
    shaded: bool = True,
    double_sided: bool = False,
    inward: bool = False,
) -> List[_Face3D]:
    """
    Build 3-D body-frame polygon faces for a cylinder/cone frustum along +X_body.
    When ``inward=True``, reverses winding so normals point inward (hollow bells).
    """
    faces: List[_Face3D] = []
    ring0: List[np.ndarray] = []
    ring1: List[np.ndarray] = []
    for i in range(n_sides):
        ang = 2.0 * math.pi * i / n_sides
        cy, cz = math.cos(ang), math.sin(ang)
        ring0.append(np.array([x0, oy + r0 * cy, oz + r0 * cz], dtype=np.float64))
        ring1.append(np.array([x1, oy + r1 * cy, oz + r1 * cz], dtype=np.float64))
    for i in range(n_sides):
        j = (i + 1) % n_sides
        if r0 > 1.0e-6 and r1 > 1.0e-6:
            pts = [ring0[i], ring0[j], ring1[j], ring1[i]]
        elif r1 <= 1.0e-6:
            pts = [ring0[i], ring0[j], ring1[i]]
        else:
            pts = [ring0[i], ring1[j], ring1[i]]
        if inward:
            pts = list(reversed(pts))
        faces.append((pts, color, shaded, double_sided))
    return faces


def _disc_faces(
    x_pos: float,
    radius: float,
    color: Tuple[int, int, int],
    *,
    facing_positive_x: bool = True,
    n_sides: int = 12,
    oy: float = 0.0,
    oz: float = 0.0,
    shaded: bool = True,
) -> List[_Face3D]:
    """Build circular bulkhead/throat cap faces perpendicular to the body X axis."""
    if radius <= 1.0e-6:
        return []
    center = np.array([x_pos, oy, oz], dtype=np.float64)
    ring = [
        np.array(
            [
                x_pos,
                oy + radius * math.cos(2.0 * math.pi * i / n_sides),
                oz + radius * math.sin(2.0 * math.pi * i / n_sides),
            ],
            dtype=np.float64,
        )
        for i in range(n_sides)
    ]
    faces: List[_Face3D] = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        pts = [center, ring[i], ring[j]] if facing_positive_x else [center, ring[j], ring[i]]
        faces.append((pts, color, shaded, False))
    return faces


def _annulus_faces(
    x_pos: float,
    r_inner: float,
    r_outer: float,
    color: Tuple[int, int, int],
    *,
    facing_positive_x: bool = False,
    n_sides: int = 12,
    oy: float = 0.0,
    oz: float = 0.0,
    shaded: bool = True,
) -> List[_Face3D]:
    """Build a 3-D annular ring (e.g., circular nozzle exit lip)."""
    faces: List[_Face3D] = []
    in_ring = [
        np.array([x_pos, oy + r_inner * math.cos(2.0 * math.pi * i / n_sides),
                  oz + r_inner * math.sin(2.0 * math.pi * i / n_sides)], dtype=np.float64)
        for i in range(n_sides)
    ]
    out_ring = [
        np.array([x_pos, oy + r_outer * math.cos(2.0 * math.pi * i / n_sides),
                  oz + r_outer * math.sin(2.0 * math.pi * i / n_sides)], dtype=np.float64)
        for i in range(n_sides)
    ]
    for i in range(n_sides):
        j = (i + 1) % n_sides
        if facing_positive_x:
            pts = [in_ring[i], out_ring[i], out_ring[j], in_ring[j]]
        else:
            pts = [in_ring[i], in_ring[j], out_ring[j], out_ring[i]]
        faces.append((pts, color, shaded, False))
    return faces


def _box_faces(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    color: Tuple[int, int, int],
    *,
    shaded: bool = True,
) -> List[_Face3D]:
    """Build 6 outward-wound rigid 3-D faces for an axis-aligned body-frame box."""
    p000 = np.array([x0, y0, z0], dtype=np.float64)
    p100 = np.array([x1, y0, z0], dtype=np.float64)
    p010 = np.array([x0, y1, z0], dtype=np.float64)
    p110 = np.array([x1, y1, z0], dtype=np.float64)
    p001 = np.array([x0, y0, z1], dtype=np.float64)
    p101 = np.array([x1, y0, z1], dtype=np.float64)
    p011 = np.array([x0, y1, z1], dtype=np.float64)
    p111 = np.array([x1, y1, z1], dtype=np.float64)
    return [
        ([p100, p110, p111, p101], color, shaded, False),
        ([p000, p001, p011, p010], color, shaded, False),
        ([p010, p011, p111, p110], color, shaded, False),
        ([p000, p100, p101, p001], color, shaded, False),
        ([p001, p101, p111, p011], color, shaded, False),
        ([p000, p010, p110, p100], color, shaded, False),
    ]


def _engine_bell_faces(
    x_exit: float,
    x_mount: float,
    r_exit: float,
    r_throat: float,
    bell_col: Tuple[int, int, int],
    *,
    oy: float = 0.0,
    oz: float = 0.0,
    n_sides: int = 10,
) -> List[_Face3D]:
    """
    Build a true 3-D hollow engine bell: outer nozzle wall, exit lip annulus,
    recessed inner bell wall, and dark circular combustion throat opening.
    """
    r_in_exit = r_exit * 0.84
    r_in_throat = max(r_throat * 0.68, r_exit * 0.36)
    x_throat = x_mount - 0.12 * (x_mount - x_exit)
    faces: List[_Face3D] = []
    faces.extend(_frustum_faces(
        x_exit, x_mount, r_exit, r_throat, bell_col,
        n_sides=n_sides, oy=oy, oz=oz, shaded=True,
    ))
    faces.extend(_annulus_faces(
        x_exit, r_in_exit, r_exit, (90, 96, 108),
        facing_positive_x=False, n_sides=n_sides, oy=oy, oz=oz, shaded=True,
    ))
    faces.extend(_frustum_faces(
        x_exit, x_throat, r_in_exit, r_in_throat, (24, 26, 32),
        n_sides=n_sides, oy=oy, oz=oz, shaded=True, inward=True,
    ))
    faces.extend(_disc_faces(
        x_throat, r_in_throat, (8, 9, 12),
        facing_positive_x=False, n_sides=n_sides, oy=oy, oz=oz, shaded=False,
    ))
    return faces


def _build_rigid_rocket_mesh(
    spec,
    *,
    throttle: float = 0.0,
    gimbal_pitch: float = 0.0,
    gimbal_yaw: float = 0.0,
    grounded_failure: bool = False,
) -> List[_Face3D]:
    """
    Construct one unified rigid 3-D rocket mesh in the vehicle Body Frame [m]
    (+X forward/nose, +Y right, +Z down, centred at CoM).
    """
    L = float(spec.length_m)
    R = max(0.5, float(spec.diameter_m) * 0.5)
    style = str(getattr(spec, "visual_style", "spacex")).lower()
    is_nasa = (style == "nasa")

    nose_part = getattr(spec, "nose_part", None) or "Payload Fairing"
    engine_part = getattr(spec, "engine_part", None) or "Medium Kerolox Lifter"
    booster_part = getattr(spec, "booster_part", None) or "None"
    fins_part = getattr(spec, "fins_part", None) or "None"

    x_aft = -0.5 * L
    x_eng_top = x_aft + 0.08 * L
    x_inter_bot = 0.5 * L - 0.32 * L
    x_tank_top = 0.5 * L - 0.24 * L
    x_nose = 0.5 * L

    core_col = (214, 108, 42) if is_nasa else (238, 242, 248)
    upper_col = (242, 244, 248)
    dark_col = (34, 38, 46)
    charcoal_col = (56, 62, 74)
    bulkhead_col = (44, 48, 56)

    faces: List[_Face3D] = []

    # 1. Core Tank, Aft/Forward Bulkheads & Interstage
    faces.extend(_frustum_faces(x_eng_top, x_inter_bot, R, R, core_col, n_sides=12))
    faces.extend(_disc_faces(x_eng_top, R, bulkhead_col, facing_positive_x=False, n_sides=12))
    faces.extend(_frustum_faces(x_inter_bot, x_tank_top, R * 1.005, R * 1.005, dark_col, n_sides=12))
    faces.extend(_disc_faces(x_tank_top, R, bulkhead_col, facing_positive_x=True, n_sides=12))

    # SpaceX landing-leg fairings (4 solid 3-D pods at base)
    if style == "spacex":
        leg_top = x_eng_top + 0.14 * L
        for k in range(4):
            ang = k * (math.pi * 0.5) + math.pi * 0.25
            ca, sa = math.cos(ang), math.sin(ang)
            tang_y, tang_z = -sa * R * 0.16, ca * R * 0.16
            p_in = np.array([x_eng_top, R * 0.95 * ca, R * 0.95 * sa], dtype=np.float64)
            p_out = np.array([x_eng_top, R * 1.20 * ca, R * 1.20 * sa], dtype=np.float64)
            p_l = np.array([x_eng_top, R * 0.98 * ca - tang_y, R * 0.98 * sa - tang_z], dtype=np.float64)
            p_r = np.array([x_eng_top, R * 0.98 * ca + tang_y, R * 0.98 * sa + tang_z], dtype=np.float64)
            p_top = np.array([leg_top, R * 0.99 * ca, R * 0.99 * sa], dtype=np.float64)
            faces.append(([p_l, p_out, p_top], dark_col, True, False))
            faces.append(([p_out, p_r, p_top], charcoal_col, True, False))
            faces.append(([p_in, p_r, p_out, p_l], bulkhead_col, True, False))

    # 2. Nose / Command Module
    if "Fairing" in nose_part:
        shroud_r = R * 1.08
        x_shroud_base = x_tank_top + 0.03 * L
        x_shroud_mid = x_tank_top + 0.55 * (x_nose - x_tank_top)
        faces.extend(_frustum_faces(x_tank_top, x_shroud_base, R, shroud_r, upper_col, n_sides=12))
        faces.extend(_frustum_faces(x_shroud_base, x_shroud_mid, shroud_r, shroud_r * 0.92, upper_col, n_sides=12))
        faces.extend(_frustum_faces(x_shroud_mid, x_nose, shroud_r * 0.92, 0.0, upper_col, n_sides=12))
    elif "Capsule" in nose_part:
        x_cap_mid = x_tank_top + 0.68 * (x_nose - x_tank_top)
        faces.extend(_frustum_faces(x_tank_top, x_cap_mid, R, R * 0.52, upper_col, n_sides=12))
        faces.extend(_frustum_faces(x_cap_mid, x_nose, R * 0.52, R * 0.08, (190, 200, 215), n_sides=12))
        faces.extend(_disc_faces(x_nose, R * 0.08, dark_col, facing_positive_x=True, n_sides=8))
    else:
        x_pr_mid = x_nose - 0.04 * L
        faces.extend(_frustum_faces(x_tank_top, x_pr_mid, R * 0.85, R * 0.45, (195, 202, 214), n_sides=10))
        faces.extend(_frustum_faces(x_pr_mid, x_nose, R * 0.45, 0.0, (130, 140, 155), n_sides=10))

    # 3. Core Engine Bells (1, 3, or 5 clustered 3-D hollow bells) + Exhaust Plumes
    if "Vacuum" in engine_part:
        bell_offsets = [(0.0, 0.0)]
        bell_r = R * 0.72
    elif "Kerolox" in engine_part:
        bell_r = R * 0.34
        off = R * 0.52
        bell_offsets = [
            (off * math.cos(2.0 * math.pi * i / 3.0), off * math.sin(2.0 * math.pi * i / 3.0))
            for i in range(3)
        ]
    else:
        bell_r = R * 0.28
        off = R * 0.58
        bell_offsets = [(0.0, 0.0)] + [
            (off * math.cos(2.0 * math.pi * i / 4.0), off * math.sin(2.0 * math.pi * i / 4.0))
            for i in range(4)
        ]

    for oy, oz in bell_offsets:
        faces.extend(_engine_bell_faces(
            x_aft, x_eng_top, bell_r, bell_r * 0.54, dark_col,
            oy=oy, oz=oz, n_sides=10,
        ))
        if throttle > 0.0 and not grounded_failure:
            p_len = L * (0.30 + 0.46 * float(throttle))
            tip_y = oy + math.sin(float(gimbal_pitch) * 0.35) * p_len * 0.35
            tip_z = oz + math.sin(float(gimbal_yaw) * 0.35) * p_len * 0.35
            p_tip = np.array([x_aft - p_len, tip_y, tip_z], dtype=np.float64)
            p_core_tip = np.array([x_aft - p_len * 0.48, oy + (tip_y - oy) * 0.5, oz + (tip_z - oz) * 0.5], dtype=np.float64)
            outer_col = (255, 165, 50) if not is_nasa else (255, 210, 110)
            core_plume_col = (255, 245, 200)
            n_p = 8
            for i in range(n_p):
                a0 = 2.0 * math.pi * i / n_p
                a1 = 2.0 * math.pi * ((i + 1) % n_p) / n_p
                q0 = np.array([x_aft, oy + bell_r * 0.78 * math.cos(a0), oz + bell_r * 0.78 * math.sin(a0)], dtype=np.float64)
                q1 = np.array([x_aft, oy + bell_r * 0.78 * math.cos(a1), oz + bell_r * 0.78 * math.sin(a1)], dtype=np.float64)
                c0 = np.array([x_aft, oy + bell_r * 0.42 * math.cos(a0), oz + bell_r * 0.42 * math.sin(a0)], dtype=np.float64)
                c1 = np.array([x_aft, oy + bell_r * 0.42 * math.cos(a1), oz + bell_r * 0.42 * math.sin(a1)], dtype=np.float64)
                faces.append(([q0, q1, p_tip], outer_col, False, True))
                faces.append(([c0, c1, p_core_tip], core_plume_col, False, True))

    # 4. Side Boosters (rigidly attached along ±Y body axis)
    if booster_part != "None":
        b_r = max(0.4, R * 0.44)
        b_lat = R + b_r * 1.16
        b_bot = x_eng_top + 0.02 * L
        b_top = b_bot + 0.58 * L
        b_cone = b_top + b_r * 2.2
        b_nozzle_exit = x_aft + 0.01 * L
        band_y0 = b_bot + 0.22 * (b_top - b_bot)
        band_y1 = band_y0 + 0.09 * (b_top - b_bot)
        cap_col = (22, 24, 28) if is_nasa else dark_col
        is_solid = "Solid" in booster_part

        for side in (-1.0, 1.0):
            yc = side * b_lat
            faces.extend(_frustum_faces(b_bot, band_y0, b_r, b_r, (236, 238, 242), n_sides=10, oy=yc))
            faces.extend(_frustum_faces(band_y0, band_y1, b_r * 1.01, b_r * 1.01, cap_col, n_sides=10, oy=yc))
            faces.extend(_frustum_faces(band_y1, b_top, b_r, b_r, (236, 238, 242), n_sides=10, oy=yc))
            faces.extend(_frustum_faces(b_top, b_cone, b_r, 0.0, cap_col, n_sides=10, oy=yc))
            faces.extend(_disc_faces(b_bot, b_r, bulkhead_col, facing_positive_x=False, n_sides=10, oy=yc))
            faces.extend(_engine_bell_faces(
                b_nozzle_exit, b_bot, b_r * 0.76, b_r * 0.44, dark_col,
                oy=yc, oz=0.0, n_sides=8,
            ))
            y_lo = min(side * R * 0.9, yc - side * b_r * 0.8)
            y_hi = max(side * R * 0.9, yc - side * b_r * 0.8)
            for sx_pos in (b_bot + 0.14 * (b_top - b_bot), b_top - 0.12 * (b_top - b_bot)):
                faces.extend(_box_faces(
                    sx_pos - 0.012 * L, sx_pos + 0.012 * L,
                    y_lo, y_hi, -b_r * 0.22, b_r * 0.22, charcoal_col,
                ))

            if throttle > 0.0 and not grounded_failure:
                bp_len = L * (0.24 + 0.36 * float(throttle))
                bp_tip = np.array([b_nozzle_exit - bp_len, yc, 0.0], dtype=np.float64)
                bp_col = (255, 190, 95) if is_solid else (255, 145, 45)
                for i in range(6):
                    a0 = 2.0 * math.pi * i / 6
                    a1 = 2.0 * math.pi * ((i + 1) % 6) / 6
                    q0 = np.array([b_nozzle_exit, yc + b_r * 0.62 * math.cos(a0), b_r * 0.62 * math.sin(a0)], dtype=np.float64)
                    q1 = np.array([b_nozzle_exit, yc + b_r * 0.62 * math.cos(a1), b_r * 0.62 * math.sin(a1)], dtype=np.float64)
                    faces.append(([q0, q1, bp_tip], bp_col, False, True))

    # 5. Solid 3-D Aero Fins (Delta or Grid)
    if fins_part == "Delta Fins":
        f_span = R * 1.15
        f_root = 0.16 * L
        f_thick = max(0.08, R * 0.08)
        f_col = dark_col if not is_nasa else (228, 232, 238)
        for ang in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
            cy, cz = math.cos(ang), math.sin(ang)
            ty, tz = -cz * f_thick, cy * f_thick
            r_in = R * 0.92
            r_out = R + f_span
            p_a = np.array([x_eng_top, r_in * cy, r_in * cz], dtype=np.float64)
            p_b = np.array([x_eng_top + f_root, r_in * cy, r_in * cz], dtype=np.float64)
            p_c = np.array([x_eng_top + f_root * 0.25, r_out * cy, r_out * cz], dtype=np.float64)
            p_d = np.array([x_eng_top - 0.02 * L, r_out * cy, r_out * cz], dtype=np.float64)
            off = np.array([0.0, ty, tz], dtype=np.float64)
            faces.append(([p_a + off, p_b + off, p_c + off, p_d + off], f_col, True, True))
            faces.append(([p_a - off, p_d - off, p_c - off, p_b - off], f_col, True, True))
    elif fins_part == "Grid Fins":
        gf_x0 = x_tank_top - 0.045 * L
        gf_x1 = x_tank_top - 0.010 * L
        gf_span = R * 0.65
        for side_y, side_z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if side_y != 0:
                y0 = side_y * R
                y1 = side_y * (R + gf_span)
                faces.extend(_box_faces(gf_x0, gf_x1, min(y0, y1), max(y0, y1), -R * 0.16, R * 0.16, charcoal_col))
            else:
                z0 = side_z * R
                z1 = side_z * (R + gf_span)
                faces.extend(_box_faces(gf_x0, gf_x1, -R * 0.16, R * 0.16, min(z0, z1), max(z0, z1), charcoal_col))

    return faces


def _clip_polygon_near_plane(pts_cam: List[np.ndarray], near_plane: float) -> List[np.ndarray]:
    """
    Sutherland-Hodgman clip against ``z_cam >= near_plane`` before dividing by z
    so vertices near or behind the camera never divide by zero or explode.
    """
    if not pts_cam:
        return []
    clipped: List[np.ndarray] = []
    n = len(pts_cam)
    for i in range(n):
        a = pts_cam[i]
        b = pts_cam[(i + 1) % n]
        za = float(a[2])
        zb = float(b[2])
        in_a = za >= near_plane
        in_b = zb >= near_plane
        if in_a and in_b:
            clipped.append(b)
        elif in_a and not in_b:
            t = (near_plane - za) / (zb - za)
            clipped.append(a + t * (b - a))
        elif not in_a and in_b:
            t = (near_plane - za) / (zb - za)
            clipped.append(a + t * (b - a))
            clipped.append(b)
    return clipped


def _preview_rotation_b2c(heading_rad: float, roll_iso: float = 0.42, pitch_iso: float = 0.16) -> np.ndarray:
    """Rigid body->camera matrix oriented along *heading_rad* with fixed 3-D tilt."""
    ch, sh = math.cos(-heading_rad), math.sin(-heading_rad)
    rz_h = np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cr, sr = math.cos(roll_iso), math.sin(roll_iso)
    rx_iso = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    cp, sp = math.cos(pitch_iso), math.sin(pitch_iso)
    ry_iso = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    return rz_h @ ry_iso @ rx_iso


def _draw_pad_smoke(
    surface,
    sx: float,
    sy: float,
    fwd_x: float,
    fwd_y: float,
    aft_px: float,
    core_r_px: float,
    smoke_phase: float,
) -> None:
    """Draw pad smoke & sparks when launch fails (TWR <= 1 or missing fuel)."""
    bx = sx + aft_px * fwd_x
    by = sy + aft_px * fwd_y
    smoke = _pygame.Surface(surface.get_size(), _pygame.SRCALPHA)
    for k in range(8):
        ang = smoke_phase * 2.2 + k * (math.pi / 4.0)
        spread = (1.0 + (k % 3) * 0.65) * max(6.0, core_r_px * 2.2)
        px = bx - fwd_x * (4.0 + (k % 2) * 5.0) + math.cos(ang) * spread
        py = by - fwd_y * (4.0 + (k % 2) * 5.0) + math.sin(ang) * spread * 0.6
        rad = max(3, int(max(4.0, core_r_px * 1.4) + 3.0 * math.sin(smoke_phase * 3.0 + k)))
        alpha = max(35, min(140, int(110 - k * 8)))
        _pygame.draw.circle(smoke, (185, 190, 200, alpha), (int(px), int(py)), rad)
        if k % 2 == 0:
            ex = bx + math.cos(ang * 1.7) * spread * 0.85
            ey = by + math.sin(ang * 1.7) * spread * 0.55
            _pygame.draw.circle(smoke, (255, 175, 70, 210), (int(ex), int(ey)), 2)
    surface.blit(smoke, (0, 0))


def project_rigid_rocket_faces(
    spec,
    r_b2c: np.ndarray,
    ship_cam_pos: np.ndarray,
    focal_length: float,
    proj_scale: float,
    screen_center: Tuple[float, float],
    *,
    throttle: float = 0.0,
    gimbal_pitch: float = 0.0,
    gimbal_yaw: float = 0.0,
    grounded_failure: bool = False,
    near_plane: float = 0.5,
) -> List[Tuple[float, List[Tuple[float, float]], Tuple[int, int, int]]]:
    """
    Transform the single rigid 3-D body-frame rocket mesh into camera space,
    cull back-faces, clip against ``z_cam >= near_plane``, perspective-project,
    shade with directional lighting, and return depth-sorted screen polygons
    (back-to-front).
    """
    mesh_faces = _build_rigid_rocket_mesh(
        spec,
        throttle=throttle,
        gimbal_pitch=gimbal_pitch,
        gimbal_yaw=gimbal_yaw,
        grounded_failure=grounded_failure,
    )

    light_dir = np.array([-0.38, 0.55, -0.74], dtype=np.float64)
    light_dir /= float(np.linalg.norm(light_dir))
    scx, scy = float(screen_center[0]), float(screen_center[1])
    k_proj = float(focal_length) * float(proj_scale)

    render_queue: List[Tuple[float, List[Tuple[float, float]], Tuple[int, int, int]]] = []
    for pts_body, base_col, shaded, double_sided in mesh_faces:
        pts_cam = [ship_cam_pos + (r_b2c @ p) for p in pts_body]
        if len(pts_cam) < 3:
            continue

        e1 = pts_cam[1] - pts_cam[0]
        e2 = pts_cam[2] - pts_cam[0]
        n_cam = np.cross(e1, e2)
        if not double_sided and float(np.dot(n_cam, pts_cam[0])) >= 0.0:
            continue

        clipped = _clip_polygon_near_plane(pts_cam, near_plane)
        if len(clipped) < 3:
            continue

        if shaded:
            n_len = float(np.linalg.norm(n_cam))
            if n_len > 1.0e-9:
                n_hat = n_cam / n_len
                if double_sided and float(np.dot(n_hat, pts_cam[0])) > 0.0:
                    n_hat = -n_hat
                lum = 0.50 + 0.50 * max(0.0, float(np.dot(n_hat, light_dir)))
            else:
                lum = 0.85
            col = (
                max(0, min(255, int(base_col[0] * lum))),
                max(0, min(255, int(base_col[1] * lum))),
                max(0, min(255, int(base_col[2] * lum))),
            )
        else:
            col = base_col

        avg_z = sum(float(pc[2]) for pc in clipped) / len(clipped)
        poly_px = [
            (scx + (float(pc[0]) / float(pc[2])) * k_proj,
             scy - (float(pc[1]) / float(pc[2])) * k_proj)
            for pc in clipped
        ]
        render_queue.append((avg_z, poly_px, col))

    render_queue.sort(key=lambda item: item[0], reverse=True)
    return render_queue


def draw_vehicle_marker(
    surface,
    screen_pos: Tuple[float, float],
    heading_rad: float,
    spec=None,
    *,
    throttle: float = 0.0,
    meters_to_pixels: float = 1.0,
    camera_zoom: float = 1.0,
    gimbal_pitch: float = 0.0,
    gimbal_yaw: float = 0.0,
    smoke_phase: float = 0.0,
    grounded_failure: bool = False,
    quaternion: Optional[np.ndarray] = None,
    cam_basis: Optional[np.ndarray] = None,
    ship_pos_eci: Optional[np.ndarray] = None,
    cam_pos_eci: Optional[np.ndarray] = None,
    focal_length: Optional[float] = None,
    proj_scale: Optional[float] = None,
    screen_center: Optional[Tuple[float, float]] = None,
    near_plane: float = 0.5,
) -> None:
    """
    Draw the vehicle at *screen_pos* using either:
      * Classic white triangle + flare when ``spec.visual_style == "triangle"``
      * True **single rigid 3-D mesh** when ``spec.visual_style`` is ``"spacex"``
        or ``"nasa"``.
    """
    if not _PYGAME_AVAILABLE or surface is None:
        return

    sx, sy = float(screen_pos[0]), float(screen_pos[1])
    style = getattr(spec, "visual_style", "triangle") if spec is not None else "triangle"
    style = str(style).lower()

    fwd_x = math.cos(heading_rad)
    fwd_y = math.sin(heading_rad)

    if style == "triangle" or spec is None:
        _pygame.draw.polygon(surface, (255, 255, 255), [
            (sx + 8.0 * fwd_x, sy + 8.0 * fwd_y),
            (sx + 8.0 * math.cos(heading_rad + 2.6), sy + 8.0 * math.sin(heading_rad + 2.6)),
            (sx + 8.0 * math.cos(heading_rad - 2.6), sy + 8.0 * math.sin(heading_rad - 2.6)),
        ])
        if grounded_failure:
            _draw_pad_smoke(surface, sx, sy, fwd_x, fwd_y, -6.0, 4.0, smoke_phase)
        elif throttle > 0.0:
            back_ax = heading_rad + math.pi
            ln = 8.0 + float(throttle) * 18.0
            _pygame.draw.polygon(surface, (255, 150, 0), [
                (sx, sy),
                (sx + 8.0 * math.cos(heading_rad + 2.6), sy + 8.0 * math.sin(heading_rad + 2.6)),
                (sx + ln * math.cos(back_ax), sy + ln * math.sin(back_ax)),
                (sx + 8.0 * math.cos(heading_rad - 2.6), sy + 8.0 * math.sin(heading_rad - 2.6)),
            ])
        if abs(gimbal_pitch) > 0.01 or abs(gimbal_yaw) > 0.01:
            cx_x = sx + 25.0 * gimbal_pitch
            cx_y = sy + 25.0 * gimbal_yaw
            _pygame.draw.line(surface, (255, 255, 0), (cx_x - 3, cx_y), (cx_x + 3, cx_y))
            _pygame.draw.line(surface, (255, 255, 0), (cx_x, cx_y - 3), (cx_x, cx_y + 3))
        return

    has_full_3d = (
        quaternion is not None
        and cam_basis is not None
        and ship_pos_eci is not None
        and cam_pos_eci is not None
        and focal_length is not None
        and proj_scale is not None
    )

    if has_full_3d:
        r_b2c = cam_basis.T @ T_body_to_ENU(np.asarray(quaternion, dtype=np.float64))
        ship_cam = cam_basis.T @ (
            np.asarray(ship_pos_eci, dtype=np.float64) - np.asarray(cam_pos_eci, dtype=np.float64)
        )
        z_ship = float(ship_cam[2])
        if z_ship <= near_plane:
            return
        k_proj = float(focal_length) * float(proj_scale)
        total_len_px = (float(spec.length_m) / z_ship) * k_proj
        px_per_m = k_proj / z_ship
        center_xy = screen_center if screen_center is not None else (
            surface.get_width() * 0.5, surface.get_height() * 0.5
        )
        f_len = float(focal_length)
        p_scale = float(proj_scale)
    else:
        px_per_m = max(0.0, float(meters_to_pixels) * float(camera_zoom))
        total_len_px = float(spec.length_m) * px_per_m
        virtual_z = max(float(spec.length_m) * 4.0, 200.0)
        f_len = virtual_z
        p_scale = px_per_m
        ship_cam = np.array([0.0, 0.0, virtual_z], dtype=np.float64)
        center_xy = (sx, sy)
        if quaternion is not None and cam_basis is not None:
            r_b2c = cam_basis.T @ T_body_to_ENU(np.asarray(quaternion, dtype=np.float64))
        else:
            r_b2c = _preview_rotation_b2c(heading_rad)

    if total_len_px < 6.0:
        r_min = max(3.0, min(5.0, total_len_px * 0.7))
        nose_cam = r_b2c @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        nx, ny = float(nose_cam[0]), -float(nose_cam[1])
        nn = math.hypot(nx, ny)
        if nn > 1.0e-6:
            fx, fy = nx / nn, ny / nn
        else:
            fx, fy = fwd_x, fwd_y
        rx, ry = -fy, fx
        _pygame.draw.polygon(surface, (255, 255, 255), [
            (sx + r_min * 1.4 * fx, sy + r_min * 1.4 * fy),
            (sx - r_min * fx + r_min * 0.8 * rx, sy - r_min * fy + r_min * 0.8 * ry),
            (sx - r_min * fx - r_min * 0.8 * rx, sy - r_min * fy - r_min * 0.8 * ry),
        ])
        return

    render_queue = project_rigid_rocket_faces(
        spec,
        r_b2c,
        ship_cam,
        f_len,
        p_scale,
        center_xy,
        throttle=throttle,
        gimbal_pitch=gimbal_pitch,
        gimbal_yaw=gimbal_yaw,
        grounded_failure=grounded_failure,
        near_plane=near_plane,
    )

    for _, poly_px, col in render_queue:
        _pygame.draw.polygon(surface, col, poly_px)

    if grounded_failure:
        nose_cam = r_b2c @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        nf_x, nf_y = float(nose_cam[0]), -float(nose_cam[1])
        nf_n = math.hypot(nf_x, nf_y) or 1.0
        _draw_pad_smoke(
            surface, sx, sy, nf_x / nf_n, nf_y / nf_n,
            -0.5 * total_len_px, max(2.2, float(spec.diameter_m) * 0.5 * px_per_m),
            smoke_phase,
        )