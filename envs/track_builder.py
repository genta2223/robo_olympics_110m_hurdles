"""Track and dynamic L-shaped hurdle builder for Genesis."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import tempfile
from typing import Any, Dict, List, Tuple

import genesis as gs


@dataclass
class TrackArtifacts:
    """Container for entities created on the athletics track."""

    ground: Any
    lane_markings: List[Any] = field(default_factory=list)
    hurdle_entities: List[Any] = field(default_factory=list)
    hurdle_init_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    hurdle_height_m: float = 0.0
    hurdle_width_m: float = 1.4
    finish_line_x: float = 8.0
    adaptive_height_enabled: bool = False
    hurdle_bar_thickness_m: float = 0.03
    hurdle_post_entities: List[Any] = field(default_factory=list)


def _generate_l_hurdle_urdf(
    height_m: float,
    width_m: float,
    mass_kg: float,
) -> Tuple[str, float]:
    """Generate a single-rigid-body L-shaped hurdle URDF that tips forward (+X) on contact.

    Returns:
      (urdf_path, target_rho): path to generated URDF and uniform density (kg/m^3)
      matching `mass_kg` across the 5 box primitives so Genesis can recompute
      geometrically exact inertia without dubious-inertia warnings.
    """
    h = max(float(height_m), 0.03)
    w = max(float(width_m), 0.40)
    m = max(float(mass_kg), 0.15)

    foot_h = min(0.02, h * 0.30)
    foot_w = 0.035
    foot_len = max(0.16, min(0.45, h * 0.65 + 0.12))

    bar_h = min(0.045, h * 0.45)
    bar_d = 0.025

    post_w = 0.025
    post_d = 0.025
    post_h = max(0.005, h - foot_h - bar_h)

    half_y = max(0.05, w * 0.5 - max(foot_w, post_w) * 0.5)
    foot_cx = -foot_len * 0.5
    foot_cz = foot_h * 0.5
    post_cz = foot_h + post_h * 0.5
    bar_cz = h - bar_h * 0.5

    box_specs = [
        ("foot_left", foot_cx, half_y, foot_cz, foot_len, foot_w, foot_h, "0.18 0.20 0.24 1.0"),
        ("foot_right", foot_cx, -half_y, foot_cz, foot_len, foot_w, foot_h, "0.18 0.20 0.24 1.0"),
        ("post_left", 0.0, half_y, post_cz, post_d, post_w, post_h, "0.85 0.87 0.90 1.0"),
        ("post_right", 0.0, -half_y, post_cz, post_d, post_w, post_h, "0.85 0.87 0.90 1.0"),
        ("crossbar", 0.0, 0.0, bar_cz, bar_d, w, bar_h, "0.98 0.98 0.98 1.0"),
    ]

    total_volume = sum(sx * sy * sz for _, _, _, _, sx, sy, sz, _ in box_specs)
    target_rho = m / max(total_volume, 1e-6)

    def _box_xml(name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, rgba: str) -> str:
        return f"""
    <visual name="{name}_vis">
      <origin xyz="{cx:.5f} {cy:.5f} {cz:.5f}" rpy="0 0 0"/>
      <geometry><box size="{sx:.5f} {sy:.5f} {sz:.5f}"/></geometry>
      <material name="{name}_mat"><color rgba="{rgba}"/></material>
    </visual>
    <collision name="{name}_col">
      <origin xyz="{cx:.5f} {cy:.5f} {cz:.5f}" rpy="0 0 0"/>
      <geometry><box size="{sx:.5f} {sy:.5f} {sz:.5f}"/></geometry>
    </collision>"""

    parts = [_box_xml(*spec) for spec in box_specs]

    urdf_xml = f"""<?xml version="1.0"?>
<robot name="l_hurdle">
  <link name="hurdle_base">
    {''.join(parts)}
  </link>
</robot>
"""

    cache_dir = os.path.join(tempfile.gettempdir(), "robo_olympics_hurdles_assets")
    os.makedirs(cache_dir, exist_ok=True)
    fname = f"l_hurdle_h{int(round(h * 1000))}_w{int(round(w * 1000))}_m{int(round(m * 1000))}.urdf"
    urdf_path = os.path.join(cache_dir, fname)
    with open(urdf_path, "w", encoding="utf-8") as f:
        f.write(urdf_xml)
    return urdf_path, target_rho


def _adaptive_bar_color(bar_top_z: float) -> Tuple[float, float, float, float]:
    """Color-code adaptive hurdle bar by height band: Red (<=0.14m), Yellow (0.14-0.26m), Blue/Cyan (>=0.26m)."""
    if bar_top_z <= 0.14:
        return (0.90, 0.20, 0.18, 1.0)  # Red (Jump band)
    if bar_top_z < 0.26:
        return (0.96, 0.80, 0.12, 1.0)  # Yellow (Mid cheat-emergence band)
    return (0.12, 0.72, 0.95, 1.0)  # Cyan/Blue (Limbo band)


def build_track(
    scene: gs.Scene,
    track_cfg: Dict[str, Any],
    adaptive_height_cfg: Dict[str, Any] | None = None,
) -> TrackArtifacts:
    """Populate a Genesis scene with a red tartan track, white lane lines, and dynamic hurdles."""
    length_m = float(track_cfg.get("length_m", 10.0))
    finish_line_x = float(track_cfg.get("finish_line_x", length_m - 2.0))
    lane_width = float(track_cfg.get("lane_width_m", 1.8))
    hurdle_positions = list(track_cfg.get("hurdle_positions", []))
    hurdle_height = float(track_cfg.get("hurdle_height_m", 0.05))
    hurdle_width = float(track_cfg.get("hurdle_width_m", 1.4))
    hurdle_mass = float(track_cfg.get("hurdle_mass_kg", 0.5))

    # Red tartan athletics track surface
    tartan_surface = gs.surfaces.Default(
        color=(0.68, 0.21, 0.15, 1.0),
        roughness=0.85,
    )
    ground = scene.add_entity(
        morph=gs.morphs.Plane(),
        surface=tartan_surface,
    )

    white_paint = gs.surfaces.Default(
        color=(0.96, 0.96, 0.96, 1.0),
        roughness=0.6,
    )
    finish_paint = gs.surfaces.Default(
        color=(0.98, 0.85, 0.15, 1.0),
        roughness=0.5,
    )

    lane_markings: List[Any] = []
    line_len = length_m + 4.0
    line_cx = length_m * 0.5
    line_thickness = 0.05
    line_z = 0.002
    half_lane = lane_width * 0.5

    # Left & right white lane boundary lines (non-colliding visual strips)
    for sign in (-1.0, 1.0):
        lane_markings.append(
            scene.add_entity(
                morph=gs.morphs.Box(
                    size=(line_len, line_thickness, 0.004),
                    pos=(line_cx, sign * half_lane, line_z),
                    fixed=True,
                    collision=False,
                ),
                surface=white_paint,
            )
        )

    # Start line (x = 0.0) and Finish line (x = finish_line_x)
    lane_markings.append(
        scene.add_entity(
            morph=gs.morphs.Box(
                size=(0.08, lane_width, 0.004),
                pos=(0.0, 0.0, line_z),
                fixed=True,
                collision=False,
            ),
            surface=white_paint,
        )
    )
    lane_markings.append(
        scene.add_entity(
            morph=gs.morphs.Box(
                size=(0.12, lane_width, 0.004),
                pos=(finish_line_x, 0.0, line_z),
                fixed=True,
                collision=False,
            ),
            surface=finish_paint,
        )
    )

    # Dynamic L-shaped hurdles (Stage 2C) OR Adaptive-height hollow gates (Stage 3A)
    hurdle_entities: List[Any] = []
    hurdle_post_entities: List[Any] = []
    hurdle_init_positions: List[Tuple[float, float, float]] = []

    ah_cfg = adaptive_height_cfg or {}
    ah_enabled = bool(ah_cfg.get("enabled", False))
    bar_thickness = float(ah_cfg.get("bar_thickness_m", 0.03))

    if ah_enabled and hurdle_positions:
        # Stage 3A: Side posts placed at lane edges (hollow underneath for limbo), plus height-adjustable crossbar
        post_w = 0.035
        post_d = 0.035
        post_h = float(ah_cfg.get("post_height_m", 0.44))
        post_y = max(0.30, hurdle_width * 0.5)
        post_surface = gs.surfaces.Default(color=(0.82, 0.84, 0.88, 1.0), roughness=0.5)
        init_heights = list(ah_cfg.get("init_bar_heights_m", []))
        bar_d = 0.025

        for idx, x_pos in enumerate(hurdle_positions):
            hx = float(x_pos)
            bar_top = float(init_heights[idx]) if idx < len(init_heights) else float(hurdle_height or 0.10)
            bar_cz = max(bar_thickness * 0.5, bar_top - 0.5 * bar_thickness)
            # Left and right side posts at y = +/- (hurdle_width / 2)
            for sign in (-1.0, 1.0):
                post_ent = scene.add_entity(
                    morph=gs.morphs.Box(
                        size=(post_d, post_w, post_h),
                        pos=(hx, sign * post_y, post_h * 0.5),
                        fixed=True,
                        collision=True,
                    ),
                    surface=post_surface,
                )
                hurdle_post_entities.append(post_ent)

            bar_surface = gs.surfaces.Default(color=_adaptive_bar_color(bar_top), roughness=0.4)
            bar_init_pos = (hx, 0.0, bar_cz)
            bar_ent = scene.add_entity(
                morph=gs.morphs.Box(
                    size=(bar_d, hurdle_width, bar_thickness),
                    pos=bar_init_pos,
                    fixed=True,
                    collision=True,
                ),
                surface=bar_surface,
            )
            hurdle_entities.append(bar_ent)
            hurdle_init_positions.append(bar_init_pos)

    elif hurdle_positions and hurdle_height > 0.0:
        urdf_path, target_rho = _generate_l_hurdle_urdf(
            height_m=hurdle_height,
            width_m=hurdle_width,
            mass_kg=hurdle_mass,
        )
        hurdle_material = gs.materials.Rigid(rho=target_rho)
        for x_pos in hurdle_positions:
            init_pos = (float(x_pos), 0.0, 0.002)
            entity = scene.add_entity(
                morph=gs.morphs.URDF(
                    file=urdf_path,
                    pos=init_pos,
                    fixed=False,
                    recompute_inertia=True,
                ),
                material=hurdle_material,
            )
            hurdle_entities.append(entity)
            hurdle_init_positions.append(init_pos)

    return TrackArtifacts(
        ground=ground,
        lane_markings=lane_markings,
        hurdle_entities=hurdle_entities,
        hurdle_init_positions=hurdle_init_positions,
        hurdle_height_m=hurdle_height if hurdle_entities else 0.0,
        hurdle_width_m=hurdle_width,
        finish_line_x=finish_line_x,
        adaptive_height_enabled=ah_enabled,
        hurdle_bar_thickness_m=bar_thickness,
        hurdle_post_entities=hurdle_post_entities,
    )
