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
    finish_line_x: float = 8.0


def _generate_l_hurdle_urdf(
    height_m: float,
    width_m: float,
    mass_kg: float,
) -> str:
    """Generate a single-rigid-body L-shaped hurdle URDF that tips forward (+X) on contact.

    Geometry convention (runner approaches from -X toward +X):
      - Two horizontal base feet lie along [-foot_len, 0] on the ground (facing oncoming runner).
      - Two vertical uprights stand at x = 0, y = +/- (width/2 - post_w/2).
      - Top crossbar spans y in [-width/2, +width/2] at x = 0, z = height - bar_h/2.
    Because the feet extend toward -X and the uprights sit at the front edge x = 0,
    any forward (+X) impact on the crossbar creates a tipping moment around x = 0
    and cleanly knocks the hurdle forward.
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

    # Center of mass slightly behind x = 0 for upright static stability,
    # while still tipping forward easily under leg contact.
    com_x = -0.28 * foot_len
    com_z = 0.32 * h

    # Approximate rigid-body inertia tensor (positive definite)
    ixx = m * (w * w + h * h) / 12.0 + 1e-4
    iyy = m * (foot_len * foot_len + h * h) / 12.0 + 1e-4
    izz = m * (foot_len * foot_len + w * w) / 12.0 + 1e-4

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

    parts = [
        _box_xml("foot_left", foot_cx, half_y, foot_cz, foot_len, foot_w, foot_h, "0.18 0.20 0.24 1.0"),
        _box_xml("foot_right", foot_cx, -half_y, foot_cz, foot_len, foot_w, foot_h, "0.18 0.20 0.24 1.0"),
        _box_xml("post_left", 0.0, half_y, post_cz, post_d, post_w, post_h, "0.85 0.87 0.90 1.0"),
        _box_xml("post_right", 0.0, -half_y, post_cz, post_d, post_w, post_h, "0.85 0.87 0.90 1.0"),
        _box_xml("crossbar", 0.0, 0.0, bar_cz, bar_d, w, bar_h, "0.98 0.98 0.98 1.0"),
    ]

    urdf_xml = f"""<?xml version="1.0"?>
<robot name="l_hurdle">
  <link name="hurdle_base">
    <inertial>
      <origin xyz="{com_x:.5f} 0.0 {com_z:.5f}" rpy="0 0 0"/>
      <mass value="{m:.5f}"/>
      <inertia ixx="{ixx:.6f}" ixy="0.0" ixz="0.0" iyy="{iyy:.6f}" iyz="0.0" izz="{izz:.6f}"/>
    </inertial>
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
    return urdf_path


def build_track(scene: gs.Scene, track_cfg: Dict[str, Any]) -> TrackArtifacts:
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

    # Dynamic L-shaped hurdles
    hurdle_entities: List[Any] = []
    hurdle_init_positions: List[Tuple[float, float, float]] = []

    if hurdle_positions and hurdle_height > 0.0:
        urdf_path = _generate_l_hurdle_urdf(
            height_m=hurdle_height,
            width_m=hurdle_width,
            mass_kg=hurdle_mass,
        )
        for x_pos in hurdle_positions:
            init_pos = (float(x_pos), 0.0, 0.002)
            entity = scene.add_entity(
                morph=gs.morphs.URDF(
                    file=urdf_path,
                    pos=init_pos,
                    fixed=False,
                ),
            )
            hurdle_entities.append(entity)
            hurdle_init_positions.append(init_pos)

    return TrackArtifacts(
        ground=ground,
        lane_markings=lane_markings,
        hurdle_entities=hurdle_entities,
        hurdle_init_positions=hurdle_init_positions,
        hurdle_height_m=hurdle_height if hurdle_entities else 0.0,
        finish_line_x=finish_line_x,
    )
