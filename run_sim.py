import argparse
from collections import deque
import math
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Deque, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MuJoCo simulation for structure inspection.")
    parser.add_argument("--xml", default="main.xml", help="Path to main MuJoCo xml.")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Simulation time in seconds. 0 means run until viewer is closed.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Run as fast as possible instead of real-time.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate xml files by running write_xml.py before launch.",
    )
    parser.add_argument(
        "--circle-radius",
        type=float,
        default=0.08,
        help="Circle radius (meters) for drone motion in the vertical plane.",
    )
    parser.add_argument(
        "--circle-frequency",
        type=float,
        default=0.12,
        help="Circle frequency (Hz) for drone motion.",
    )
    parser.add_argument(
        "--no-circle-motion",
        action="store_true",
        help="Disable circular motion of the drones.",
    )
    return parser.parse_args()


def maybe_regenerate(base_dir: Path, enabled: bool) -> None:
    if not enabled:
        return
    generator = base_dir / "write_xml.py"
    if not generator.exists():
        raise FileNotFoundError(f"Generator not found: {generator}")
    subprocess.run([sys.executable, str(generator)], check=True, cwd=str(base_dir))


def infer_rope_info_from_xml(xml_path: Path) -> Tuple[float, int]:
    """Return (capsule_length, capsule_count) inferred from rope geoms in xml."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lengths = []

    for geom in root.findall(".//geom"):
        name = geom.get("name", "")
        if not name.startswith("rope_geom_"):
            continue
        fromto = geom.get("fromto")
        if not fromto:
            continue
        vals = [float(v) for v in fromto.split()]
        if len(vals) != 6:
            continue
        dx = vals[3] - vals[0]
        dy = vals[4] - vals[1]
        dz = vals[5] - vals[2]
        lengths.append(math.sqrt(dx * dx + dy * dy + dz * dz))

    if not lengths:
        raise ValueError("Could not infer rope info from xml.")
    return float(lengths[0]), len(lengths)


def _mocap_and_body_id(model, body_name: str) -> Tuple[int, int]:
    import mujoco

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body not found: {body_name}")
    mocap_id = model.body_mocapid[body_id]
    if mocap_id < 0:
        raise ValueError(f"Body is not mocap-enabled: {body_name}")
    return int(mocap_id), int(body_id)


def _discover_drone_indices(model, mujoco) -> List[int]:
    indices = []
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if not name:
            continue
        m = re.fullmatch(r"drone_(\d+)", name)
        if m:
            indices.append(int(m.group(1)))
    if not indices:
        raise ValueError("No drone_i bodies found in model.")
    return sorted(indices)


def _drive_circle_motion(
    data,
    mocap_ids: List[int],
    centers,
    t: float,
    radius: float,
    frequency: float,
) -> None:
    omega_t = 2.0 * math.pi * frequency * t

    n = len(mocap_ids)
    for i, mocap_id in enumerate(mocap_ids):
        center = centers[i]
        phase = 0.0 if n <= 1 else (math.pi * i / (n - 1))
        data.mocap_pos[mocap_id] = [
            center[0] + radius * math.cos(omega_t + phase),
            center[1],
            center[2] + radius * math.sin(omega_t + phase),
        ]
        data.mocap_quat[mocap_id] = [1.0, 0.0, 0.0, 0.0]


def _enforce_adjacent_hook_distance_limits(
    data,
    mocap_ids: List[int],
    hook_offsets,
    max_adjacent_hook_distance: float,
) -> None:
    # A few passes reduce residual violations for chains longer than two drones.
    for _ in range(3):
        for i in range(len(mocap_ids) - 1):
            left_id = mocap_ids[i]
            right_id = mocap_ids[i + 1]
            left_hook = data.mocap_pos[left_id] + hook_offsets[i]
            right_hook = data.mocap_pos[right_id] + hook_offsets[i + 1]
            d = right_hook - left_hook
            dist = float(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])))
            if dist <= max_adjacent_hook_distance or dist <= 1e-9:
                continue

            scale = max_adjacent_hook_distance / dist
            mid = 0.5 * (left_hook + right_hook)
            half_vec = 0.5 * d * scale
            left_hook_new = mid - half_vec
            right_hook_new = mid + half_vec
            data.mocap_pos[left_id] = left_hook_new - hook_offsets[i]
            data.mocap_pos[right_id] = right_hook_new - hook_offsets[i + 1]


def _trail_color(index: int) -> Tuple[float, float, float]:
    palette = [
        (0.72, 0.86, 1.00),
        (1.00, 0.84, 0.68),
        (0.78, 1.00, 0.82),
        (0.98, 0.76, 0.94),
        (0.95, 0.95, 0.78),
    ]
    return palette[index % len(palette)]


def _update_trails(
    trails: List[Deque[Tuple[float, object]]],
    sim_t: float,
    mocap_positions,
    trail_seconds: float,
    sample_dt: float,
) -> None:
    cutoff = sim_t - trail_seconds
    for i, pos in enumerate(mocap_positions):
        trail = trails[i]
        if (not trail) or (sim_t - trail[-1][0] >= sample_dt):
            trail.append((sim_t, pos.copy()))
        while trail and trail[0][0] < cutoff:
            trail.popleft()


def _set_geom_label(geom, text: str) -> None:
    try:
        geom.label = text
    except Exception:
        try:
            geom.label = text.encode("utf-8")
        except Exception:
            pass


def _render_trails(
    viewer,
    mujoco,
    trails,
    sim_t: float,
    trail_seconds: float,
    reserve_geoms: int = 0,
) -> None:
    scn = viewer.user_scn
    max_geoms = int(getattr(scn, "maxgeom", len(scn.geoms)))
    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    for drone_i, trail in enumerate(trails):
        if len(trail) < 2:
            continue
        r, g, b = _trail_color(drone_i)
        points = list(trail)
        for j in range(1, len(points)):
            if scn.ngeom >= max_geoms - reserve_geoms - 1:
                return
            _, p0 = points[j - 1]
            t1, p1 = points[j]
            age = sim_t - t1
            life = max(0.0, 1.0 - age / trail_seconds)
            if life <= 0.0:
                continue

            p0_arr = np.array([[float(p0[0])], [float(p0[1])], [float(p0[2])]], dtype=np.float64)
            p1_arr = np.array([[float(p1[0])], [float(p1[1])], [float(p1[2])]], dtype=np.float64)

            # Outer mist layer: thicker and softer.
            outer_width = 0.013 * (0.45 + 0.55 * life)
            outer_alpha = 0.18 * (life ** 1.35)
            outer_geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                outer_geom,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[outer_width, 0.0, 0.0],
                pos=[0.0, 0.0, 0.0],
                mat=identity,
                rgba=[r, g, b, outer_alpha],
            )
            mujoco.mjv_connector(
                outer_geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                outer_width,
                from_=p0_arr,
                to=p1_arr,
            )
            scn.ngeom += 1

            # Inner filament layer: thin and brighter, keeps trajectory readable.
            inner_width = 0.0055 * (0.55 + 0.45 * life)
            inner_alpha = 0.42 * (life ** 1.05)
            core_color = [min(1.0, 0.4 + 0.6 * r), min(1.0, 0.4 + 0.6 * g), min(1.0, 0.4 + 0.6 * b)]
            inner_geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                inner_geom,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[inner_width, 0.0, 0.0],
                pos=[0.0, 0.0, 0.0],
                mat=identity,
                rgba=[core_color[0], core_color[1], core_color[2], inner_alpha],
            )
            mujoco.mjv_connector(
                inner_geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                inner_width,
                from_=p0_arr,
                to=p1_arr,
            )
            scn.ngeom += 1


def _render_drone_labels(viewer, mujoco, mocap_positions, drone_labels: List[str]) -> None:
    scn = viewer.user_scn
    max_geoms = int(getattr(scn, "maxgeom", len(scn.geoms)))
    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    for i, pos in enumerate(mocap_positions):
        if scn.ngeom >= max_geoms:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.0001, 0.0, 0.0],
            pos=[float(pos[0]), float(pos[1]), float(pos[2] + 0.15)],
            mat=identity,
            rgba=[1.0, 1.0, 1.0, 0.0],
        )
        _set_geom_label(geom, drone_labels[i])
        scn.ngeom += 1


def run_viewer(
    xml_path: Path,
    duration: float,
    realtime: bool,
    circle_motion: bool,
    circle_radius: float,
    circle_frequency: float,
    capsule_length: float,
    capsule_count: int,
) -> None:
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("MuJoCo Python package not found.")
        print("Install with: pip install mujoco")
        raise

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    drone_indices = _discover_drone_indices(model, mujoco)
    if len(drone_indices) < 2:
        raise ValueError("Need at least two drones for adjacent constraints.")

    mocap_ids: List[int] = []
    drone_labels: List[str] = []
    centers = []
    hook_offsets = []
    for drone_idx in drone_indices:
        mocap_id, body_id = _mocap_and_body_id(model, f"drone_{drone_idx}")
        mocap_ids.append(mocap_id)
        drone_labels.append(f"D{drone_idx}")
        centers.append(model.body_pos[body_id].copy())
        data.mocap_pos[mocap_id] = centers[-1]

        hook_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"drone_hook_{drone_idx}")
        if hook_site_id < 0:
            raise ValueError(f"Hook site not found: drone_hook_{drone_idx}")
        hook_offsets.append(model.site_pos[hook_site_id].copy())

    links_between_drones = len(drone_indices) - 1
    if capsule_count % links_between_drones != 0:
        raise ValueError("Capsule count is not divisible by adjacent drone links.")
    capsules_per_link = capsule_count // links_between_drones
    max_adjacent_hook_distance = capsules_per_link * capsule_length * 0.995
    trail_seconds = 5.0
    trail_sample_dt = max(model.opt.timestep, 0.02)
    trails: List[Deque[Tuple[float, object]]] = [deque() for _ in mocap_ids]

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.5]
        viewer.cam.distance = 12.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 90

        start_wall = time.time()
        while viewer.is_running():
            step_start = time.time()
            if circle_motion:
                sim_elapsed = time.time() - start_wall
                _drive_circle_motion(
                    data,
                    mocap_ids,
                    centers,
                    sim_elapsed,
                    radius=circle_radius,
                    frequency=circle_frequency,
                )
            _enforce_adjacent_hook_distance_limits(
                data,
                mocap_ids,
                hook_offsets,
                max_adjacent_hook_distance=max_adjacent_hook_distance,
            )
            sim_elapsed = time.time() - start_wall
            mocap_positions = [data.mocap_pos[mocap_id] for mocap_id in mocap_ids]
            _update_trails(
                trails,
                sim_elapsed,
                mocap_positions,
                trail_seconds=trail_seconds,
                sample_dt=trail_sample_dt,
            )
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                _render_trails(
                    viewer,
                    mujoco,
                    trails,
                    sim_elapsed,
                    trail_seconds,
                    reserve_geoms=len(drone_labels),
                )
                _render_drone_labels(viewer, mujoco, mocap_positions, drone_labels)
            mujoco.mj_step(model, data)
            viewer.sync()

            if duration > 0 and (time.time() - start_wall) >= duration:
                break

            if realtime:
                remaining = model.opt.timestep - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    xml_path = (base_dir / args.xml).resolve()

    maybe_regenerate(base_dir, args.regenerate)

    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}. Run: python write_xml.py")

    capsule_length, capsule_count = infer_rope_info_from_xml(xml_path)

    run_viewer(
        xml_path,
        args.duration,
        realtime=not args.no_realtime,
        circle_motion=not args.no_circle_motion,
        circle_radius=args.circle_radius,
        circle_frequency=args.circle_frequency,
        capsule_length=capsule_length,
        capsule_count=capsule_count,
    )


if __name__ == "__main__":
    main()
