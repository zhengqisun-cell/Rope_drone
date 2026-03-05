from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - runtime guard for missing deps
    np = None  # type: ignore[assignment]


@dataclass
class DroneHandle:
    index: int
    body_id: int
    mocap_id: int
    hook_offset: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="State-machine controller: wrap rope around environment cylinder."
    )
    parser.add_argument("--xml", default="main.xml", help="Path to MuJoCo main XML.")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate XML files by running write_xml.py before launch.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Simulation duration in seconds. 0 means run until viewer closes.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Run as fast as possible instead of real-time.",
    )
    parser.add_argument(
        "--pair-align-sec",
        type=float,
        default=3.5,
        help="Seconds for D1 to move toward the farthest near-cylinder point from D0.",
    )
    parser.add_argument(
        "--pair-wrap-turns",
        type=float,
        default=6.0,
        help="Target number of D1 circular turns around the cylinder center (each full turn is one phase).",
    )
    parser.add_argument(
        "--pair-turns-per-sec",
        type=float,
        default=0.12,
        help="D1 angular speed in turns/second during circular motion.",
    )
    parser.add_argument(
        "--pair-settle-sec",
        type=float,
        default=1.2,
        help="Settle time after one pair is confirmed wrapped.",
    )
    parser.add_argument(
        "--work-gap",
        type=float,
        default=0.08,
        help="Radial gap from cylinder surface for D1 target/orbit radius.",
    )
    parser.add_argument(
        "--runner-lead-angle",
        type=float,
        default=0.95,
        help="Initial angular lead (radians) between anchor and runner.",
    )
    parser.add_argument(
        "--z-wave",
        type=float,
        default=0.05,
        help="Runner vertical oscillation amplitude while wrapping.",
    )
    parser.add_argument(
        "--min-contact-confirm",
        type=int,
        default=2,
        help="Minimum rope-cylinder contact count to confirm a pair wrap.",
    )
    parser.add_argument(
        "--metrics-interval",
        type=float,
        default=1.0,
        help="Seconds between wrap metric prints.",
    )
    parser.add_argument(
        "--min-distance-ratio",
        type=float,
        default=0.0,
        help="Minimum adjacent hook distance ratio relative to max limit (0~1). Set 0 to disable.",
    )
    parser.add_argument(
        "--mocap-max-speed",
        type=float,
        default=0.35,
        help="Maximum mocap target speed in m/s to reduce impulse spikes.",
    )
    parser.add_argument(
        "--dock-max-speed",
        type=float,
        default=0.12,
        help="Maximum mocap speed used in dock/done stages to avoid end-rope snap oscillation.",
    )
    parser.add_argument(
        "--d0-pull-ratio-threshold",
        type=float,
        default=0.92,
        help="Unlock D0 when D0-D1 hook distance ratio (to max limit) exceeds this threshold; relock when below it.",
    )
    parser.add_argument(
        "--d0-follow-gain",
        type=float,
        default=0.18,
        help="Weak tangential follow gain for D0 during D1 orbit (0 disables, typical 0.1~0.35).",
    )
    parser.add_argument(
        "--turn-pause-sec",
        type=float,
        default=0.30,
        help="Pause duration after each full D1 turn to relax rope tension.",
    )
    parser.add_argument(
        "--wrap-sliding-friction",
        type=float,
        default=1.2,
        help="Sliding friction used for rope/cylinder during orbit+dock phases.",
    )
    parser.add_argument(
        "--free-sliding-friction",
        type=float,
        default=0.04,
        help="Sliding friction used after final lock (cylinder released).",
    )
    return parser.parse_args()


def maybe_regenerate(base_dir: Path, enabled: bool) -> None:
    if not enabled:
        return
    generator = WORKSPACE_DIR / "write_xml.py"
    if not generator.exists():
        raise FileNotFoundError(f"Generator not found: {generator}")
    subprocess.run([sys.executable, str(generator)], check=True, cwd=str(WORKSPACE_DIR))


def infer_rope_info_from_xml(xml_path: Path) -> Tuple[float, int]:
    """Return (capsule_length, capsule_count) inferred from rope geoms in XML."""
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
        raise ValueError("Could not infer rope info from XML.")
    return float(lengths[0]), len(lengths)


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def discover_drone_handles(model, mujoco) -> List[DroneHandle]:
    drone_indices = []
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if not name:
            continue
        m = re.fullmatch(r"drone_(\d+)", name)
        if m:
            drone_indices.append(int(m.group(1)))

    if not drone_indices:
        raise ValueError("No bodies named drone_i found.")
    drone_indices = sorted(drone_indices)

    handles = []
    for idx in drone_indices:
        body_name = f"drone_{idx}"
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        mocap_id = int(model.body_mocapid[body_id])
        if mocap_id < 0:
            raise ValueError(f"{body_name} is not mocap-enabled.")
        site_name = f"drone_hook_{idx}"
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id < 0:
            raise ValueError(f"Hook site not found: {site_name}")
        handles.append(
            DroneHandle(
                index=idx,
                body_id=int(body_id),
                mocap_id=mocap_id,
                hook_offset=model.site_pos[site_id].copy(),
            )
        )

    return handles


def find_cylinder(model, data, mujoco, geom_name: str = "env_cylinder") -> Tuple[int, np.ndarray, float]:
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom_id < 0:
        raise ValueError(f"Cylinder geom not found: {geom_name}")
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64).copy()
    radius = float(model.geom_size[geom_id][0])
    return int(geom_id), center, radius


def find_body_freejoint_addrs(model, mujoco, body_id: int) -> Tuple[int, int]:
    if body_id < 0:
        return -1, -1
    jnt_num = int(model.body_jntnum[body_id])
    if jnt_num <= 0:
        return -1, -1
    jnt_adr = int(model.body_jntadr[body_id])
    if int(model.jnt_type[jnt_adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
        return -1, -1
    return int(model.jnt_qposadr[jnt_adr]), int(model.jnt_dofadr[jnt_adr])


def gather_rope_ids(model, mujoco) -> Tuple[List[int], List[int]]:
    rope_body_ids = []
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if name and re.fullmatch(r"rope_(\d+)", name):
            rope_body_ids.append(int(body_id))
    rope_body_ids.sort(key=lambda bid: int(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid).split("_")[1]))

    rope_geom_ids = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name and re.fullmatch(r"rope_geom_(\d+)", name):
            rope_geom_ids.append(int(geom_id))
    rope_geom_ids.sort(key=lambda gid: int(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid).split("_")[2]))

    if not rope_body_ids or not rope_geom_ids:
        raise ValueError("Could not find rope bodies/geoms.")
    return rope_body_ids, rope_geom_ids


def gather_optional_geom_ids(model, mujoco, names: List[str]) -> List[int]:
    ids: List[int] = []
    for name in names:
        gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        if gid >= 0:
            ids.append(gid)
    return ids


def set_sliding_friction(model, geom_ids: List[int], sliding: float) -> None:
    s = max(0.0, float(sliding))
    for gid in geom_ids:
        model.geom_friction[gid][0] = s


def gather_drone_anchor_tendon_ids(model, mujoco, handles: List[DroneHandle]) -> List[int]:
    tendon_ids: List[int] = []
    for h in handles:
        tendon_name = f"drone_anchor_{h.index}"
        tendon_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, tendon_name))
        tendon_ids.append(tendon_id)
    return tendon_ids


def get_drone_anchor_tensions(model, data, tendon_ids: List[int]) -> List[float]:
    tensions: List[float] = []
    has_ten_force = hasattr(data, "ten_force")
    has_ten_length = hasattr(data, "ten_length")
    has_tendon_stiffness = hasattr(model, "tendon_stiffness")
    for tid in tendon_ids:
        if tid < 0:
            tensions.append(float("nan"))
            continue
        tension = float("nan")
        if has_ten_force:
            try:
                tension = abs(float(data.ten_force[tid]))
            except Exception:
                tension = float("nan")

        if (not math.isfinite(tension)) and has_ten_length and has_tendon_stiffness:
            try:
                # Fallback for older bindings: spring-like estimate from tendon length.
                tension = abs(float(model.tendon_stiffness[tid]) * float(data.ten_length[tid]))
            except Exception:
                tension = float("nan")

        tensions.append(tension)
    return tensions


def enforce_adjacent_distance_band(
    data,
    handles: List[DroneHandle],
    min_adjacent_hook_distance: float,
    max_adjacent_hook_distance: float,
    freeze_first: bool = False,
    passes: int = 6,
) -> None:
    for _ in range(passes):
        for i in range(len(handles) - 1):
            left = handles[i]
            right = handles[i + 1]
            left_pos = np.array(data.mocap_pos[left.mocap_id], dtype=np.float64)
            right_pos = np.array(data.mocap_pos[right.mocap_id], dtype=np.float64)
            left_hook = left_pos + left.hook_offset
            right_hook = right_pos + right.hook_offset
            d = right_hook - left_hook
            dist = float(np.linalg.norm(d))
            if dist <= 1e-9:
                d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                dist = 1.0

            if dist > max_adjacent_hook_distance:
                scale = max_adjacent_hook_distance / dist
            elif min_adjacent_hook_distance > 0.0 and dist < min_adjacent_hook_distance:
                scale = min_adjacent_hook_distance / dist
            else:
                continue

            mid = 0.5 * (left_hook + right_hook)
            half_vec = 0.5 * d * scale
            if freeze_first and i == 0:
                # Keep D0 fixed during orbit; only adjust D1 to satisfy distance band.
                right_hook_new = left_hook + d * scale
                data.mocap_pos[right.mocap_id] = right_hook_new - right.hook_offset
            else:
                left_hook_new = mid - half_vec
                right_hook_new = mid + half_vec
                data.mocap_pos[left.mocap_id] = left_hook_new - left.hook_offset
                data.mocap_pos[right.mocap_id] = right_hook_new - right.hook_offset


def set_mocap_targets(
    data,
    handles: List[DroneHandle],
    targets: np.ndarray,
    dt: float,
    max_speed: float,
    cylinder_center: np.ndarray,
    cylinder_radius: float,
    cylinder_half_len: float,
    drone_clearance: float,
) -> None:
    def clamp_outside_cylinder(pos: np.ndarray) -> np.ndarray:
        out = np.array(pos, dtype=np.float64)
        in_height = abs(float(out[2]) - float(cylinder_center[2])) <= (cylinder_half_len + drone_clearance)
        if not in_height:
            return out
        dx = float(out[0]) - float(cylinder_center[0])
        dy = float(out[1]) - float(cylinder_center[1])
        rr = dx * dx + dy * dy
        min_r = cylinder_radius + drone_clearance
        min_r2 = min_r * min_r
        if rr >= min_r2:
            return out
        if rr < 1e-12:
            dx, dy, rr = 1.0, 0.0, 1.0
        r = math.sqrt(rr)
        out[0] = float(cylinder_center[0]) + dx * (min_r / r)
        out[1] = float(cylinder_center[1]) + dy * (min_r / r)
        return out

    max_step = max(1e-5, dt * max(0.01, max_speed))
    for i, handle in enumerate(handles):
        current = np.array(data.mocap_pos[handle.mocap_id], dtype=np.float64)
        current = clamp_outside_cylinder(current)
        desired = np.array(targets[i], dtype=np.float64)
        desired = clamp_outside_cylinder(desired)
        delta = desired - current
        dist = float(np.linalg.norm(delta))
        if dist > max_step:
            desired = current + delta * (max_step / dist)
        desired = clamp_outside_cylinder(desired)
        data.mocap_pos[handle.mocap_id] = desired
        data.mocap_quat[handle.mocap_id] = [1.0, 0.0, 0.0, 0.0]


def enforce_outside_cylinder(
    data,
    handles: List[DroneHandle],
    cylinder_center: np.ndarray,
    cylinder_radius: float,
    cylinder_half_len: float,
    drone_clearance: float,
) -> None:
    min_r = cylinder_radius + drone_clearance
    min_r2 = min_r * min_r
    for handle in handles:
        p = np.array(data.mocap_pos[handle.mocap_id], dtype=np.float64)
        in_height = abs(float(p[2]) - float(cylinder_center[2])) <= (cylinder_half_len + drone_clearance)
        if not in_height:
            continue
        dx = float(p[0]) - float(cylinder_center[0])
        dy = float(p[1]) - float(cylinder_center[1])
        rr = dx * dx + dy * dy
        if rr >= min_r2:
            continue
        if rr < 1e-12:
            dx, dy, rr = 1.0, 0.0, 1.0
        r = math.sqrt(rr)
        p[0] = float(cylinder_center[0]) + dx * (min_r / r)
        p[1] = float(cylinder_center[1]) + dy * (min_r / r)
        data.mocap_pos[handle.mocap_id] = p


def _wrap_angle_diff(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class PairRelayWrapPlanner:
    """Two-drone policy:
    D1 moves to the farthest near-cylinder point from D0, then circles 6 turns.
    D0 first moves to radius=5*cylinder_radius from center, then stays fixed.
    """

    def __init__(
        self,
        initial_positions: np.ndarray,
        cylinder_center: np.ndarray,
        cylinder_radius: float,
        pair_align_sec: float,
        pair_wrap_turns: float,
        pair_turns_per_sec: float,
        pair_settle_sec: float,
        work_gap: float,
        runner_lead_angle: float,
        z_wave: float,
        min_contact_confirm: int,
        d0_follow_gain: float,
        turn_pause_sec: float,
        dock_target_distance: float,
    ) -> None:
        self.initial = initial_positions.copy()
        self.targets = initial_positions.copy()
        self.center = cylinder_center.copy()
        self.cylinder_radius = float(cylinder_radius)
        self.n = initial_positions.shape[0]
        self.work_radius = self.cylinder_radius + max(0.03, work_gap)
        self.pair_align_sec = max(0.4, pair_align_sec)
        self.total_orbit_turns = max(1, int(round(pair_wrap_turns)))
        self.pair_wrap_turns = float(self.total_orbit_turns)
        self.pair_turns_per_sec = max(0.02, pair_turns_per_sec)
        self.pair_settle_sec = max(0.05, pair_settle_sec)
        self.turn_pause_sec = max(0.0, turn_pause_sec)
        self.z_wave = z_wave
        self.min_contact_confirm = max(0, min_contact_confirm)  # kept for compatibility
        self.d0_follow_gain = max(0.0, min(1.0, d0_follow_gain))
        self.dock_target_distance = max(0.0, dock_target_distance)

        self.locked_positions = initial_positions.copy()
        self.current_pair = 0
        self.phase = "align_d1"
        self.phase_start_t = 0.0
        self.phase_ann = "align_d1_to_farthest_point"
        self.is_done = False
        self.dock_done_threshold = max(0.01, 0.2 * self.dock_target_distance)

        self.orbit_start_angle = 0.0
        self.d0_orbit_start_angle = 0.0
        self.d0_orbit_radius = 0.0
        self.d0_orbit_z = float(self.initial[0][2])
        self.wrap_prev_actual_angle = 0.0
        self.wrap_actual_turns = 0.0
        self.d0_align_start = self.initial[0].copy()
        self.d0_target = self._d0_five_radius_target(self.d0_align_start)
        self.d0_fixed = self.d0_target.copy()
        self.d1_align_start = self.initial[1].copy() if self.n > 1 else self.initial[0].copy()
        self.d1_align_target = self.d1_align_start.copy()
        self.d1_final = self.d1_align_start.copy()
        self.dock_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.dock_target = self.initial[0].copy()

        if self.n >= 2:
            self.d1_align_target = self._farthest_point_from_d0(self.d0_fixed)

    def _farthest_point_from_d0(self, d0_pos: np.ndarray) -> np.ndarray:
        cx, cy, cz = self.center
        vx = float(d0_pos[0]) - float(cx)
        vy = float(d0_pos[1]) - float(cy)
        n2 = vx * vx + vy * vy
        if n2 < 1e-10:
            vx, vy, n2 = 1.0, 0.0, 1.0
        invn = 1.0 / math.sqrt(n2)
        # Opposite direction on near-cylinder ring: farthest point from D0.
        tx = float(cx) - vx * invn * self.work_radius
        ty = float(cy) - vy * invn * self.work_radius
        return np.array([tx, ty, float(cz)], dtype=np.float64)

    def _d0_five_radius_target(self, d0_pos: np.ndarray) -> np.ndarray:
        cx, cy = float(self.center[0]), float(self.center[1])
        vx = float(d0_pos[0]) - cx
        vy = float(d0_pos[1]) - cy
        n2 = vx * vx + vy * vy
        if n2 < 1e-10:
            vx, vy, n2 = 1.0, 0.0, 1.0
        invn = 1.0 / math.sqrt(n2)
        orbit_r = 5.0 * self.cylinder_radius
        tx = cx + vx * invn * orbit_r
        ty = cy + vy * invn * orbit_r
        return np.array([tx, ty, float(d0_pos[2])], dtype=np.float64)

    def _start_orbit(self, t: float, current_positions: np.ndarray) -> None:
        self.phase = "orbit_d1"
        self.phase_start_t = t
        self.phase_ann = "orbit_d1_turn_1"
        self.d0_fixed = self.d0_target.copy()
        d0dx = float(current_positions[0][0] - self.center[0])
        d0dy = float(current_positions[0][1] - self.center[1])
        self.d0_orbit_radius = max(1e-6, math.sqrt(d0dx * d0dx + d0dy * d0dy))
        self.d0_orbit_start_angle = math.atan2(d0dy, d0dx)
        self.d0_orbit_z = float(current_positions[0][2])
        cdx = float(current_positions[1][0] - self.center[0])
        cdy = float(current_positions[1][1] - self.center[1])
        self.orbit_start_angle = math.atan2(cdy, cdx)
        self.wrap_prev_actual_angle = self.orbit_start_angle
        self.wrap_actual_turns = 0.0

    def _orbit_phase_name(self, cmd_turns: float) -> str:
        # Keep phase label on current turn during end-of-turn pause plateaus.
        turn_idx = min(self.total_orbit_turns, int(max(0.0, cmd_turns - 1e-6)) + 1)
        return f"orbit_d1_turn_{turn_idx}"

    def _compute_dock_target(self, d0_pos: np.ndarray) -> np.ndarray:
        return np.asarray(d0_pos, dtype=np.float64) + self.dock_dir * self.dock_target_distance

    def _orbit_cmd_turns(self, dt: float) -> float:
        if self.turn_pause_sec <= 1e-9:
            return min(self.pair_wrap_turns, self.pair_turns_per_sec * dt)
        motion_sec = 1.0 / self.pair_turns_per_sec
        cycle_sec = motion_sec + self.turn_pause_sec
        full_cycles = int(max(0.0, dt) / cycle_sec)
        rem = dt - full_cycles * cycle_sec
        turns = float(full_cycles)
        if rem > 0.0:
            turns += min(1.0, rem / motion_sec)
        return min(self.pair_wrap_turns, turns)

    def step(
        self,
        t: float,
        current_positions: np.ndarray,
        pair_contact_count: int,
        d0_release_active: bool = False,
    ) -> Tuple[str, np.ndarray]:
        _ = pair_contact_count  # compatibility
        if self.is_done or self.n < 2:
            self.targets[:] = current_positions
            self.targets[0] = self.d0_fixed
            self.targets[1] = self.d1_final
            return "done_hold_together", self.targets.copy()

        self.targets[:] = current_positions
        if self.phase == "orbit_d1" and d0_release_active:
            # When rope pull is high, let D0 keep its current position (no hard pull-back).
            self.d0_fixed = current_positions[0].copy()
        self.targets[0] = self.d0_fixed

        if self.phase == "align_d1":
            # Re-evaluate target in case D0 is nudged by constraints/noise.
            p = smoothstep((t - self.phase_start_t) / self.pair_align_sec)
            self.targets[0] = (1.0 - p) * self.d0_align_start + p * self.d0_target
            self.d1_align_target = self._farthest_point_from_d0(self.targets[0])
            self.targets[1] = (1.0 - p) * self.d1_align_start + p * self.d1_align_target
            d1_err = self.targets[1] - self.d1_align_target
            d0_err = self.targets[0] - self.d0_target
            close_enough = float(np.linalg.norm(d1_err)) <= 0.03 and float(np.linalg.norm(d0_err)) <= 0.05
            if (t - self.phase_start_t) >= self.pair_align_sec or close_enough:
                self._start_orbit(t, current_positions)

        elif self.phase == "orbit_d1":
            cx, cy, cz = self.center
            dt = t - self.phase_start_t
            cmd_turns = self._orbit_cmd_turns(dt)
            self.phase_ann = self._orbit_phase_name(cmd_turns)
            cmd_ang = self.orbit_start_angle + 2.0 * math.pi * cmd_turns
            if not d0_release_active and self.d0_follow_gain > 0.0:
                d0_follow_ang = self.d0_orbit_start_angle + self.d0_follow_gain * (
                    cmd_ang - self.orbit_start_angle
                )
                d0_target = np.array(
                    [
                        float(cx) + self.d0_orbit_radius * math.cos(d0_follow_ang),
                        float(cy) + self.d0_orbit_radius * math.sin(d0_follow_ang),
                        self.d0_orbit_z,
                    ],
                    dtype=np.float64,
                )
                self.targets[0] = d0_target
                self.d0_fixed = d0_target.copy()
            self.targets[1] = np.array(
                [
                    float(cx) + self.work_radius * math.cos(cmd_ang),
                    float(cy) + self.work_radius * math.sin(cmd_ang),
                    float(cz) + self.z_wave * math.sin(cmd_ang),
                ],
                dtype=np.float64,
            )

            actual = math.atan2(float(current_positions[1][1] - cy), float(current_positions[1][0] - cx))
            delta = _wrap_angle_diff(actual - self.wrap_prev_actual_angle)
            self.wrap_prev_actual_angle = actual
            if delta > 0:
                self.wrap_actual_turns += delta / (2.0 * math.pi)

            # Stop after commanded multi-turn orbit window even if measured angle jitters.
            if cmd_turns >= self.pair_wrap_turns:
                self.phase = "dock_d1"
                self.phase_ann = "dock_d1_to_d0"
                self.phase_start_t = t
                self.d0_fixed = current_positions[0].copy()
                v = current_positions[1] - self.d0_fixed
                n = float(np.linalg.norm(v))
                if n > 1e-8:
                    self.dock_dir = v / n
                self.dock_target = self._compute_dock_target(self.d0_fixed)
                self.targets[0] = self.d0_fixed
                self.targets[1] = self.dock_target

        elif self.phase == "dock_d1":
            self.phase_ann = "dock_d1_to_d0"
            self.targets[0] = self.d0_fixed
            self.dock_target = self._compute_dock_target(self.d0_fixed)
            self.targets[1] = self.dock_target
            d = current_positions[1] - self.dock_target
            if float(np.linalg.norm(d)) <= self.dock_done_threshold:
                self.phase = "done"
                self.phase_ann = "done_hold_together"
                self.d1_final = current_positions[1].copy()
                self.is_done = True
        else:
            self.phase = "done"
            self.phase_ann = "done_hold_together"
            self.targets[0] = self.d0_fixed
            self.targets[1] = self.d1_final

        return self.phase_ann, self.targets.copy()


def estimate_first_pair_hook_distance_ratio(
    data,
    handles: List[DroneHandle],
    max_adjacent_hook_distance: float,
) -> float:
    if len(handles) < 2 or max_adjacent_hook_distance <= 1e-9:
        return 0.0
    left = handles[0]
    right = handles[1]
    left_pos = np.array(data.mocap_pos[left.mocap_id], dtype=np.float64)
    right_pos = np.array(data.mocap_pos[right.mocap_id], dtype=np.float64)
    left_hook = left_pos + left.hook_offset
    right_hook = right_pos + right.hook_offset
    dist = float(np.linalg.norm(right_hook - left_hook))
    return dist / max_adjacent_hook_distance


def estimate_winding_turns(data, rope_body_ids: List[int], cylinder_center: np.ndarray) -> float:
    cx, cy = float(cylinder_center[0]), float(cylinder_center[1])
    angles = []
    for body_id in rope_body_ids:
        p = data.xpos[body_id]
        angles.append(math.atan2(float(p[1]) - cy, float(p[0]) - cx))
    unwrapped = np.unwrap(np.asarray(angles, dtype=np.float64))
    if len(unwrapped) < 2:
        return 0.0
    return float(abs(unwrapped[-1] - unwrapped[0]) / (2.0 * math.pi))


def count_cylinder_contacts(data, cylinder_geom_id: int, rope_geom_ids: List[int]) -> int:
    rope_set = set(rope_geom_ids)
    count = 0
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        if g1 == cylinder_geom_id and g2 in rope_set:
            count += 1
        elif g2 == cylinder_geom_id and g1 in rope_set:
            count += 1
    return count


def pair_rope_geom_ids(rope_geom_ids: List[int], capsules_per_link: int, pair_idx: int) -> List[int]:
    start = max(0, pair_idx) * capsules_per_link
    end = min(len(rope_geom_ids), start + capsules_per_link)
    if start >= len(rope_geom_ids):
        return []
    return rope_geom_ids[start:end]


def _set_geom_label(geom, text: str) -> None:
    try:
        geom.label = text
    except Exception:
        try:
            geom.label = text.encode("utf-8")
        except Exception:
            pass


def render_drone_labels(viewer, mujoco, data, handles: List[DroneHandle]) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0
    max_geoms = int(getattr(scn, "maxgeom", len(scn.geoms)))
    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    for i, handle in enumerate(handles):
        if scn.ngeom >= max_geoms:
            return
        pos = data.mocap_pos[handle.mocap_id]
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.0001, 0.0, 0.0],
            pos=[float(pos[0]), float(pos[1]), float(pos[2] + 0.14)],
            mat=identity,
            rgba=[1.0, 1.0, 1.0, 0.0],
        )
        _set_geom_label(geom, f"D{handles[i].index}")
        scn.ngeom += 1


def run(args: argparse.Namespace) -> None:
    if np is None:
        raise ModuleNotFoundError("numpy is required. Install with: pip install numpy")

    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("MuJoCo Python package not found. Install with: pip install mujoco")
        raise

    xml_path = (WORKSPACE_DIR / args.xml).resolve()
    maybe_regenerate(WORKSPACE_DIR, args.regenerate)
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}. Run: python {WORKSPACE_DIR / 'write_xml.py'}")

    capsule_length, capsule_count = infer_rope_info_from_xml(xml_path)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    handles = discover_drone_handles(model, mujoco)
    if len(handles) < 2:
        raise ValueError("Need at least two drones.")

    links_between_drones = len(handles) - 1
    if capsule_count % links_between_drones != 0:
        raise ValueError("Capsule count must divide evenly across adjacent drone pairs.")
    capsules_per_link = capsule_count // links_between_drones
    max_adjacent_hook_distance = capsules_per_link * capsule_length * 0.995
    if args.min_distance_ratio <= 0.0:
        min_adjacent_hook_distance = 0.0
    else:
        min_adjacent_hook_distance = max(0.05, max_adjacent_hook_distance * args.min_distance_ratio)

    for h in handles:
        data.mocap_pos[h.mocap_id] = model.body_pos[h.body_id]
        data.mocap_quat[h.mocap_id] = [1.0, 0.0, 0.0, 0.0]

    # Ensure world-frame geom poses (geom_xpos) are initialized before reading cylinder center.
    mujoco.mj_forward(model, data)

    cylinder_geom_id, cylinder_center, cylinder_radius = find_cylinder(
        model, data, mujoco, geom_name="env_cylinder"
    )
    cylinder_half_len = float(model.geom_size[cylinder_geom_id][1])
    cylinder_body_id = int(model.geom_bodyid[cylinder_geom_id])
    cylinder_qpos_adr, cylinder_dof_adr = find_body_freejoint_addrs(model, mujoco, cylinder_body_id)
    cylinder_can_release = (cylinder_qpos_adr >= 0) and (cylinder_dof_adr >= 0)
    cylinder_locked_qpos = None
    if cylinder_can_release:
        cylinder_locked_qpos = np.asarray(data.qpos[cylinder_qpos_adr : cylinder_qpos_adr + 7], dtype=np.float64).copy()
    drone_clearance = 0.065
    drone_attach_distance = 0.0
    drone0_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drone_geom_0"))
    if drone0_geom_id >= 0:
        drone_radius = float(model.geom_size[drone0_geom_id][0])
        drone_attach_distance = max(0.0, 2.0 * drone_radius * 0.98)
    rope_body_ids, rope_geom_ids = gather_rope_ids(model, mujoco)
    cylinder_friction_geoms = gather_optional_geom_ids(
        model,
        mujoco,
        ["env_cylinder", "env_cylinder_lip_top", "env_cylinder_lip_bottom"],
    )
    friction_geom_ids = sorted(set(rope_geom_ids + cylinder_friction_geoms))
    set_sliding_friction(model, friction_geom_ids, args.free_sliding_friction)
    drone_anchor_tendon_ids = gather_drone_anchor_tendon_ids(model, mujoco, handles)

    initial_positions = np.asarray([model.body_pos[h.body_id] for h in handles], dtype=np.float64)
    planner = PairRelayWrapPlanner(
        initial_positions=initial_positions,
        cylinder_center=np.asarray(cylinder_center, dtype=np.float64),
        cylinder_radius=cylinder_radius,
        pair_align_sec=args.pair_align_sec,
        pair_wrap_turns=args.pair_wrap_turns,
        pair_turns_per_sec=args.pair_turns_per_sec,
        pair_settle_sec=args.pair_settle_sec,
        work_gap=args.work_gap,
        runner_lead_angle=args.runner_lead_angle,
        z_wave=args.z_wave,
        min_contact_confirm=args.min_contact_confirm,
        d0_follow_gain=args.d0_follow_gain,
        turn_pause_sec=args.turn_pause_sec,
        dock_target_distance=drone_attach_distance,
    )

    print(
        f"Wrap controller ready: drones={len(handles)}, capsules/link={capsules_per_link}, "
        f"adjacent_band=[{min_adjacent_hook_distance:.3f}, {max_adjacent_hook_distance:.3f}], "
        f"d0_follow_gain={args.d0_follow_gain:.2f}, turn_pause_sec={args.turn_pause_sec:.2f}, "
        f"dock_max_speed={args.dock_max_speed:.2f}, cylinder_release={'yes' if cylinder_can_release else 'no'}, "
        f"friction_orbit={args.free_sliding_friction:.2f}, friction_dock_done={args.wrap_sliding_friction:.2f}"
    )

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [float(cylinder_center[0]), float(cylinder_center[1]), float(cylinder_center[2])]
        viewer.cam.distance = 6.0
        viewer.cam.elevation = -18
        viewer.cam.azimuth = 135

        start_wall = time.time()
        last_state = ""
        last_metrics_t = -1e9
        d0_release_active = False
        last_d0_release_active = False
        cylinder_released = False
        friction_wrap_active = False
        while viewer.is_running():
            step_start = time.time()
            elapsed = time.time() - start_wall

            if cylinder_can_release and (not cylinder_released) and (cylinder_locked_qpos is not None):
                data.qpos[cylinder_qpos_adr : cylinder_qpos_adr + 7] = cylinder_locked_qpos
                data.qvel[cylinder_dof_adr : cylinder_dof_adr + 6] = 0.0
                mujoco.mj_forward(model, data)

            cylinder_center_now = np.asarray(data.geom_xpos[cylinder_geom_id], dtype=np.float64).copy()

            all_contacts = count_cylinder_contacts(data, cylinder_geom_id, rope_geom_ids)
            active_pair_geoms = pair_rope_geom_ids(
                rope_geom_ids,
                capsules_per_link=capsules_per_link,
                pair_idx=planner.current_pair,
            )
            pair_contacts = count_cylinder_contacts(data, cylinder_geom_id, active_pair_geoms)
            current_positions = np.asarray([data.mocap_pos[h.mocap_id] for h in handles], dtype=np.float64)
            pull_ratio = estimate_first_pair_hook_distance_ratio(
                data,
                handles,
                max_adjacent_hook_distance=max_adjacent_hook_distance,
            )
            if planner.phase == "orbit_d1":
                if not d0_release_active and pull_ratio > args.d0_pull_ratio_threshold:
                    d0_release_active = True
                elif d0_release_active and pull_ratio < args.d0_pull_ratio_threshold:
                    d0_release_active = False
            else:
                d0_release_active = False

            if d0_release_active != last_d0_release_active:
                mode = "released" if d0_release_active else "locked"
                print(f"d0_mode -> {mode} @ {elapsed:.1f}s  pull_ratio={pull_ratio:.3f}")
                last_d0_release_active = d0_release_active

            state, targets = planner.step(
                elapsed,
                current_positions=current_positions,
                pair_contact_count=pair_contacts,
                d0_release_active=d0_release_active,
            )
            if state != last_state:
                print(f"phase -> {state} @ {elapsed:.1f}s")
                last_state = state
            if (not cylinder_released) and state == "done_hold_together":
                cylinder_released = True
                print(f"cylinder_mode -> released @ {elapsed:.1f}s")
            desired_wrap_friction = state in ("dock_d1_to_d0", "done_hold_together")
            if desired_wrap_friction != friction_wrap_active:
                sliding = args.wrap_sliding_friction if desired_wrap_friction else args.free_sliding_friction
                set_sliding_friction(model, friction_geom_ids, sliding)
                friction_wrap_active = desired_wrap_friction
                mode = "grip" if friction_wrap_active else "slide"
                print(f"friction_mode -> {mode} @ {elapsed:.1f}s  mu_slide={sliding:.3f}")

            phase_max_speed = args.mocap_max_speed
            if state in ("dock_d1_to_d0", "done_hold_together"):
                phase_max_speed = min(phase_max_speed, args.dock_max_speed)
            set_mocap_targets(
                data,
                handles,
                targets,
                dt=float(model.opt.timestep),
                max_speed=phase_max_speed,
                cylinder_center=cylinder_center_now,
                cylinder_radius=float(cylinder_radius),
                cylinder_half_len=cylinder_half_len,
                drone_clearance=drone_clearance,
            )
            enforce_adjacent_distance_band(
                data,
                handles,
                min_adjacent_hook_distance=min_adjacent_hook_distance,
                max_adjacent_hook_distance=max_adjacent_hook_distance,
                freeze_first=(
                    (state.startswith("orbit_d1_turn_") and (not d0_release_active))
                    or state in ("dock_d1_to_d0", "done_hold_together")
                ),
            )
            enforce_outside_cylinder(
                data,
                handles,
                cylinder_center=cylinder_center_now,
                cylinder_radius=float(cylinder_radius),
                cylinder_half_len=cylinder_half_len,
                drone_clearance=drone_clearance,
            )
            if elapsed - last_metrics_t >= max(0.2, args.metrics_interval):
                turns = estimate_winding_turns(data, rope_body_ids, cylinder_center_now)
                drone_tensions = get_drone_anchor_tensions(model, data, drone_anchor_tendon_ids)
                d0_tension = drone_tensions[0] if len(drone_tensions) > 0 else float("nan")
                d1_tension = drone_tensions[1] if len(drone_tensions) > 1 else float("nan")
                print(
                    f"t={elapsed:6.2f}s  phase={state:>16s}  "
                    f"runner_turns={planner.wrap_actual_turns:4.2f}  rope_turns={turns:4.2f}  "
                    f"pair_contacts={pair_contacts:3d}  all_contacts={all_contacts:3d}  "
                    f"d0_mode={'rel' if d0_release_active else 'lock':>4s}  pull_ratio={pull_ratio:4.2f}  "
                    f"D0_tension={d0_tension:7.3f}  D1_tension={d1_tension:7.3f}"
                )
                last_metrics_t = elapsed

            with viewer.lock():
                render_drone_labels(viewer, mujoco, data, handles)

            mujoco.mj_step(model, data)
            viewer.sync()

            if args.duration > 0 and elapsed >= args.duration:
                break

            if not args.no_realtime:
                remaining = model.opt.timestep - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
