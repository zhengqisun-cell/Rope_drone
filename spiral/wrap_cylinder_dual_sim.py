from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

import wrap_cylinder_sim as core
from write_xml import OBJECT_XML, build_environment_xml, build_main_xml, write_file

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    np = None  # type: ignore[assignment]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dual-pair wrap controller: D0-D1 (upper) + D2-D3 (lower)."
    )
    parser.add_argument("--xml", default="main_dual.xml", help="Path to MuJoCo main XML.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate dual XML before launch.")
    parser.add_argument("--duration", type=float, default=0.0, help="Simulation seconds, 0 means infinite.")
    parser.add_argument("--no-realtime", action="store_true", help="Run as fast as possible.")
    parser.add_argument("--rope-nodes", type=int, default=120, help="Total rope capsules for dual XML.")
    parser.add_argument(
        "--capsules-per-drone",
        type=int,
        default=40,
        help="Capsules per drone interval in dual XML (120/40 -> 4 drones).",
    )
    parser.add_argument("--pair-align-sec", type=float, default=3.5)
    parser.add_argument("--pair-wrap-turns", type=float, default=3.0)
    parser.add_argument("--pair-turns-per-sec", type=float, default=0.12)
    parser.add_argument("--pair-settle-sec", type=float, default=1.2)
    parser.add_argument("--work-gap", type=float, default=0.08)
    parser.add_argument("--z-wave", type=float, default=0.03)
    parser.add_argument("--upper-z-offset", type=float, default=0.28, help="Z offset for D0-D1 pair.")
    parser.add_argument("--lower-z-offset", type=float, default=-0.28, help="Z offset for D2-D3 pair.")
    parser.add_argument("--mocap-max-speed", type=float, default=0.35)
    parser.add_argument("--dock-max-speed", type=float, default=0.12)
    parser.add_argument("--d0-pull-ratio-threshold", type=float, default=0.92)
    parser.add_argument("--d0-follow-gain", type=float, default=0.18)
    parser.add_argument("--turn-pause-sec", type=float, default=0.30)
    parser.add_argument("--wrap-sliding-friction", type=float, default=1.2)
    parser.add_argument("--free-sliding-friction", type=float, default=0.04)
    parser.add_argument("--metrics-interval", type=float, default=1.0)
    return parser.parse_args()


def generate_dual_xml(base_dir: Path, rope_nodes: int, capsules_per_drone: int) -> None:
    main_xml = build_main_xml(rope_nodes=rope_nodes, segment_length=0.05, capsules_per_drone=capsules_per_drone)
    root = ET.fromstring(main_xml)
    tendon = root.find("tendon")
    if tendon is None:
        raise ValueError("Malformed main xml: <tendon> not found")

    split = rope_nodes // 2
    if split <= 0 or split >= rope_nodes:
        raise ValueError("Invalid split for dual rope generation")

    # Cut rope continuity between rope_{split-1} and rope_{split} to decouple D1 and D2.
    cut_name = f"rope_link_{split - 1}_{split}"
    for spatial in list(tendon.findall("spatial")):
        if spatial.get("name") == cut_name:
            tendon.remove(spatial)
            break

    anchor_sites = {
        0: "rope_l_0",
        1: f"rope_r_{split - 1}",
        2: f"rope_l_{split}",
        3: f"rope_r_{rope_nodes - 1}",
    }
    for i in range(4):
        anchor_name = f"drone_anchor_{i}"
        spatial = tendon.find(f"./spatial[@name='{anchor_name}']")
        if spatial is None:
            continue
        sites = spatial.findall("site")
        if len(sites) >= 2:
            sites[1].set("site", anchor_sites[i])

    xml_out = ET.tostring(root, encoding="unicode")
    write_file(base_dir / "main_dual.xml", xml_out)
    write_file(base_dir / "environment.xml", build_environment_xml(board_cells_per_side=10))
    write_file(base_dir / "object.xml", OBJECT_XML)


def hook_distance_ratio(data, left: core.DroneHandle, right: core.DroneHandle, max_dist: float) -> float:
    if max_dist <= 1e-9:
        return 0.0
    lp = np.array(data.mocap_pos[left.mocap_id], dtype=np.float64) + left.hook_offset
    rp = np.array(data.mocap_pos[right.mocap_id], dtype=np.float64) + right.hook_offset
    return float(np.linalg.norm(rp - lp)) / max_dist


def run(args: argparse.Namespace) -> None:
    xml_path = (WORKSPACE_DIR / args.xml).resolve()
    if args.regenerate or (not xml_path.exists()):
        generate_dual_xml(WORKSPACE_DIR, rope_nodes=args.rope_nodes, capsules_per_drone=args.capsules_per_drone)
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")

    if np is None:
        raise ModuleNotFoundError("numpy is required. Install with: pip install numpy")

    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("MuJoCo Python package not found. Install with: pip install mujoco")
        raise

    capsule_length, capsule_count = core.infer_rope_info_from_xml(xml_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    handles = core.discover_drone_handles(model, mujoco)
    handle_map: Dict[int, core.DroneHandle] = {h.index: h for h in handles}
    handle_pos_map: Dict[int, int] = {h.index: i for i, h in enumerate(handles)}
    required = [0, 1, 2, 3]
    missing = [idx for idx in required if idx not in handle_map]
    if missing:
        raise ValueError(f"Need drones D0-D3, missing: {missing}. Regenerate with 4 drones.")

    for h in handles:
        data.mocap_pos[h.mocap_id] = model.body_pos[h.body_id]
        data.mocap_quat[h.mocap_id] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    cylinder_geom_id, cylinder_center, cylinder_radius = core.find_cylinder(model, data, mujoco, "env_cylinder")
    cylinder_half_len = float(model.geom_size[cylinder_geom_id][1])
    cylinder_body_id = int(model.geom_bodyid[cylinder_geom_id])
    cylinder_qpos_adr, cylinder_dof_adr = core.find_body_freejoint_addrs(model, mujoco, cylinder_body_id)
    cylinder_can_release = (cylinder_qpos_adr >= 0) and (cylinder_dof_adr >= 0)
    cylinder_locked_qpos = None
    if cylinder_can_release:
        cylinder_locked_qpos = np.asarray(data.qpos[cylinder_qpos_adr : cylinder_qpos_adr + 7], dtype=np.float64).copy()

    if capsule_count % 2 != 0:
        raise ValueError("Dual mode expects even rope capsule count.")
    capsules_per_pair = capsule_count // 2
    max_adjacent_hook_distance = capsules_per_pair * capsule_length * 0.995

    rope_body_ids, rope_geom_ids = core.gather_rope_ids(model, mujoco)
    cylinder_friction_geoms = core.gather_optional_geom_ids(
        model, mujoco, ["env_cylinder", "env_cylinder_lip_top", "env_cylinder_lip_bottom"]
    )
    friction_geom_ids = sorted(set(rope_geom_ids + cylinder_friction_geoms))
    core.set_sliding_friction(model, friction_geom_ids, args.free_sliding_friction)
    drone_anchor_tendon_ids = core.gather_drone_anchor_tendon_ids(model, mujoco, handles)

    drone0_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drone_geom_0"))
    drone_attach_distance = 0.0
    if drone0_geom_id >= 0:
        drone_attach_distance = max(0.0, 2.0 * float(model.geom_size[drone0_geom_id][0]) * 0.98)

    pair_specs = [
        {
            "name": "01",
            "lead": 0,
            "follow": 1,
            "z_offset": args.upper_z_offset,
            "rope_start": 0,
            "rope_end": capsules_per_pair - 1,
        },
        {
            "name": "23",
            "lead": 2,
            "follow": 3,
            "z_offset": args.lower_z_offset,
            "rope_start": capsules_per_pair,
            "rope_end": capsule_count - 1,
        },
    ]

    planners = {}
    for spec in pair_specs:
        lead = handle_map[spec["lead"]]
        follow = handle_map[spec["follow"]]
        init = np.asarray([model.body_pos[lead.body_id], model.body_pos[follow.body_id]], dtype=np.float64)
        init[:, 2] += float(spec["z_offset"])
        center_for_pair = np.asarray(cylinder_center, dtype=np.float64).copy()
        center_for_pair[2] += float(spec["z_offset"])
        planners[spec["name"]] = core.PairRelayWrapPlanner(
            initial_positions=init,
            cylinder_center=center_for_pair,
            cylinder_radius=cylinder_radius,
            pair_align_sec=args.pair_align_sec,
            pair_wrap_turns=args.pair_wrap_turns,
            pair_turns_per_sec=args.pair_turns_per_sec,
            pair_settle_sec=args.pair_settle_sec,
            work_gap=args.work_gap,
            runner_lead_angle=0.0,
            z_wave=args.z_wave,
            min_contact_confirm=0,
            d0_follow_gain=args.d0_follow_gain,
            turn_pause_sec=args.turn_pause_sec,
            dock_target_distance=drone_attach_distance,
        )
        spec["release_active"] = False
        spec["last_state"] = ""

    print(
        "Dual controller ready: pairs=01(up),23(low), "
        f"turns={args.pair_wrap_turns}, upper_z={args.upper_z_offset:.2f}, lower_z={args.lower_z_offset:.2f}"
    )

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [float(cylinder_center[0]), float(cylinder_center[1]), float(cylinder_center[2])]
        viewer.cam.distance = 7.0
        viewer.cam.elevation = -18
        viewer.cam.azimuth = 135

        start_wall = time.time()
        last_metrics_t = -1e9
        cylinder_released = False
        friction_grip_active = False
        while viewer.is_running():
            step_start = time.time()
            elapsed = time.time() - start_wall

            if cylinder_can_release and (not cylinder_released) and (cylinder_locked_qpos is not None):
                data.qpos[cylinder_qpos_adr : cylinder_qpos_adr + 7] = cylinder_locked_qpos
                data.qvel[cylinder_dof_adr : cylinder_dof_adr + 6] = 0.0
                mujoco.mj_forward(model, data)

            cylinder_center_now = np.asarray(data.geom_xpos[cylinder_geom_id], dtype=np.float64).copy()
            current_targets = np.asarray([data.mocap_pos[h.mocap_id] for h in handles], dtype=np.float64)
            pair_states: Dict[str, str] = {}

            for spec in pair_specs:
                lead = handle_map[spec["lead"]]
                follow = handle_map[spec["follow"]]
                pair_now = np.asarray([data.mocap_pos[lead.mocap_id], data.mocap_pos[follow.mocap_id]], dtype=np.float64)
                g0 = int(spec["rope_start"])
                g1 = int(spec["rope_end"]) + 1
                active_pair_geoms = rope_geom_ids[g0:g1]
                pair_contacts = core.count_cylinder_contacts(data, cylinder_geom_id, active_pair_geoms)
                ratio = hook_distance_ratio(data, lead, follow, max_adjacent_hook_distance)
                planner = planners[spec["name"]]

                if planner.phase == "orbit_d1":
                    if (not spec["release_active"]) and ratio > args.d0_pull_ratio_threshold:
                        spec["release_active"] = True
                    elif spec["release_active"] and ratio < args.d0_pull_ratio_threshold:
                        spec["release_active"] = False
                else:
                    spec["release_active"] = False

                state, pair_targets = planner.step(
                    elapsed,
                    current_positions=pair_now,
                    pair_contact_count=pair_contacts,
                    d0_release_active=bool(spec["release_active"]),
                )
                pair_states[spec["name"]] = state
                current_targets[handle_pos_map[spec["lead"]]] = pair_targets[0]
                current_targets[handle_pos_map[spec["follow"]]] = pair_targets[1]

                if state != spec["last_state"]:
                    print(f"pair{spec['name']} phase -> {state} @ {elapsed:.1f}s")
                    spec["last_state"] = state

            if (not cylinder_released) and all(s == "done_hold_together" for s in pair_states.values()):
                cylinder_released = True
                print(f"cylinder_mode -> released @ {elapsed:.1f}s")

            desired_grip = any(s in ("dock_d1_to_d0", "done_hold_together") for s in pair_states.values())
            if desired_grip != friction_grip_active:
                mu = args.wrap_sliding_friction if desired_grip else args.free_sliding_friction
                core.set_sliding_friction(model, friction_geom_ids, mu)
                friction_grip_active = desired_grip
                print(f"friction_mode -> {'grip' if desired_grip else 'slide'} @ {elapsed:.1f}s  mu_slide={mu:.3f}")

            phase_max_speed = args.mocap_max_speed
            if desired_grip:
                phase_max_speed = min(phase_max_speed, args.dock_max_speed)
            core.set_mocap_targets(
                data,
                handles,
                current_targets,
                dt=float(model.opt.timestep),
                max_speed=phase_max_speed,
                cylinder_center=cylinder_center_now,
                cylinder_radius=float(cylinder_radius),
                cylinder_half_len=cylinder_half_len,
                drone_clearance=0.065,
            )
            for spec in pair_specs:
                pair_handles = [handle_map[spec["lead"]], handle_map[spec["follow"]]]
                core.enforce_adjacent_distance_band(
                    data,
                    pair_handles,
                    min_adjacent_hook_distance=0.0,
                    max_adjacent_hook_distance=max_adjacent_hook_distance,
                    freeze_first=False,
                )
            core.enforce_outside_cylinder(
                data,
                handles,
                cylinder_center=cylinder_center_now,
                cylinder_radius=float(cylinder_radius),
                cylinder_half_len=cylinder_half_len,
                drone_clearance=0.065,
            )

            if elapsed - last_metrics_t >= max(0.2, args.metrics_interval):
                turns = core.estimate_winding_turns(data, rope_body_ids, cylinder_center_now)
                tensions = core.get_drone_anchor_tensions(model, data, drone_anchor_tendon_ids)
                t0 = tensions[0] if len(tensions) > 0 else float("nan")
                t1 = tensions[1] if len(tensions) > 1 else float("nan")
                t2 = tensions[2] if len(tensions) > 2 else float("nan")
                t3 = tensions[3] if len(tensions) > 3 else float("nan")
                print(
                    f"t={elapsed:6.2f}s  p01={pair_states.get('01','?'):>18s}  p23={pair_states.get('23','?'):>18s}  "
                    f"rope_turns={turns:4.2f}  T=[{t0:6.2f},{t1:6.2f},{t2:6.2f},{t3:6.2f}]"
                )
                last_metrics_t = elapsed

            with viewer.lock():
                core.render_drone_labels(viewer, mujoco, data, handles)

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
