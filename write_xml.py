from pathlib import Path


OBJECT_XML = """<mujoco model="objects">
  <worldbody/>
</mujoco>
"""


def write_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    print(f"written: {path.name}")


def build_main_xml(
    rope_nodes: int = 120,
    segment_length: float = 0.05,
    segment_radius: float = 0.012,
    capsules_per_drone: int = 15,
) -> str:
    if rope_nodes % capsules_per_drone != 0:
        raise ValueError("rope_nodes must be a multiple of capsules_per_drone.")

    drone_radius = 0.06
    drone_count = rope_nodes // capsules_per_drone + 1
    rope_center_y = 0.0
    rope_center_z = 0.6
    rope_total_length = rope_nodes * segment_length
    first_drone_x = -rope_total_length / 2.0
    drone_spacing = capsules_per_drone * segment_length
    rope_start_center_x = first_drone_x + segment_length / 2.0

    drone_ctrl_bodies = []
    drone_phy_bodies = []
    drone_welds = []
    for i in range(drone_count):
        x = first_drone_x + i * drone_spacing
        color = "0.25 0.55 0.95 1" if i % 2 == 0 else "0.95 0.55 0.25 1"
        drone_ctrl_bodies.append(
            f"""    <body name="drone_{i}" mocap="true" pos="{x:.3f} {rope_center_y:.3f} {rope_center_z:.3f}">
      <site name="drone_ctrl_{i}" pos="0 0 0" size="0.008" rgba="0 0 0 0"/>
    </body>"""
        )
        drone_phy_bodies.append(
            f"""    <body name="drone_phy_{i}" pos="{x:.3f} {rope_center_y:.3f} {rope_center_z:.3f}">
      <freejoint/>
      <geom name="drone_geom_{i}" type="sphere" size="{drone_radius}" rgba="{color}"
            contype="4" conaffinity="6"
            friction="0.9 0.03 0.01" solref="0.03 1.2" solimp="0.96 0.995 0.002"/>
      <site name="drone_hook_{i}" pos="0 0 0" size="0.015"/>
    </body>"""
        )
        drone_welds.append(
            f"""    <weld body1="drone_phy_{i}" body2="drone_{i}"
          solref="0.01 1.0" solimp="0.95 0.99 0.001"/>"""
        )
    drone_ctrl_body_xml = "\n".join(drone_ctrl_bodies)
    drone_phy_body_xml = "\n".join(drone_phy_bodies)
    drone_weld_xml = "\n".join(drone_welds)

    rope_bodies = []
    for i in range(rope_nodes):
        center_x = rope_start_center_x + i * segment_length
        rope_bodies.append(
            f"""    <body name="rope_{i}" pos="{center_x:.3f} {rope_center_y:.3f} {rope_center_z:.3f}">
      <freejoint name="rope_free_{i}"/>
      <geom name="rope_geom_{i}" type="capsule"
            fromto="-{segment_length / 2:.3f} 0 0 {segment_length / 2:.3f} 0 0"
            size="{segment_radius:.3f}" density="550" rgba="0.85 0.45 0.25 1"
            friction="0.04 0.001 0.0005" condim="4"
            solref="0.03 1.4" solimp="0.96 0.995 0.002"
            margin="0.0015" contype="1" conaffinity="2"/>
      <site name="rope_l_{i}" pos="-{segment_length / 2:.3f} 0 0" size="0.01"/>
      <site name="rope_r_{i}" pos="{segment_length / 2:.3f} 0 0" size="0.01"/>
    </body>"""
        )

    rope_body_xml = "\n".join(rope_bodies)

    tendon_links = []
    for i in range(rope_nodes - 1):
        tendon_links.append(
            f"""    <spatial name="rope_link_{i}_{i + 1}" stiffness="70" damping="6" springlength="0">
      <site site="rope_r_{i}"/>
      <site site="rope_l_{i + 1}"/>
    </spatial>"""
        )

    for i in range(drone_count):
        if i == 0:
            rope_site = "rope_l_0"
        elif i == drone_count - 1:
            rope_site = f"rope_r_{rope_nodes - 1}"
        else:
            rope_site = f"rope_l_{i * capsules_per_drone}"
        tendon_links.append(
            f"""    <spatial name="drone_anchor_{i}" stiffness="180" damping="8" springlength="0">
      <site site="drone_hook_{i}"/>
      <site site="{rope_site}"/>
    </spatial>"""
        )
    tendon_xml = "\n".join(tendon_links)

    contact_excludes = []
    for i in range(rope_nodes - 1):
        contact_excludes.append(
            f'    <exclude body1="rope_{i}" body2="rope_{i + 1}"/>'
        )
    contact_xml = "\n".join(contact_excludes)

    return f"""<mujoco model="robot_main">
  <compiler angle="degree" coordinate="local"/>
  <option gravity="0 0 0" timestep="0.001" integrator="implicitfast"
          iterations="120" ls_iterations="30"/>

  <include file="environment.xml"/>
  <include file="object.xml"/>

  <default>
    <geom friction="0.9 0.05 0.02"/>
  </default>

  <worldbody>
{drone_ctrl_body_xml}
{drone_phy_body_xml}
{rope_body_xml}
  </worldbody>

  <equality>
{drone_weld_xml}
  </equality>

  <tendon>
{tendon_xml}
  </tendon>

  <contact>
{contact_xml}
  </contact>
</mujoco>
"""


def build_environment_xml(board_cells_per_side: int = 10) -> str:
    """Build a checkerboard floor where each tile is exactly 1x1."""
    half = board_cells_per_side / 2.0
    tile_lines = []

    for row in range(board_cells_per_side):
        for col in range(board_cells_per_side):
            x = -half + col + 0.5
            y = -half + row + 0.5
            material = "tile_light" if (row + col) % 2 == 0 else "tile_dark"
            tile_lines.append(
                f'    <geom name="tile_{row}_{col}" type="box" pos="{x:.1f} {y:.1f} -0.02" '
                f'size="0.5 0.5 0.02" material="{material}" friction="1.1 0.04 0.01" '
                f'solref="0.03 1.2" solimp="0.96 0.995 0.002"/>'
            )

    tiles = "\n".join(tile_lines)
    return f"""<mujoco model="environment">
  <asset>
    <material name="tile_light" rgba="0.92 0.92 0.92 1" reflectance="0.15"/>
    <material name="tile_dark" rgba="0.12 0.12 0.12 1" reflectance="0.15"/>
  </asset>

  <worldbody>
    <light name="key" pos="0 0 8" dir="0 0 -1" directional="true"
           diffuse="1 1 1" specular="0.35 0.35 0.35"/>
    <light name="fill_left" pos="-4 3 4" diffuse="0.7 0.7 0.7" specular="0.15 0.15 0.15"/>
    <light name="fill_right" pos="4 -3 4" diffuse="0.7 0.7 0.7" specular="0.15 0.15 0.15"/>
    <body name="env_cylinder_body" pos="0 2.0 0.6">
      <freejoint name="env_cylinder_free"/>
      <geom name="env_cylinder" type="cylinder" pos="0 0 0"
            size="0.25 0.6" density="900" rgba="0.58 0.58 0.65 1"
            friction="0.04 0.001 0.0005" condim="4"
            solref="0.025 1.8" solimp="0.97 0.998 0.001"
            contype="2" conaffinity="1"/>
      <geom name="env_cylinder_lip_top" type="cylinder" pos="0 0 0.50"
            size="0.31 0.03" density="900" rgba="0.58 0.58 0.65 1"
            friction="0.04 0.001 0.0005" condim="4"
            solref="0.025 1.8" solimp="0.97 0.998 0.001"
            contype="2" conaffinity="1"/>
      <geom name="env_cylinder_lip_bottom" type="cylinder" pos="0 0 -0.50"
            size="0.31 0.03" density="900" rgba="0.58 0.58 0.65 1"
            friction="0.04 0.001 0.0005" condim="4"
            solref="0.025 1.8" solimp="0.97 0.998 0.001"
            contype="2" conaffinity="1"/>
    </body>
{tiles}
  </worldbody>
</mujoco>
"""


def main() -> None:
    base = Path(__file__).resolve().parent
    write_file(
        base / "main.xml",
        build_main_xml(rope_nodes=120, segment_length=0.05, capsules_per_drone=120),
    )
    write_file(base / "environment.xml", build_environment_xml(board_cells_per_side=10))
    write_file(base / "object.xml", OBJECT_XML)


if __name__ == "__main__":
    main()
