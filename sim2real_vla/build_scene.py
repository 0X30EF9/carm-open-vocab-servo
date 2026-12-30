#!/usr/bin/env python3
"""Generate 1:1 Sim2Real MuJoCo MJCF for CVTE CARM A3 + Deptrum Aurora 930."""
import math
import os
import re
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
MJCF_DIR = Path(os.environ.get("CARM_MJCF_DIR", str(ROOT / "carm-mujoco/models/carm_a3_mjcf")))
ORIG_XML = MJCF_DIR / "carm_a3.xml"
OUT_XML  = MJCF_DIR / "carm_a3_sim2real.xml"
WOOD_PNG = MJCF_DIR / "meshes/wood_desk.png"

# Generate realistic matte light-oak wood grain texture matching real Aurora 930 desk (mean RGB ~148, 136, 124)
rng = np.random.default_rng(42)
H, W = 512, 512
y = np.linspace(0, 1, H)[:, None]
x = np.linspace(0, 1, W)[None, :]
grain = (
    0.55 * np.sin(2 * np.pi * (y * 26.0 + 0.35 * np.sin(2 * np.pi * x * 1.5)))
    + 0.28 * np.sin(2 * np.pi * (y * 63.0 + 0.2 * np.cos(2 * np.pi * x * 3.0)))
    + 0.17 * rng.normal(0, 0.6, (H, W))
)
grain = np.clip(grain * 11.0, -22, 22)
tex = np.zeros((H, W, 3), dtype=np.float32)
tex[:, :, 0] = 152.0 + grain * 1.05  # R
tex[:, :, 1] = 140.0 + grain * 0.98  # G
tex[:, :, 2] = 128.0 + grain * 0.88  # B
tex = np.clip(tex, 0, 255).astype(np.uint8)
cv2.imwrite(str(WOOD_PNG), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))

# Verified real-hardware PARK_LEVELED hand-eye extrinsics
T_FLANGE_CAM_POS = np.array([0.09865359, -0.01146838, 0.07570905], dtype=np.float64)
R_FLANGE_CAM_CV  = Rotation.from_rotvec([-0.31331414, -0.00811956, 1.55814312]).as_matrix()
R_FLANGE_CAM_MJ  = R_FLANGE_CAM_CV @ np.diag([1.0, -1.0, -1.0])
q_xyzw = Rotation.from_matrix(R_FLANGE_CAM_MJ).as_quat()
CAM_QUAT_WXYZ = f"{q_xyzw[3]:.6f} {q_xyzw[0]:.6f} {q_xyzw[1]:.6f} {q_xyzw[2]:.6f}"
CAM_POS_STR   = f"{T_FLANGE_CAM_POS[0]:.6f} {T_FLANGE_CAM_POS[1]:.6f} {T_FLANGE_CAM_POS[2]:.6f}"
FOVY_DEG = math.degrees(2.0 * math.atan(200.0 / 420.0124816894531))

xml = ORIG_XML.read_text(encoding="utf-8")
xml = xml.replace('gravity="0 0 -11.74"', 'gravity="0 0 -9.81"')
xml = xml.replace('<body name="link6" pos="0 0.108 0"', '<body name="link6" pos="0 0.102 0"')
xml = xml.replace(
    '<mesh name="gripper_base" file="gripper_base.STL" />',
    '<mesh name="gripper_base" file="gripper_base_with_cam.STL" />',
)

# Add soft visual headlight & remove blown-out harsh specular lights
visual_block = """  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.38 0.38 0.38" specular="0.05 0.05 0.05"/>
    <rgba haze="0.15 0.16 0.18 1"/>
  </visual>

  <asset>"""
xml = xml.replace("  <asset>", visual_block, 1)

desk_assets = """
    <texture type="2d" name="wood_desk_tex" file="meshes/wood_desk.png"/>
    <material name="wood_desk_mat" texture="wood_desk_tex" texrepeat="6 6" specular="0.04" shininess="0.05" reflectance="0.0"/>
    <material name="wall_mat" rgba="0.62 0.61 0.59 1" specular="0.02" shininess="0.05"/>
    <material name="green_cube_mat" rgba="0.14 0.54 0.29 1" specular="0.12" shininess="0.20"/>
    <material name="black_tape_mat" rgba="0.08 0.08 0.09 1" specular="0.20" shininess="0.30"/>
    <material name="finger_mat" rgba="0.09 0.09 0.10 1" specular="0.25" shininess="0.25"/>
  </asset>"""
xml = xml.replace("  </asset>", desk_assets, 1)

# Softer natural office lighting (no harsh black shadow right over target)
xml = xml.replace(
    '<light directional="true" diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1" pos="0 0 5.0" dir="0 0 -1" castshadow="false" />',
    '<light name="light_main" directional="true" diffuse="0.50 0.49 0.47" specular="0.08 0.08 0.08" pos="0.4 0.3 2.5" dir="-0.15 -0.1 -1" castshadow="false" />',
)
xml = xml.replace(
    '<light directional="true" diffuse="0.6 0.6 0.6" specular="0.2 0.2 0.2" pos="0 0 4" dir="0 0 -1" />',
    '<light name="light_fill" directional="true" diffuse="0.28 0.28 0.28" specular="0.04 0.04 0.04" pos="-0.3 -0.4 2.0" dir="0.1 0.15 -1" castshadow="false" />',
)

xml = xml.replace(
    '<geom name="floor" type="plane" pos="0 0 0" size="0 0 0.05" quat="1 0 0 0" material="groundplane" condim="3" conaffinity="15" />',
    '<geom name="tabletop" type="plane" pos="0 0 0" size="1.5 1.5 0.05" quat="1 0 0 0" material="wood_desk_mat" condim="4" friction="0.9 0.05 0.01" conaffinity="15" />\n'
    '    <geom name="back_wall" type="box" pos="0.68 0 0.55" size="0.02 1.2 0.6" material="wall_mat" contype="0" conaffinity="0" />\n'
    '    <camera name="overview" pos="0.28 -0.60 0.40" xyaxes="1 0 0 0 0.45 0.89" fovy="46" />',
)

cam_tag = (
    '                  <site name="ee_flange" pos="0 0 0" quat="1 0 0 0" size="0.008" rgba="1 0 0 0.0"/>\n'
    '                  <camera name="wrist_cam" pos="0.098654 -0.011468 0.075709" '
    'quat="0.108193 0.703292 0.693559 0.112472" sensorsize="0.0064 0.0040" '
    'resolution="640 400" focalpixel="419.225 420.012" principalpixel="-3.733 14.850" />\n'
)
xml = re.sub(r'\s*<site name="ee_flange"[^\n]*\n', "\n" + cam_tag, xml, count=1)

xml = xml.replace('range="0 0.037"', 'range="0 0.03275"')

right_finger_add = (
    '                    <geom name="finger_pad_right" type="box" pos="0.0 0.046 -0.0177" size="0.009 0.044 0.004" material="finger_mat" condim="4" friction="1.6 0.04 0.01" solref="0.004 1.0" solimp="0.95 0.99 0.001" />\n'
    '                    <site name="tip_right" pos="0 0.089 -0.0217" size="0.004" rgba="1 0 0 0"/>'
)
xml = xml.replace(
    '                    <site name="tip_right" pos="0 0 -0.022" size="0.005" rgba="1 0 0 1"/>',
    right_finger_add,
)
left_finger_add = (
    '                    <geom name="finger_pad_left" type="box" pos="0.0 0.046 -0.0177" size="0.009 0.044 0.004" material="finger_mat" condim="4" friction="1.6 0.04 0.01" solref="0.004 1.0" solimp="0.95 0.99 0.001" />\n'
    '                    <site name="tip_left" pos="0 0.089 -0.0217" size="0.004" rgba="0 0 1 0"/>'
)
xml = xml.replace(
    '                    <site name="tip_left"  pos="0 0 -0.022" size="0.005" rgba="0 0 1 1"/>',
    left_finger_add,
)

ring_geoms = []
n_seg = 12
r_mid, thick = 0.028, 0.006
seg_len = r_mid * math.pi / n_seg + 0.001
for k in range(n_seg):
    ang = 2.0 * math.pi * k / n_seg
    cx, cy = r_mid * math.cos(ang), r_mid * math.sin(ang)
    qw, qz = math.cos(ang / 2.0), math.sin(ang / 2.0)
    ring_geoms.append(
        f'      <geom name="tape_seg_{k}" type="box" pos="{cx:.5f} {cy:.5f} 0.00900" '
        f'quat="{qw:.5f} 0 0 {qz:.5f}" size="{thick:.5f} {seg_len:.5f} 0.009" '
        f'material="black_tape_mat" condim="4" friction="1.0 0.02 0.005" />'
    )
objects_xml = (
    '  <body name="grasp_cube" pos="0.295 0.000 0.0148" quat="1 0 0 0">\n'
    '      <freejoint name="cube_freejoint"/>\n'
    '      <geom name="cube_geom" type="box" size="0.01475 0.0146 0.01475" material="green_cube_mat" '
    'mass="0.025" friction="1.6 0.04 0.01" condim="4" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>\n'
    '  </body>\n'
    '  <body name="black_tape" pos="0.265 -0.105 0.0" quat="1 0 0 0">\n'
    + "\n".join(ring_geoms) + "\n"
    '  </body>\n'
)
xml = re.sub(r'  <body name="grasp_cube".*?</body>\s*', objects_xml, xml, flags=re.DOTALL)

pos_actuators = """  <actuator>
    <position name="joint1" joint="joint1" kp="250" kv="12" ctrlrange="-2.9671 2.9671" forcerange="-97 97" />
    <position name="joint2" joint="joint2" kp="250" kv="12" ctrlrange="0.0 3.1416" forcerange="-97 97" />
    <position name="joint3" joint="joint3" kp="200" kv="10" ctrlrange="-3.1416 0.0" forcerange="-40 40" />
    <position name="joint4" joint="joint4" kp="120" kv="6" ctrlrange="-2.6704 2.6704" forcerange="-40 40" />
    <position name="joint5" joint="joint5" kp="120" kv="6" ctrlrange="-1.5708 1.5708" forcerange="-40 40" />
    <position name="joint6" joint="joint6" kp="100" kv="5" ctrlrange="-2.8275 2.8275" forcerange="-40 40" />
    <position name="gripper" joint="joint7" kp="400" kv="12" ctrlrange="0.0 0.03275" forcerange="-27 27" />
  </actuator>"""
xml = re.sub(r'  <actuator>.*?</actuator>', pos_actuators, xml, flags=re.DOTALL)
xml = xml.replace('actuator="joint7"', 'actuator="gripper"')

xml = re.sub(r'frictionloss="[0-9.]+"', 'frictionloss="0.02"', xml)
OUT_XML.write_text(xml, encoding="utf-8")
print("REBUILT:", OUT_XML)
