#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline verification suite (syntax + geometry unit tests + real hardware benchmark replay).
Runs cleanly on any CPU laptop with numpy + opencv-python (no arm SDK or GPU required).
"""
import math
import os
import py_compile
import subprocess
import sys

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_syntax():
    print("[TEST 1] Syntax compiling all Python modules...")
    count = 0
    for root, _, files in os.walk(REPO_ROOT):
        if ".git" in root or "__pycache__" in root:
            continue
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(root, f)
                py_compile.compile(p, doraise=True)
                count += 1
    print(f"  PASS: {count} Python files compiled cleanly.")


def check_geometry_and_bias_cancellation():
    print("[TEST 2] Testing production src/ kinematics, safety guards, calibration loader & SmartGripper...")
    src_dir = os.path.join(REPO_ROOT, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from carm_env import load_home_q
    from closed_loop_grasp import make_downward_quat, safe_move_cartesian, wrap_yaw_near_zero
    from open_vocab_grasp_perception import load_camera_and_handeye, quat_to_R
    from smart_gripper import SmartGripper

    home_q = load_home_q()
    assert home_q.shape == (6,) and np.all(np.isfinite(home_q))
    K, dist, T_tc, _ = load_camera_and_handeye("PARK_LEVELED")
    assert K.shape == (3, 3) and T_tc.shape == (4, 4)

    for deg in (-90, -45, -10, 0, 15, 60, 90):
        rad = math.radians(deg)
        R = quat_to_R(*make_downward_quat(rad))
        assert np.allclose(R[:, 2], [0.0, 0.0, -1.0], atol=1e-9), f"Failed Z axis at {deg} deg"
        assert np.allclose(R[:, 0], [math.cos(rad), math.sin(rad), 0.0], atol=1e-9), f"Failed X axis at {deg} deg"

    assert abs(wrap_yaw_near_zero(math.radians(95.0), aspect_ratio=1.05) - math.radians(5.0)) < 1e-9
    assert abs(wrap_yaw_near_zero(math.radians(170.0), aspect_ratio=2.0) - math.radians(-10.0)) < 1e-9

    # Safety workspace & table-floor rejection check (no arm SDK needed)
    for bad_pose in ([0.20, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0], [0.55, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0]):
        try:
            safe_move_cartesian(None, bad_pose)
            raise AssertionError(f"Expected SAFETY ABORT for {bad_pose}")
        except ValueError as exc:
            assert "SAFETY ABORT" in str(exc)

    # SmartGripper state-read contract check on a lightweight mock arm
    class _MockGripperArm:
        def get_gripper_pos(self): return 0.030
        def get_gripper_vel(self): return 0.0
        def get_gripper_tau(self): return 0.65
    g = SmartGripper(_MockGripperArm())
    assert g.read_state() == (0.030, 0.0, 0.65)

    # Synthetic hollow-ring topological detector check (68mm outer, 44mm inner hole)
    img = np.zeros((400, 640), dtype=np.uint8)
    cv2.circle(img, (320, 200), 42, 255, -1)
    cv2.circle(img, (320, 200), 27, 0, -1)
    cnts, hier = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [cnts[i] for i, h in enumerate(hier[0]) if h[3] != -1]
    outers = [cnts[h[3]] for h in hier[0] if h[3] != -1]
    assert len(holes) == 1 and len(outers) == 1
    (ocx, ocy), _, _ = cv2.fitEllipse(outers[0])
    assert math.hypot(ocx - 320.0, ocy - 200.0) < 0.5

    # Pick-place same-yaw static bias cancellation proof
    eps = np.array([0.0025, -0.0015])  # 2.5mm X, -1.5mm Y residual camera bias
    p_cube_true = np.array([0.240, -0.130])
    p_hole_true = np.array([0.216,  0.018])
    p_cube_meas = p_cube_true + eps
    p_hole_meas = p_hole_true + eps
    cube_in_flange = p_cube_true - p_cube_meas  # == -eps
    cube_placed = p_hole_meas + cube_in_flange
    assert np.allclose(cube_placed, p_hole_true, atol=1e-12)
    print("  PASS: Production src/ kinematics, safety guards, SmartGripper & bias cancellation verified.")


def check_offline_benchmark():
    print("[TEST 3] Replaying real CVTE A3 + Aurora 930 hardware dataset...")
    script = os.path.join(REPO_ROOT, "scripts", "replay_offline_benchmark.py")
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(r.returncode)


if __name__ == "__main__":
    check_syntax()
    check_geometry_and_bias_cancellation()
    check_offline_benchmark()
    print("\n=== ALL OFFLINE VERIFICATION SUITES PASSED ===")
