#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A 方案：SAM3 开放词汇 4-DoF 感知 + Eye-in-Hand 两步视觉伺服闭环 + move_line_pose 垂直下压 + SmartGripper 力控抓取。
运行环境: ~/miniconda3/envs/sam3/bin/python
安全保护：
  - speed_level = 1.0（最慢安全速度）
  - 法兰硬下限 flange_z_min = 0.155 m（严禁撞桌）
  - 支持 --mode hover（先停在物体上方 +25mm 核验对中精度与夹爪长度，再切换 --mode grasp）
  - try/finally 保证任何异常或结束后安全抬起并回到 HOME_Q
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict

import cv2
import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from open_vocab_grasp_perception import (
    OpenVocabGraspPerception,
    RosbridgeRGBDSource,
    pose7_to_T,
)
from smart_gripper import SmartGripper
from carm_env import SafeCarmA3, load_home_q, A3_LIMIT_LOWER, A3_LIMIT_UPPER


def make_downward_quat(yaw_rad: float) -> list:
    """Top-down flange orientation: tool +Z pointing straight down (-Z_base), rotated by yaw_rad around Z_base.
    Matches HOME_Q convention: Rx(pi) then Rz(yaw) -> qx=cos(yaw/2), qy=sin(yaw/2), qz=0, qw=0 (or Rz(yaw)@Rx(pi)).
    Let's verify: R = Rz(yaw) @ Rx(pi) has column 2 = [0, 0, -1], column 0 = [cos(yaw), sin(yaw), 0].
    """
    hy = yaw_rad / 2.0
    # Rz(yaw) * Rx(pi): q = [0, 0, sin(hy), cos(hy)] * [1, 0, 0, 0] = [cos(hy), sin(hy), 0, 0]
    return [float(math.cos(hy)), float(math.sin(hy)), 0.0, 0.0]


def wrap_yaw_near_zero(yaw_rad: float, aspect_ratio: float = 2.0) -> float:
    if aspect_ratio < 1.18:
        return float(((yaw_rad + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    return float(((yaw_rad + math.pi / 2.0) % math.pi) - math.pi / 2.0)


def safe_move_cartesian(arm, target_pose7: list, use_line: bool = True, min_z: float = 0.155) -> bool:
    x, y, z = target_pose7[:3]
    if z < min_z:
        raise ValueError(f"SAFETY ABORT: target flange z={z:.4f}m < min_z={min_z:.4f}m")
    if not (0.10 <= x <= 0.40 and -0.24 <= y <= 0.24):
        raise ValueError(f"SAFETY ABORT: target xy=({x:.3f}, {y:.3f}) out of safe workspace")

    cur_q = list(arm.get_joint_pos())
    ik_q = [0.0] * 6
    rc_ik = arm.inverse_kine(1, target_pose7, cur_q, ik_q)
    if rc_ik != 1:
        print(f"  [WARN] IK failed for target {[round(v,4) for v in target_pose7[:3]]}, rc={rc_ik}")
        return False
    if not all(A3_LIMIT_LOWER[i] + 0.05 <= ik_q[i] <= A3_LIMIT_UPPER[i] - 0.05 for i in range(6)):
        print(f"  [WARN] IK solution near joint limits: {[round(v,3) for v in ik_q]}")
        return False

    if use_line:
        rc = arm.move_line_pose(target_pose7, is_sync=True)
        if rc == 1:
            return True
        print(f"  [INFO] move_line_pose rc={rc}, falling back to move_joint(ik_q)")
    rc2 = arm.move_joint([float(v) for v in ik_q], is_sync=True)
    return rc2 == 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="green cube", help="开放词汇文本提示，如 'green cube', 'blue pen', 'bottle'")
    ap.add_argument("--mode", choices=["perceive", "hover", "grasp"], default="hover",
                    help="perceive=只读感知; hover=视觉伺服后悬停在物体上方; grasp=完整闭环抓取+抬起")
    ap.add_argument("--gripper-len", type=float, default=0.155, help="法兰到夹爪指尖的 Z 轴长度(m)，默认 0.155")
    ap.add_argument("--grasp-depth", type=float, default=0.014, help="夹爪指尖深入物体顶面以下的深度(m)")
    ap.add_argument("--hover-clearance", type=float, default=0.030, help="hover 模式指尖距物体顶面的安全余量(m)")
    ap.add_argument("--hover-hold", type=float, default=8.0, help="hover 模式悬停停留秒数")
    ap.add_argument("--flange-z-min", type=float, default=0.155, help="法兰绝对最低安全保护高度(m)")
    ap.add_argument("--servo-iters", type=int, default=2, help="Eye-in-Hand 近距视觉伺服纠偏轮数")
    ap.add_argument("--servo-tol-mm", type=float, default=2.5, help="视觉伺服收敛阈值(mm)")
    ap.add_argument("--yaw-offset-deg", type=float, default=0.0, help="夹爪开合方向相对法兰 X 轴的固定偏置角(deg)")
    ap.add_argument("--grasp-offset-x", type=float, default=0.0, help="最终抓取 X 微调偏置(m)")
    ap.add_argument("--grasp-offset-y", type=float, default=0.0, help="最终抓取 Y 微调偏置(m)")
    ap.add_argument("--place-back", action="store_true", help="抓起验证后轻放回原位")
    ap.add_argument("--speed-level", type=float, default=1.0)
    ap.add_argument("--log-json", default=os.path.expanduser("~/carm_act_lab/last_grasp_run.json"))
    args = ap.parse_args()

    home_q = load_home_q()
    perc = OpenVocabGraspPerception(handeye_method="PARK_LEVELED")
    perc.load_sam3()

    cam = RosbridgeRGBDSource()
    cam.start(wait_sec=6.0)

    env = SafeCarmA3()
    env.connect(read_only=(args.mode == "perceive"))
    arm = env.arm
    gripper = SmartGripper(arm)

    report = {"prompt": args.prompt, "mode": args.mode, "stages": [], "success": False}

    try:
        if args.mode != "perceive":
            arm.set_speed_level(float(args.speed_level))

        # === STAGE 1: Initial high-altitude detection at current pose (HOME_Q) ===
        print(f"\n=== STAGE 1: OPEN-VOCAB DETECTION (prompt={args.prompt!r}) ===")
        rgb, depth, dt = cam.get_fresh_pair(after_ts=time.time() - 0.3)
        p7_init = list(arm.get_cart_pose())
        t0 = perc.detect_4dof(rgb, depth, pose7_to_T(p7_init), args.prompt,
                              save_vis_path="/tmp/plan_a_stage1.jpg")
        if t0 is None:
            raise RuntimeError(f"Stage 1 未检测到目标 {args.prompt!r}")
        print(f"  [STAGE 1] base_xyz={[round(v*1000,1) for v in t0.base_xyz_m]} mm | "
              f"OBB={t0.length_mm:.1f}x{t0.width_mm:.1f} mm | yaw={t0.major_axis_deg:.1f} deg | "
              f"score={t0.score:.3f} | infer={t0.infer_ms:.0f} ms")
        report["stages"].append({"stage": "stage1_high", "target": asdict(t0)})

        if t0.width_mm > 58.0:
            print(f"  [WARN] 估计物体宽度 {t0.width_mm:.1f}mm 接近/超过夹爪最大开口 65.5mm！")

        if args.mode == "perceive":
            report["success"] = True
            return

        # === STAGE 2: Eye-in-Hand Visual Servoing Close-Range Alignment ===
        # Remember camera is offset by ~+99mm in flange X! To keep object in camera FOV during visual servo,
        # stage 2a hovers at z_servo = 0.29m with camera centered over target, then refines exact target XYZ!
        print("\n=== STAGE 2: EYE-IN-HAND VISUAL SERVO REFINEMENT ===")
        cur_xyz = list(t0.base_xyz_m)
        cur_yaw = wrap_yaw_near_zero(t0.grasp_yaw_rad + math.radians(args.yaw_offset_deg), t0.length_mm / max(1.0, t0.width_mm))
        cur_width_mm = t0.width_mm
        cur_grasp_mode = t0.grasp_mode
        cur_rim_offset_m = t0.rim_offset_m
        if cur_grasp_mode == 'ring_rim':
            print(f'  [RING RIM MODE] outer_diam={t0.length_mm:.1f}mm > 56mm -> pinching rim wall={t0.rim_wall_mm:.1f}mm at r_mid={t0.rim_offset_m*1000:.1f}mm!')

        # Pre-open gripper safely before descending
        open_w = min(0.062, max(0.042, cur_width_mm / 1000.0 + 0.022))
        g_open = gripper.open(open_w)
        print(f"  [GRIPPER OPEN] {g_open.status} -> {g_open.actual_width_m*1000:.1f} mm")

        # Servo viewpoints: move camera directly over target at z_flange ~ 0.30m (camera ~23cm above table,
        # so arm is already in grasp neighborhood AND object stays dead-center in wrist camera FOV!)
        cam_x_off = perc.T_tcp_cam[0, 3]  # ~+0.099 m along flange X
        for it in range(1, args.servo_iters + 1):
            # Position flange so camera optical center sits directly over target (x - cam_x_off*cos(yaw) ...)
            quat_servo = make_downward_quat(0.0)
            servo_z = max(cur_xyz[2] + args.gripper_len + 0.17, 0.36)
            # Flange X points backward when Rx(pi) -> let's compute exact flange XY that puts camera over cur_xyz!
            # Under make_downward_quat(0): R_base_tcp = diag(1, -1, -1), so cam_pos = tcp_pos + [cam_x, -cam_y, -cam_z]
            R_bt_des = pose7_to_T([0, 0, 0] + quat_servo)[:3, :3]
            cam_shift_base = R_bt_des @ perc.T_tcp_cam[:3, 3]
            cam_z_axis = R_bt_des @ perc.T_tcp_cam[:3, 2]
            cam_z_world = servo_z + cam_shift_base[2]
            t_ray = (cur_xyz[2] - cam_z_world) / min(-0.2, float(cam_z_axis[2]))
            ray_xy = t_ray * cam_z_axis[:2]
            flange_xy = [cur_xyz[0] - cam_shift_base[0] - ray_xy[0], cur_xyz[1] - cam_shift_base[1] - ray_xy[1]]
            servo_pose = [flange_xy[0], flange_xy[1], servo_z] + quat_servo
            ok = safe_move_cartesian(arm, servo_pose, use_line=(it > 1), min_z=0.24)
            if not ok:
                print(f"  [SERVO #{it}] Move skipped (unreachable), using latest estimate.")
                break
            time.sleep(0.55)
            rgb_s, depth_s, _ = cam.get_fresh_pair(after_ts=time.time() + 0.02)
            p7_s = list(arm.get_cart_pose())
            ts = perc.detect_4dof(rgb_s, depth_s, pose7_to_T(p7_s), args.prompt,
                                  save_vis_path=f"/tmp/plan_a_servo{it}.jpg")
            if ts is None:
                nz = depth_s[depth_s > 0]
                cv2.imwrite(f"/tmp/plan_a_servo{it}_raw.jpg", rgb_s)
                print(f"  [SERVO #{it}] Lost detection! depth_valid={100*len(nz)/depth_s.size:.1f}% min={nz.min() if len(nz) else 0} med={float(np.median(nz)) if len(nz) else 0:.1f}mm")
                break
            dx_mm = (ts.base_xyz_m[0] - cur_xyz[0]) * 1000.0
            dy_mm = (ts.base_xyz_m[1] - cur_xyz[1]) * 1000.0
            dz_mm = (ts.base_xyz_m[2] - cur_xyz[2]) * 1000.0
            err_xy = math.hypot(dx_mm, dy_mm)
            print(f"  [SERVO #{it}] close_xyz={[round(v*1000,1) for v in ts.base_xyz_m]} mm | "
                  f"correction=({dx_mm:+.1f}, {dy_mm:+.1f}, {dz_mm:+.1f}) mm (|dXY|={err_xy:.1f} mm) | "
                  f"OBB={ts.length_mm:.1f}x{ts.width_mm:.1f} mm yaw={ts.major_axis_deg:.1f} deg")
            report["stages"].append({
                "stage": f"servo_{it}",
                "correction_mm": [round(dx_mm, 2), round(dy_mm, 2), round(dz_mm, 2)],
                "err_xy_mm": round(err_xy, 2),
                "target": asdict(ts),
            })
            cur_xyz = list(ts.base_xyz_m)
            cur_yaw = wrap_yaw_near_zero(ts.grasp_yaw_rad + math.radians(args.yaw_offset_deg), ts.length_mm / max(1.0, ts.width_mm))
            cur_width_mm = ts.width_mm
            cur_grasp_mode = ts.grasp_mode
            cur_rim_offset_m = ts.rim_offset_m
            if err_xy <= args.servo_tol_mm:
                print(f"  [SERVO #{it}] Converged (|dXY|={err_xy:.1f} mm <= {args.servo_tol_mm} mm)!")
                break

        # === STAGE 3: Align Flange Directly Above Target & Straight Vertical Descent ===
        if cur_grasp_mode == "ring_rim" and cur_rim_offset_m > 0.005:
            # Shift toward workspace center (y=0) along gripper jaw-opening axis (Base Y) by r_mid
            # so one finger drops cleanly into the center hole and the other outside the rim!
            shift_sign = 1.0 if cur_xyz[1] <= 0.0 else -1.0
            rim_dy = shift_sign * cur_rim_offset_m
            print(f"  [RIM SHIFT] Shifting target Y by {rim_dy*1000:+.1f} mm (ring center -> rim wall midpoint, yaw=0)")
            cur_xyz = [cur_xyz[0] + args.grasp_offset_x, cur_xyz[1] + rim_dy + args.grasp_offset_y, cur_xyz[2]]
            cur_yaw = 0.0
            # Re-adjust gripper opening for crisp rim capture (wall + 28mm -> ~40mm)
            rim_open_w = min(0.052, max(0.036, cur_width_mm / 1000.0 + 0.028))
            gripper.open(rim_open_w)
        else:
            cur_xyz = [cur_xyz[0] + args.grasp_offset_x, cur_xyz[1] + args.grasp_offset_y, cur_xyz[2]]
        quat_grasp = make_downward_quat(cur_yaw)
        z_pre = max(cur_xyz[2] + args.gripper_len + 0.08, 0.25)
        z_hover = max(args.flange_z_min + 0.02, cur_xyz[2] + args.gripper_len + args.hover_clearance)
        z_grasp = max(args.flange_z_min, cur_xyz[2] - args.grasp_depth + args.gripper_len)

        print(f"\n=== STAGE 3: PRE-GRASP & VERTICAL DESCENT (mode={args.mode}) ===")
        print(f"  Target XYZ={[round(v*1000,1) for v in cur_xyz]} mm | yaw={math.degrees(cur_yaw):.1f} deg | "
              f"z_pre={z_pre*1000:.1f} mm -> z_hover={z_hover*1000:.1f} mm -> z_grasp={z_grasp*1000:.1f} mm")

        pre_pose = [cur_xyz[0], cur_xyz[1], z_pre] + quat_grasp
        if not safe_move_cartesian(arm, pre_pose, use_line=False, min_z=args.flange_z_min):
            raise RuntimeError("Pre-grasp pose unreachable")
        time.sleep(0.3)

        if args.mode == "hover":
            hover_pose = [cur_xyz[0], cur_xyz[1], z_hover] + quat_grasp
            if not safe_move_cartesian(arm, hover_pose, use_line=True, min_z=args.flange_z_min):
                raise RuntimeError("Hover descent failed")
            p_act = list(arm.get_cart_pose())
            print(f"  [HOVER REACHED] actual_flange_xyz={[round(v*1000,1) for v in p_act[:3]]} mm "
                  f"(holding {args.hover_hold:.0f}s for visual check, then lifting back to HOME_Q)")
            report["stages"].append({"stage": "hover", "actual_flange_xyz_m": [round(v, 5) for v in p_act[:3]]})
            time.sleep(args.hover_hold)
            safe_move_cartesian(arm, pre_pose, use_line=True, min_z=args.flange_z_min)
            report["success"] = True
            return

        # Full grasp descent via Cartesian straight line!
        grasp_pose = [cur_xyz[0], cur_xyz[1], z_grasp] + quat_grasp
        if not safe_move_cartesian(arm, grasp_pose, use_line=True, min_z=args.flange_z_min):
            raise RuntimeError("Cartesian grasp descent failed")
        time.sleep(0.2)

        # Smart torque+stall grasp
        g_res = gripper.grasp(min_width_m=0.0, tau=10.0, empty_width_m=0.004)
        print(f"  [SMART GRASP] {asdict(g_res)}")
        report["stages"].append({"stage": "grasp", "gripper": asdict(g_res)})

        # === STAGE 4: Vertical Lift & Retention Check ===
        print("\n=== STAGE 4: VERTICAL LIFT & RETENTION CHECK ===")
        lift_pose = [cur_xyz[0], cur_xyz[1], z_pre + 0.04] + quat_grasp
        safe_move_cartesian(arm, lift_pose, use_line=True, min_z=args.flange_z_min)
        time.sleep(0.4)
        pos_after, _, tau_after = gripper.read_state()
        retained = g_res.object_detected and (pos_after > 0.005)
        print(f"  [RETENTION] retained={retained} | width={pos_after*1000:.2f} mm | hold_tau={tau_after:.2f} N")
        report["stages"].append({
            "stage": "lift_check",
            "retained": retained,
            "width_mm": round(pos_after * 1000.0, 2),
            "hold_tau": round(tau_after, 3),
        })
        report["success"] = bool(retained)

        if args.place_back and retained:
            print("  [PLACE BACK] Gently returning object to original spot...")
            safe_move_cartesian(arm, [cur_xyz[0], cur_xyz[1], z_grasp + 0.003] + quat_grasp,
                                use_line=True, min_z=args.flange_z_min)
            gripper.open(open_w)
            safe_move_cartesian(arm, lift_pose, use_line=True, min_z=args.flange_z_min)

    finally:
        if args.mode != "perceive":
            try:
                print("\n[SAFE RETURN] Moving back to HOME_Q ...")
                arm.move_joint(home_q.tolist(), is_sync=True)
            except Exception as e:
                print(f"[WARN] Return HOME_Q error: {e}")
        with open(args.log_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[LOG SAVED] {args.log_json} (success={report['success']})")
        cam.stop()
        env.disconnect()


if __name__ == "__main__":
    main()
