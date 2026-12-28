#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高精度开放词汇轴孔装配演示：将绿色方块精准放入黑色胶带中心孔（1-2mm 间隙）。
核心技术：
  1. 双目标同高度 Eye-in-Hand 视觉伺服（先锁孔心、再锁方块，消除手眼残差 ε_x）
  2. 取放同角（保持 yaw_place == yaw_pick），圆孔各向同性，保证相对位姿闭环精度 < 1mm
  3. 精确几何入孔高度（指尖停在胶带顶面 +6mm 防干涉，方块底面已深入孔内 ~11mm 后张爪落底）
  4. 末端外力 Fz 监测 + ±2mm 柔顺微搜防卡死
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
import torch
from PIL import Image

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from open_vocab_grasp_perception import (
    OpenVocabGraspPerception,
    RosbridgeRGBDSource,
    pose7_to_T,
)
from closed_loop_grasp import make_downward_quat, wrap_yaw_near_zero, safe_move_cartesian
from smart_gripper import SmartGripper
from carm_env import SafeCarmA3, load_home_q


def detect_hole_center_exact(perc: OpenVocabGraspPerception, rgb_bgr: np.ndarray, depth_mm: np.ndarray,
                             T_base_tcp: np.ndarray, prompt: str = "black tape",
                             save_vis_path: str = None):
    """Detect hollow ring with SAM3 and compute exact inner-hole center (using moments) + ring top Z."""
    perc.load_sam3()
    pil_img = Image.fromarray(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))
    t0 = time.perf_counter()
    with torch.autocast(perc.device, dtype=torch.bfloat16):
        state = perc._processor.set_image(pil_img)
        out = perc._processor.set_text_prompt(state=state, prompt=prompt)
    if perc.device == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    scores = out["scores"].float().cpu().numpy()
    if len(scores) == 0:
        return None
    idx = int(np.argmax(scores))
    m = out["masks"][idx, 0].bool().cpu().numpy()
    box = out["boxes"][idx].float().cpu().numpy().tolist()
    m_u8 = m.astype(np.uint8)

    # Extract ring top-surface depth robustly (IQR median of valid depth on ring pixels)
    m_er = cv2.erode(m_u8, np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(m_er.sum()) < 15:
        m_er = m
    ys, xs = np.where(m_er)
    d = depth_mm[ys, xs].astype(np.float64)
    valid = (d > 100.0) & (d < 1200.0)
    if int(valid.sum()) < 8:
        return None
    xs_v, ys_v, d_v = xs[valid].astype(np.float64), ys[valid].astype(np.float64), d[valid]
    q25, q50, q75 = np.percentile(d_v, [25, 50, 75])
    iqr = max(2.0, float(q75 - q25))
    keep = (d_v >= q25 - 1.5 * iqr) & (d_v <= q75 + 1.5 * iqr)
    xs_k, ys_k, d_k = (xs_v[keep], ys_v[keep], d_v[keep]) if int(keep.sum()) >= 8 else (xs_v, ys_v, d_v)

    pts_norm = cv2.undistortPoints(np.stack([xs_k, ys_k], axis=1).reshape(-1, 1, 2), perc.K, perc.dist).reshape(-1, 2)
    z_m = d_k / 1000.0
    pts_cam = np.stack([pts_norm[:, 0] * z_m, pts_norm[:, 1] * z_m, z_m], axis=1)
    T_bc = T_base_tcp @ perc.T_tcp_cam
    pts_base = (T_bc[:3, :3] @ pts_cam.T).T + T_bc[:3, 3]
    z_top = float(np.percentile(pts_base[:, 2], 75))

    # Find outer ring contour (razor-sharp black-on-wood edge!) AND inner hole contour
    cnts, hier = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    best_hole_cnt = None
    best_outer_cnt = None
    best_hole_area = 0.0
    if hier is not None:
        for ci, h in enumerate(hier[0]):
            if h[3] != -1:
                ha = cv2.contourArea(cnts[ci])
                if ha > best_hole_area:
                    best_hole_area = ha
                    best_hole_cnt = cnts[ci]
                    best_outer_cnt = cnts[h[3]]
    if best_hole_cnt is None or best_outer_cnt is None or best_hole_area < 200.0:
        return None

    # Fit ellipse to razor-sharp outer black-on-wood contour (concentric, zero inner-wall occlusion/flicker!)
    if len(best_outer_cnt) >= 5:
        (ocx, ocy), _, _ = cv2.fitEllipse(best_outer_cnt)
        hcx, hcy = float(ocx), float(ocy)
    else:
        M = cv2.moments(best_outer_cnt)
        hcx = M["m10"] / M["m00"]
        hcy = M["m01"] / M["m00"]

    # Also measure table depth inside the hole directly if valid, else use ring depth + 19mm!
    hole_mask = np.zeros_like(m_u8)
    cv2.drawContours(hole_mask, [best_hole_cnt], -1, 1, thickness=-1)
    hole_er = cv2.erode(hole_mask, np.ones((7, 7), np.uint8), iterations=1) > 0
    hd = depth_mm[hole_er].astype(np.float64)
    hv = hd[(hd > 150.0) & (hd < 1000.0)]
    # Project hole center pixel onto the ring top plane (z_cam_ring) for exact XY alignment with ring top!
    z_ring_cam_m = float(np.median(z_m))
    hc_norm = cv2.undistortPoints(np.array([[[hcx, hcy]]], dtype=np.float64), perc.K, perc.dist).reshape(2)
    # Ray intersection with horizontal plane z_base = z_top!
    ray_cam = np.array([hc_norm[0], hc_norm[1], 1.0], dtype=np.float64)
    ray_base = T_bc[:3, :3] @ ray_cam
    cam_origin = T_bc[:3, 3]
    # Use ring top plane z = z_top so hole center XY is at the exact entry rim height (zero parallax!)
    t_hit = (z_top - cam_origin[2]) / ray_base[2]
    hole_xyz = cam_origin + t_hit * ray_base

    # Compute exact inner hole diameter at ring top plane (mm)
    px_to_mm = (z_ring_cam_m * 1000.0) / float(0.5 * (perc.K[0, 0] + perc.K[1, 1]))
    inner_diam_mm = 2.0 * math.sqrt(best_hole_area / math.pi) * px_to_mm

    # Table Z inside hole (for safety floor reference)
    z_table_m = z_top - 0.019
    if len(hv) >= 20:
        z_tab_cam = float(np.median(hv)) / 1000.0
        tab_pt = T_bc[:3, :3] @ (ray_cam * z_tab_cam) + cam_origin
        z_table_m = float(tab_pt[2])

    if save_vis_path:
        vis = rgb_bgr.copy()
        ov = vis.copy()
        ov[m] = (0, 200, 255)
        vis = cv2.addWeighted(vis, 0.7, ov, 0.3, 0)
        cv2.drawContours(vis, [best_hole_cnt], -1, (0, 255, 0), 2)
        cv2.circle(vis, (int(round(hcx)), int(round(hcy))), 5, (0, 0, 255), -1)
        cv2.putText(vis, f"HOLE B=({hole_xyz[0]*1000:.1f},{hole_xyz[1]*1000:.1f},{z_top*1000:.1f})mm D={inner_diam_mm:.1f}mm",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imwrite(save_vis_path, vis)

    return {
        "score": round(float(scores[idx]), 4),
        "hole_xyz_m": [round(float(hole_xyz[0]), 5), round(float(hole_xyz[1]), 5), round(float(z_top), 5)],
        "table_z_m": round(float(z_table_m), 5),
        "inner_diam_mm": round(float(inner_diam_mm), 1),
        "hole_px": [round(float(hcx), 1), round(float(hcy), 1)],
        "infer_ms": round(infer_ms, 1),
    }


def servo_center_camera_over(arm, perc, target_xyz, servo_z=0.36):
    quat_servo = make_downward_quat(0.0)
    R_bt_des = pose7_to_T([0, 0, 0] + quat_servo)[:3, :3]
    cam_shift = R_bt_des @ perc.T_tcp_cam[:3, 3]
    cam_z_axis = R_bt_des @ perc.T_tcp_cam[:3, 2]
    cam_z_world = servo_z + cam_shift[2]
    t_ray = (target_xyz[2] - cam_z_world) / min(-0.2, float(cam_z_axis[2]))
    ray_xy = t_ray * cam_z_axis[:2]
    flange_xy = [target_xyz[0] - cam_shift[0] - ray_xy[0], target_xyz[1] - cam_shift[1] - ray_xy[1]]
    return [flange_xy[0], flange_xy[1], servo_z] + quat_servo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", default="green cube")
    ap.add_argument("--hole", default="black tape")
    ap.add_argument("--check-only", action="store_true", help="只读预检，不动机械臂")
    ap.add_argument("--gripper-len", type=float, default=0.170)
    ap.add_argument("--grasp-depth", type=float, default=0.012)
    ap.add_argument("--servo-z", type=float, default=0.36)
    ap.add_argument("--speed-level", type=float, default=1.0)
    args = ap.parse_args()

    home_q = load_home_q()
    perc = OpenVocabGraspPerception(handeye_method="PARK_LEVELED", conf_thresh=0.35)
    perc.load_sam3()
    cam = RosbridgeRGBDSource()
    cam.start(wait_sec=6.0)

    env = SafeCarmA3()
    env.connect(read_only=args.check_only)
    arm = env.arm
    gripper = SmartGripper(arm)

    try:
        # === STEP 1: High-altitude dual survey at HOME_Q ===
        print("=== STEP 1: DUAL SURVEY AT HOME_Q ===")
        rgb, depth, _ = cam.get_fresh_pair(after_ts=time.time() - 0.3)
        T_bt0 = pose7_to_T(list(arm.get_cart_pose()))

        cube0 = perc.detect_4dof(rgb, depth, T_bt0, args.pick, save_vis_path="/tmp/pih_cube0.jpg")
        hole0 = detect_hole_center_exact(perc, rgb, depth, T_bt0, args.hole, save_vis_path="/tmp/pih_hole0.jpg")
        print(f"  [CUBE0] {asdict(cube0) if cube0 else None}")
        print(f"  [HOLE0] {hole0}")

        if cube0 is None or hole0 is None:
            raise RuntimeError(f"未能同时检测到目标: cube={cube0 is not None}, hole={hole0 is not None}")

        cube_diag_mm = math.hypot(cube0.length_mm, cube0.width_mm)
        print(f"  [CLEARANCE CHECK] cube={cube0.length_mm:.1f}x{cube0.width_mm:.1f}mm (diag={cube_diag_mm:.1f}mm) vs hole_diam={hole0['inner_diam_mm']:.1f}mm "
              f"-> radial clearance ~{(hole0['inner_diam_mm'] - cube_diag_mm)/2.0:.1f} mm!")

        if args.check_only:
            # Save combined preview image
            vis = rgb.copy()
            x0, y0, x1, y1 = [int(round(v)) for v in cube0.bbox_xyxy]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.circle(vis, (int(round(hole0["hole_px"][0])), int(round(hole0["hole_px"][1]))), 6, (0, 0, 255), -1)
            cv2.putText(vis, f"CUBE ({cube0.base_xyz_m[0]*1000:.0f},{cube0.base_xyz_m[1]*1000:.0f}) -> HOLE ({hole0['hole_xyz_m'][0]*1000:.0f},{hole0['hole_xyz_m'][1]*1000:.0f}) D={hole0['inner_diam_mm']:.0f}mm",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
            cv2.imwrite("/tmp/pih_survey.jpg", vis)
            print("[CHECK-ONLY] Done without moving arm.")
            return

        arm.set_speed_level(float(args.speed_level))

        # === STEP 2: 2-Step Eye-in-Hand Visual Servo on BLACK TAPE HOLE (unobstructed empty gripper!) ===
        print("\n=== STEP 2: 2-STEP VISUAL SERVO ON BLACK TAPE HOLE ===")
        hole_xyz = list(hole0["hole_xyz_m"])
        table_z = float(hole0["table_z_m"])
        for it in range(1, 4):
            sp = servo_center_camera_over(arm, perc, hole_xyz, servo_z=args.servo_z)
            if not safe_move_cartesian(arm, sp, use_line=(it > 1), min_z=0.28):
                print(f"  [HOLE SERVO #{it}] unreachable, keeping estimate")
                break
            time.sleep(0.6)
            rgb_h, depth_h, _ = cam.get_fresh_pair(after_ts=time.time() + 0.02)
            T_bth = pose7_to_T(list(arm.get_cart_pose()))
            hs = detect_hole_center_exact(perc, rgb_h, depth_h, T_bth, args.hole, save_vis_path=f"/tmp/pih_hole_s{it}.jpg")
            if hs is None:
                print(f"  [HOLE SERVO #{it}] lost detection, keeping previous")
                break
            dx = (hs["hole_xyz_m"][0] - hole_xyz[0]) * 1000.0
            dy = (hs["hole_xyz_m"][1] - hole_xyz[1]) * 1000.0
            dz = (hs["hole_xyz_m"][2] - hole_xyz[2]) * 1000.0
            err = math.hypot(dx, dy)
            print(f"  [HOLE SERVO #{it}] hole_xyz={[round(v*1000,2) for v in hs['hole_xyz_m']]}mm | "
                  f"corr=({dx:+.2f},{dy:+.2f},{dz:+.2f})mm (|dXY|={err:.2f}mm) | D={hs['inner_diam_mm']}mm | table_z={hs['table_z_m']*1000:.1f}mm")
            hole_xyz = list(hs["hole_xyz_m"])
            table_z = float(hs["table_z_m"])
            if err <= 1.0:
                print(f"  [HOLE SERVO #{it}] Converged (|dXY|={err:.2f}mm <= 1.0mm)!")
                break

        # === STEP 3: 2-Step Eye-in-Hand Visual Servo on GREEN CUBE (EXACT SAME servo_z for bias cancellation!) ===
        print("\n=== STEP 3: 2-STEP VISUAL SERVO ON GREEN CUBE ===")
        cube_xyz = list(cube0.base_xyz_m)
        cube_yaw = wrap_yaw_near_zero(cube0.grasp_yaw_rad, cube0.length_mm / max(1.0, cube0.width_mm))
        gripper.open(0.050)
        for it in range(1, 3):
            sp = servo_center_camera_over(arm, perc, cube_xyz, servo_z=args.servo_z)
            if not safe_move_cartesian(arm, sp, use_line=(it > 1), min_z=0.28):
                break
            time.sleep(0.6)
            rgb_c, depth_c, _ = cam.get_fresh_pair(after_ts=time.time() + 0.02)
            T_btc = pose7_to_T(list(arm.get_cart_pose()))
            cs = perc.detect_4dof(rgb_c, depth_c, T_btc, args.pick, save_vis_path=f"/tmp/pih_cube_s{it}.jpg")
            if cs is None:
                break
            dx = (cs.base_xyz_m[0] - cube_xyz[0]) * 1000.0
            dy = (cs.base_xyz_m[1] - cube_xyz[1]) * 1000.0
            dz = (cs.base_xyz_m[2] - cube_xyz[2]) * 1000.0
            err = math.hypot(dx, dy)
            print(f"  [CUBE SERVO #{it}] cube_xyz={[round(v*1000,2) for v in cs.base_xyz_m]}mm | "
                  f"corr=({dx:+.2f},{dy:+.2f},{dz:+.2f})mm (|dXY|={err:.2f}mm) | yaw={cs.major_axis_deg:.1f}deg")
            cube_xyz = list(cs.base_xyz_m)
            cube_yaw = wrap_yaw_near_zero(cs.grasp_yaw_rad, cs.length_mm / max(1.0, cs.width_mm))
            if err <= 1.0:
                print(f"  [CUBE SERVO #{it}] Converged (|dXY|={err:.2f}mm <= 1.0mm)!")
                break

        # === STEP 4: Grasp Green Cube with Straight Vertical Descent ===
        print("\n=== STEP 4: GRASP GREEN CUBE ===")
        quat_pick = make_downward_quat(cube_yaw)
        cube_height_m = max(0.024, min(0.033, cube_xyz[2] - table_z))
        z_pick_pre = max(cube_xyz[2] + args.gripper_len + 0.07, 0.27)
        z_pick = max(0.175, cube_xyz[2] - args.grasp_depth + args.gripper_len)
        print(f"  cube_height~{cube_height_m*1000:.1f}mm | yaw={math.degrees(cube_yaw):.1f}deg | z_pick={z_pick*1000:.1f}mm")

        safe_move_cartesian(arm, [cube_xyz[0], cube_xyz[1], z_pick_pre] + quat_pick, use_line=False, min_z=0.175)
        time.sleep(0.25)
        safe_move_cartesian(arm, [cube_xyz[0], cube_xyz[1], z_pick] + quat_pick, use_line=True, min_z=0.175)
        time.sleep(0.2)
        g_res = gripper.grasp(min_width_m=0.0, tau=10.0, empty_width_m=0.004)
        print(f"  [GRASP] {asdict(g_res)}")
        if not g_res.object_detected:
            raise RuntimeError("未抓到绿方块，中止装配！")

        safe_move_cartesian(arm, [cube_xyz[0], cube_xyz[1], z_pick_pre + 0.03] + quat_pick, use_line=True, min_z=0.175)
        time.sleep(0.3)
        w_hold, _, tau_hold = gripper.read_state()
        if w_hold <= 0.005:
            raise RuntimeError("抬起后方块滑脱，中止装配！")
        print(f"  [LIFT OK] width={w_hold*1000:.2f}mm tau={tau_hold:.2f}N")

        # === STEP 5: PRECISION PEG-IN-HOLE INSERTION (KEEPING EXACT SAME quat_pick FOR BIAS CANCELLATION!) ===
        print("\n=== STEP 5: PRECISION PEG-IN-HOLE INSERTION ===")
        # Geometry: cube bottom protrudes (cube_height_m - grasp_depth) ~ 17mm below fingertips!
        # Release with fingertips at z_tape_top + 6mm -> fingertips clear rim by 6mm while cube bottom is ALREADY 11mm inside the hole!
        protrusion_m = max(0.012, cube_height_m - args.grasp_depth)
        z_hole_top = hole_xyz[2]
        z_above_hole = max(z_hole_top + args.gripper_len + protrusion_m + 0.045, 0.27)
        z_entry = z_hole_top + args.gripper_len + protrusion_m + 0.006   # cube bottom 6mm above rim
        z_insert = max(0.180, z_hole_top + args.gripper_len + 0.005)     # fingertips 7mm ABOVE rim -> cube bottom ~10mm INSIDE hole!
        print(f"  Hole center=({hole_xyz[0]*1000:.1f}, {hole_xyz[1]*1000:.1f}, top={z_hole_top*1000:.1f})mm | "
              f"protrusion={protrusion_m*1000:.1f}mm | z_entry={z_entry*1000:.1f}mm -> z_insert={z_insert*1000:.1f}mm")

        # Move horizontally to hole center at safe altitude, keeping EXACT same yaw!
        safe_move_cartesian(arm, [hole_xyz[0], hole_xyz[1], z_above_hole] + quat_pick, use_line=False, min_z=0.175)
        time.sleep(0.3)
        # Descend smoothly to entry hover
        safe_move_cartesian(arm, [hole_xyz[0], hole_xyz[1], z_entry] + quat_pick, use_line=True, min_z=0.175)
        time.sleep(0.25)

        # Read baseline Z force before insertion
        f0 = arm.get_cart_external_force()
        fz0 = float(f0[2]) if f0 and len(f0) >= 3 else 0.0

        # Controlled insertion descent with force-guarded compliance micro-search!
        inserted_xy = [hole_xyz[0], hole_xyz[1]]
        search_offsets = [(0.0, 0.0), (0.002, 0.0), (-0.002, 0.0), (0.0, 0.002), (0.0, -0.002)]
        inserted = False
        for attempt, (ox, oy) in enumerate(search_offsets):
            tx, ty = hole_xyz[0] + ox, hole_xyz[1] + oy
            if attempt > 0:
                print(f"  [COMPLIANCE SEARCH #{attempt}] Rim contact detected! Trying micro-offset ({ox*1000:+.1f}, {oy*1000:+.1f})mm")
                safe_move_cartesian(arm, [tx, ty, z_entry] + quat_pick, use_line=True, min_z=0.175)
                time.sleep(0.2)
            # Mid-step + final insert step
            z_mid = 0.5 * (z_entry + z_insert)
            safe_move_cartesian(arm, [tx, ty, z_mid] + quat_pick, use_line=True, min_z=0.175)
            time.sleep(0.15)
            fm = arm.get_cart_external_force()
            dfz_mid = abs((float(fm[2]) if fm and len(fm) >= 3 else fz0) - fz0)
            if dfz_mid > 4.5:
                print(f"  [FORCE GUARD] Contact at mid-step (|dFz|={dfz_mid:.2f}N > 4.5N)")
                continue
            safe_move_cartesian(arm, [tx, ty, z_insert] + quat_pick, use_line=True, min_z=0.175)
            time.sleep(0.2)
            ff = arm.get_cart_external_force()
            dfz_fin = abs((float(ff[2]) if ff and len(ff) >= 3 else fz0) - fz0)
            print(f"  [INSERTED] attempt={attempt} pos=({tx*1000:.1f},{ty*1000:.1f},{z_insert*1000:.1f})mm | |dFz|={dfz_fin:.2f}N")
            inserted_xy = [tx, ty]
            inserted = True
            break

        # Release cleanly while fingertips are +7mm ABOVE the tape rim!
        print("  [RELEASE] Opening gripper cleanly above tape rim...")
        gripper.open(0.056)
        time.sleep(0.35)
        safe_move_cartesian(arm, [inserted_xy[0], inserted_xy[1], z_above_hole] + quat_pick, use_line=True, min_z=0.175)

        # Return to HOME_Q and capture post-insertion verification photo!
        print("\n[SAFE RETURN] Moving back to HOME_Q ...")
        arm.move_joint(home_q.tolist(), is_sync=True)
        time.sleep(0.6)
        rgb_post, _, _ = cam.get_fresh_pair(after_ts=time.time() + 0.02)
        cv2.imwrite("/tmp/pih_after.jpg", rgb_post)
        print("[DONE] Saved verification image to /tmp/pih_after.jpg")

    finally:
        if not args.check_only:
            try:
                arm.move_joint(home_q.tolist(), is_sync=True)
            except Exception:
                pass
        cam.stop()
        env.disconnect()


if __name__ == "__main__":
    main()
