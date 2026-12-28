#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVTE CARM A3 + Aurora 930 Eye-in-Hand (AX=XB + Joint Nonlinear BA) 自动标定工具。
默认将标定数据写入仓库 data/ 目录，不修改系统生产配置。
"""
import argparse
import json
import math
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carm_env import CameraSource, SafeCarmA3, load_home_q, A3_LIMIT_LOWER, A3_LIMIT_UPPER

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAML_PATH = os.environ.get("LEGACY_HAND_EYE_YAML", "")
OUT_JSON = os.environ.get("CARM_HAND_EYE_JSON", os.path.join(_REPO_ROOT, "data", "hand_eye_calib.json"))
OUT_NPZ = os.environ.get("CARM_HAND_EYE_NPZ", os.path.join(_REPO_ROOT, "data", "hand_eye_samples.npz"))


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)


def R_to_quat(R: np.ndarray) -> List[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return [float(qx), float(qy), float(qz), float(qw)]


def pose7_to_T(p7) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_R(float(p7[3]), float(p7[4]), float(p7[5]), float(p7[6]))
    T[:3, 3] = np.asarray(p7[:3], dtype=np.float64)
    return T


def T_to_pose7(T: np.ndarray) -> List[float]:
    q = R_to_quat(T[:3, :3])
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), q[0], q[1], q[2], q[3]]


def euler_zyx_to_T(pose6_mm_rad) -> np.ndarray:
    """Matches PointCloudGenerator.pose_to_matrix: R = Rz(rz) @ Ry(ry) @ Rx(rx), t in meters."""
    x, y, z, rx, ry, rz = [float(v) for v in pose6_mm_rad]
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [x / 1000.0, y / 1000.0, z / 1000.0]
    return T


def T_to_euler_zyx_mm_rad(T: np.ndarray) -> List[float]:
    R = T[:3, :3]
    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    if sy > 1e-6:
        rx = math.atan2(R[2, 1], R[2, 2])
        ry = math.atan2(-R[2, 0], sy)
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        ry = math.atan2(-R[2, 0], sy)
        rz = 0.0
    return [float(T[0, 3] * 1000.0), float(T[1, 3] * 1000.0), float(T[2, 3] * 1000.0),
            float(rx), float(ry), float(rz)]


def make_objp(cols: int, rows: int, square_m: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), dtype=np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return objp


def detect_chessboard_consistent(
    gray: np.ndarray,
    pattern: Tuple[int, int],
    objp: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_cam_board_pred: np.ndarray = None,
):
    """Detect chessboard corners with SB subpixel accuracy & guard against 180-deg flip."""
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ret, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
    if not ret or corners is None or len(corners) != len(objp):
        return False, None
    corners = corners.reshape(-1, 2).astype(np.float64)

    if T_cam_board_pred is not None:
        rvec_p, _ = cv2.Rodrigues(T_cam_board_pred[:3, :3])
        tvec_p = T_cam_board_pred[:3, 3].reshape(3, 1)
        proj, _ = cv2.projectPoints(objp, rvec_p, tvec_p, K, dist)
        proj = proj.reshape(-1, 2)
        err_fwd = float(np.mean(np.linalg.norm(corners - proj, axis=1)))
        err_rev = float(np.mean(np.linalg.norm(corners[::-1] - proj, axis=1)))
        if err_rev < err_fwd:
            corners = corners[::-1].copy()
    return True, corners


def build_lookat_cam_pose(cam_pos: np.ndarray, target: np.ndarray, roll_rad: float, ref_x_hint: np.ndarray) -> np.ndarray:
    """OpenCV camera frame: +Z forward toward target, +X right, +Y down."""
    z_axis = target - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_proj = ref_x_hint - np.dot(ref_x_hint, z_axis) * z_axis
    x_axis = x_proj / np.linalg.norm(x_proj)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    R0 = np.column_stack([x_axis, y_axis, z_axis])
    # Roll around camera optical Z axis
    Rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, roll_rad], dtype=np.float64))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R0 @ Rz
    T[:3, 3] = cam_pos
    return T


def plan_safe_lookat_poses(
    arm,
    home_q: np.ndarray,
    T_tcp_cam_init: np.ndarray,
    T_base_board_est: np.ndarray,
    objp: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    min_tcp_z: float = 0.29,
) -> List[Tuple[str, List[float], np.ndarray]]:
    board_pts_base = (T_base_board_est @ np.hstack([objp, np.ones((len(objp), 1))]).T).T[:, :3]
    board_center = board_pts_base.mean(axis=0)

    # Current camera +X in base at HOME_Q to keep wrist orientation smooth (zero flip!)
    fk_home = [0.0] * 7
    arm.forward_kine(1, home_q.tolist(), fk_home)
    T_bt_home = pose7_to_T(fk_home)
    T_bc_home = T_bt_home @ T_tcp_cam_init
    ref_x_hint = T_bc_home[:3, 0].copy()

    # Diverse spherical dome viewpoints tuned to A3 workspace (rad 0.33-0.39m, tcp_z ~0.34-0.43m)
    specs = [
        ("01_home",        0.00,  0,    0,    0, ( 0.00,  0.00)),
        ("02_top_r0",      0.36,  4,    0,    0, ( 0.00,  0.00)),
        ("03_top_r+35",    0.37,  5,   45,   35, ( 0.01, -0.01)),
        ("04_top_r-35",    0.37,  5,  -45,  -35, (-0.01,  0.01)),
        ("05_front_t18",   0.37, 18,  180,   15, ( 0.00,  0.00)),
        ("06_front_t14_n", 0.35, 14,  170,  -25, ( 0.00,  0.01)),
        ("07_back_t12",    0.35, 12,    0,  -15, ( 0.00,  0.00)),
        ("08_back_t15_p",  0.34, 15,   15,   25, ( 0.00, -0.01)),
        ("09_left_t15",    0.36, 15,   90,   15, ( 0.00,  0.01)),
        ("10_right_t15",   0.36, 15,  -90,  -15, ( 0.00, -0.01)),
        ("11_left_t20_n",  0.37, 20,  105,  -20, ( 0.00,  0.00)),
        ("12_right_t20_p", 0.37, 20, -105,   20, ( 0.00,  0.00)),
        ("13_fl_t20",      0.38, 20,  135,  -25, ( 0.01,  0.01)),
        ("14_fr_t20",      0.38, 20, -135,   25, ( 0.01, -0.01)),
        ("15_bl_t12",      0.35, 12,   50,  -30, (-0.01,  0.01)),
        ("16_br_t12",      0.35, 12,  -50,   30, (-0.01, -0.01)),
        ("17_low_center",  0.33,  6,  180,   30, ( 0.00,  0.00)),
        ("18_high_center", 0.39,  8,  180,  -30, ( 0.00,  0.00)),
    ]

    T_cam_tcp_init = np.linalg.inv(T_tcp_cam_init)
    lim_low = A3_LIMIT_LOWER + 0.12
    lim_up = A3_LIMIT_UPPER - 0.12
    planned = []

    for name, rad, tilt_deg, azim_deg, roll_deg, (dx, dy) in specs:
        if name == "01_home":
            q_sol = home_q.tolist()
            fk = fk_home
        else:
            tilt = math.radians(tilt_deg)
            az = math.radians(azim_deg)
            # Vector from board center to camera position in base frame (+Z up)
            offset = np.array([
                rad * math.sin(tilt) * math.cos(az),
                rad * math.sin(tilt) * math.sin(az),
                rad * math.cos(tilt),
            ], dtype=np.float64)
            target = board_center + np.array([dx, dy, 0.0])
            cam_pos = board_center + offset
            T_bc = build_lookat_cam_pose(cam_pos, target, math.radians(roll_deg), ref_x_hint)
            T_bt = T_bc @ T_cam_tcp_init
            p7 = T_to_pose7(T_bt)
            q_sol = [0.0] * 6
            rc = arm.inverse_kine(1, p7, home_q.tolist(), q_sol)
            if rc != 1:
                print(f"  [SKIP] {name:14s}: IK failed (rc={rc})")
                continue
            fk = [0.0] * 7
            rc_fk = arm.forward_kine(1, q_sol, fk)
            if rc_fk != 1:
                print(f"  [SKIP] {name:14s}: FK failed")
                continue

        q_arr = np.asarray(q_sol, dtype=np.float64)
        in_lim = bool(np.all((q_arr >= lim_low) & (q_arr <= lim_up)))
        dq_max = float(np.max(np.abs(q_arr - home_q)))
        smooth = dq_max <= 1.55
        safe_z = (fk[2] >= min_tcp_z) and (0.06 <= fk[0] <= 0.36) and (abs(fk[1]) <= 0.24)

        T_bt_actual = pose7_to_T(fk)
        T_bc_actual = T_bt_actual @ T_tcp_cam_init
        T_cb_actual = np.linalg.inv(T_bc_actual)
        pts_c = (T_cb_actual @ np.hstack([board_pts_base, np.ones((len(objp), 1))]).T).T[:, :3]
        z_min = float(pts_c[:, 2].min())
        rvec_p, _ = cv2.Rodrigues(T_cb_actual[:3, :3] @ T_base_board_est[:3, :3])
        tvec_p = (T_cb_actual @ T_base_board_est)[:3, 3].reshape(3, 1)
        uv, _ = cv2.projectPoints(objp, rvec_p, tvec_p, K, dist)
        uv = uv.reshape(-1, 2)
        u_min, u_max = float(uv[:, 0].min()), float(uv[:, 0].max())
        v_min, v_max = float(uv[:, 1].min()), float(uv[:, 1].max())
        in_fov = (z_min > 0.24) and (u_min >= 30) and (u_max <= 610) and (v_min >= 25) and (v_max <= 375)

        ok = in_lim and smooth and safe_z and in_fov
        tag = "OK  " if ok else "SKIP"
        print(f"  [{tag}] {name:14s} | tcp={[round(v,3) for v in fk[:3]]} | dq_max={dq_max:.2f} | "
              f"u=[{u_min:5.1f},{u_max:5.1f}] v=[{v_min:5.1f},{v_max:5.1f}] | lim={in_lim} z={safe_z} fov={in_fov}")
        if ok:
            planned.append((name, [float(x) for x in q_sol], T_cb_actual @ T_base_board_est))

    # Order poses via greedy nearest-neighbor in joint space starting from 01_home for smooth transitions
    if len(planned) > 2:
        ordered = [planned[0]]
        remaining = list(planned[1:])
        while remaining:
            cur_q = np.asarray(ordered[-1][1])
            best_i = min(range(len(remaining)), key=lambda i: float(np.linalg.norm(np.asarray(remaining[i][1]) - cur_q)))
            ordered.append(remaining.pop(best_i))
        planned = ordered

    return planned


def evaluate_T_tcp_cam(
    T_tcp_cam: np.ndarray,
    T_base_tcps: List[np.ndarray],
    T_cam_boards: List[np.ndarray],
    corners_list: List[np.ndarray],
    objp: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
):
    """Evaluate consistency of T_base_board_i = T_base_tcp_i @ T_tcp_cam @ T_cam_board_i and global reproj RMSE."""
    boards_t = []
    boards_R = []
    for T_bt, T_cb in zip(T_base_tcps, T_cam_boards):
        T_bb = T_bt @ T_tcp_cam @ T_cb
        boards_t.append(T_bb[:3, 3])
        boards_R.append(T_bb[:3, :3])
    boards_t = np.asarray(boards_t)  # (N, 3) m
    t_mean = boards_t.mean(axis=0)
    t_std_mm = boards_t.std(axis=0) * 1000.0

    # Mean rotation via SVD projection
    R_sum = np.sum(boards_R, axis=0)
    U, _, Vt = np.linalg.svd(R_sum)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        U[:, -1] *= -1
        R_mean = U @ Vt

    ang_errs = []
    for R_i in boards_R:
        dR = R_mean.T @ R_i
        tr = np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
        ang_errs.append(math.degrees(math.acos(tr)))

    T_base_board_mean = np.eye(4, dtype=np.float64)
    T_base_board_mean[:3, :3] = R_mean
    T_base_board_mean[:3, 3] = t_mean

    # Reprojection error using fixed mean T_base_board and T_tcp_cam
    T_cam_tcp = np.linalg.inv(T_tcp_cam)
    sq_errs = []
    for T_bt, corners in zip(T_base_tcps, corners_list):
        T_cb = T_cam_tcp @ np.linalg.inv(T_bt) @ T_base_board_mean
        rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
        tvec = T_cb[:3, 3].reshape(3, 1)
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        diff = proj.reshape(-1, 2) - corners
        sq_errs.append(np.sum(diff ** 2, axis=1))
    reproj_rmse = float(np.sqrt(np.mean(np.concatenate(sq_errs))))

    # Board normal in Base frame (should be [0, 0, +-1] on a horizontal table!)
    n_base = R_mean[:, 2]
    if n_base[2] < 0:
        n_base = -n_base
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_base[2])))))

    return {
        "T_base_board_mean": T_base_board_mean,
        "board_t_std_mm": t_std_mm.tolist(),
        "board_t_std_norm_mm": float(np.linalg.norm(t_std_mm)),
        "board_rot_std_deg": float(np.std(ang_errs)),
        "reproj_rmse_px": reproj_rmse,
        "board_normal_base": n_base.tolist(),
        "board_tilt_deg": tilt_deg,
        "board_z_mean_mm": float(t_mean[2] * 1000.0),
    }


def bundle_adjust_hand_eye(
    T_tcp_cam_init: np.ndarray,
    T_base_board_init: np.ndarray,
    T_base_tcps: List[np.ndarray],
    corners_list: List[np.ndarray],
    objp: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
):
    """Pure-numpy Levenberg-Marquardt + Huber IRLS jointly optimizing T_tcp_cam + T_base_board (12 DoF)."""
    r0_tc, _ = cv2.Rodrigues(T_tcp_cam_init[:3, :3])
    t0_tc = T_tcp_cam_init[:3, 3]
    r0_bb, _ = cv2.Rodrigues(T_base_board_init[:3, :3])
    t0_bb = T_base_board_init[:3, 3]
    x = np.concatenate([r0_tc.ravel(), t0_tc, r0_bb.ravel(), t0_bb]).astype(np.float64)
    T_tcp_bases = [np.linalg.inv(T) for T in T_base_tcps]

    def residuals(xv):
        R_tc, _ = cv2.Rodrigues(xv[0:3])
        T_tc = np.eye(4, dtype=np.float64)
        T_tc[:3, :3] = R_tc
        T_tc[:3, 3] = xv[3:6]
        T_ct = np.linalg.inv(T_tc)

        R_bb, _ = cv2.Rodrigues(xv[6:9])
        T_bb = np.eye(4, dtype=np.float64)
        T_bb[:3, :3] = R_bb
        T_bb[:3, 3] = xv[9:12]

        res = []
        for T_tb, corners in zip(T_tcp_bases, corners_list):
            T_cb = T_ct @ T_tb @ T_bb
            rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
            tvec = T_cb[:3, 3].reshape(3, 1)
            proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
            res.append((proj.reshape(-1, 2) - corners).ravel())
        return np.concatenate(res)

    def huber_cost(r, delta=1.5):
        a = np.abs(r)
        return float(np.sum(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

    lam = 1e-3
    r = residuals(x)
    cost = huber_cost(r)
    eps = 1e-6
    for _ in range(60):
        J = np.zeros((len(r), 12), dtype=np.float64)
        for j in range(12):
            xp = x.copy()
            xp[j] += eps
            J[:, j] = (residuals(xp) - r) / eps
        # Huber IRLS weights
        a = np.abs(r)
        w = np.where(a <= 1.5, 1.0, 1.5 / np.maximum(a, 1e-12))
        Jw = J * w[:, None]
        H = Jw.T @ J + lam * (np.diag(np.diag(Jw.T @ J)) + 1e-6 * np.eye(12))
        g = Jw.T @ r
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        x_new = x + dx
        r_new = residuals(x_new)
        c_new = huber_cost(r_new)
        if c_new < cost:
            x, r, cost = x_new, r_new, c_new
            lam = max(1e-7, lam * 0.3)
            if np.linalg.norm(dx) < 1e-8:
                break
        else:
            lam = min(1e6, lam * 5.0)

    R_tc_opt, _ = cv2.Rodrigues(x[0:3])
    T_tc_opt = np.eye(4, dtype=np.float64)
    T_tc_opt[:3, :3] = R_tc_opt
    T_tc_opt[:3, 3] = x[3:6]

    R_bb_opt, _ = cv2.Rodrigues(x[6:9])
    T_bb_opt = np.eye(4, dtype=np.float64)
    T_bb_opt[:3, :3] = R_bb_opt
    T_bb_opt[:3, 3] = x[9:12]

    class _OptRes:
        def __init__(self, fun):
            self.fun = fun
    return T_tc_opt, T_bb_opt, _OptRes(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="真正驱动机械臂采集多姿态并标定")
    ap.add_argument("--dry-run", action="store_true", help="只做 FK+FOV 预检，不动机械臂")
    ap.add_argument("--speed-level", type=float, default=1.0)
    ap.add_argument("--settle-sec", type=float, default=0.7)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--square-mm", type=float, default=30.0)
    args = ap.parse_args()

    with open(YAML_PATH, "r", encoding="utf-8") as f:
        crs = yaml.safe_load(f)["spec"]["config"]
    intr = crs["intrinsics"]
    dist_cfg = crs["distortion"]
    K = np.array([[intr["fx"], 0.0, intr["cx"]],
                  [0.0, intr["fy"], intr["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([dist_cfg["k1"], dist_cfg["k2"], dist_cfg["p1"], dist_cfg["p2"], dist_cfg["k3"]], dtype=np.float64)
    legacy_pose6 = crs["camera_to_tcp_pose"]
    T_tcp_cam_init = euler_zyx_to_T(legacy_pose6)
    objp = make_objp(args.cols, args.rows, args.square_mm / 1000.0)
    home_q = load_home_q()

    env = SafeCarmA3()
    env.connect(read_only=(not args.execute))
    arm = env.arm
    cam = CameraSource(backend="rosbridge", ros_host="127.0.0.1", ros_port=9091,
                       topic="/camera/color/compressed")
    cam.start(wait_sec=5.0)

    try:
        # 1. Capture initial frame at current pose to locate chessboard in Base
        img_rgb, _ = cam.get_latest()
        gray0 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        ok0, c0 = detect_chessboard_consistent(gray0, (args.cols, args.rows), objp, K, dist, None)
        if not ok0:
            raise RuntimeError("当前位姿未检测到 (8,5) 棋盘格，请确保棋盘格完整在画面内！")
        ok_pnp, rvec0, tvec0 = cv2.solvePnP(objp, c0, K, dist)
        R0, _ = cv2.Rodrigues(rvec0)
        T_cb0 = np.eye(4, dtype=np.float64)
        T_cb0[:3, :3] = R0
        T_cb0[:3, 3] = tvec0.ravel()
        T_bt0 = pose7_to_T(arm.get_cart_pose())
        T_base_board_est = T_bt0 @ T_tcp_cam_init @ T_cb0
        print(f"[INIT] Live chessboard detected! est center={(T_base_board_est @ np.hstack([objp, np.ones((len(objp),1))]).T).T[:,:3].mean(0).round(4).tolist()} m")

        # 2. Plan & pre-validate safe Look-At poses
        print("\n=== PLANNING SAFE LOOK-AT CALIBRATION POSES ===")
        planned = plan_safe_lookat_poses(arm, home_q, T_tcp_cam_init, T_base_board_est, objp, K, dist)
        print(f"Valid planned poses: {len(planned)}")
        if args.dry_run or not args.execute:
            print("[DRY-RUN] Finished without moving arm.")
            return
        if len(planned) < 10:
            raise RuntimeError(f"有效安全位姿不足 ({len(planned)} < 10)，中止标定")

        # 3. Slow safe execution
        arm.set_speed_level(float(args.speed_level))
        print(f"\n=== EXECUTING {len(planned)} CALIBRATION POSES (speed_level={args.speed_level}) ===")
        T_base_tcps = []
        T_cam_boards = []
        corners_list = []
        pose_names = []
        joint_samples = []

        for idx, (name, q_target, T_cb_pred) in enumerate(planned, 1):
            rc = arm.move_joint(q_target, is_sync=True)
            if rc != 1:
                print(f"  [{idx:02d}] {name}: move_joint failed rc={rc}, skipping")
                continue
            time.sleep(args.settle_sec)
            t_settled = time.time()
            # Wait for a fresh frame strictly AFTER settle
            img = None
            for _ in range(40):
                fr, st_t = cam.get_latest()
                if fr is not None and st_t > t_settled + 0.05:
                    img = fr
                    break
                time.sleep(0.05)
            if img is None:
                print(f"  [{idx:02d}] {name}: fresh frame timeout, skipping")
                continue

            # Average 5 rapid telemetry reads while static
            q_live = list(arm.get_joint_pos())
            p_live = list(arm.get_cart_pose())
            T_bt = pose7_to_T(p_live)

            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            ok_cb, corners = detect_chessboard_consistent(gray, (args.cols, args.rows), objp, K, dist, T_cb_pred)
            if not ok_cb:
                print(f"  [{idx:02d}] {name}: chessboard NOT detected, skipping")
                continue

            ok_p, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok_p:
                print(f"  [{idx:02d}] {name}: solvePnP failed, skipping")
                continue
            proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
            pnp_rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
            R_cb, _ = cv2.Rodrigues(rvec)
            T_cb = np.eye(4, dtype=np.float64)
            T_cb[:3, :3] = R_cb
            T_cb[:3, 3] = tvec.ravel()

            if pnp_rmse > 1.5:
                print(f"  [{idx:02d}] {name}: high PnP RMSE ({pnp_rmse:.2f} px), rejecting")
                continue

            T_base_tcps.append(T_bt)
            T_cam_boards.append(T_cb)
            corners_list.append(corners)
            pose_names.append(name)
            joint_samples.append(q_live)
            print(f"  [{idx:02d}/{len(planned):02d}] {name:14s} | OK | pnp_rmse={pnp_rmse:.3f}px | "
                  f"tcp={[round(v,3) for v in p_live[:3]]} | u=[{corners[:,0].min():.0f},{corners[:,0].max():.0f}] v=[{corners[:,1].min():.0f},{corners[:,1].max():.0f}]")

        # Return safely to HOME_Q immediately before heavy optimization
        print("\n[SAFE RETURN] Moving back to HOME_Q ...")
        arm.move_joint(home_q.tolist(), is_sync=True)
        time.sleep(0.4)

        N = len(T_base_tcps)
        if N < 8:
            raise RuntimeError(f"有效采集样本不足 ({N} < 8)")

        # Save raw dataset
        np.savez_compressed(
            OUT_NPZ,
            T_base_tcps=np.stack(T_base_tcps),
            T_cam_boards=np.stack(T_cam_boards),
            corners=np.stack(corners_list),
            joints=np.asarray(joint_samples),
            pose_names=np.asarray(pose_names),
            K=K, dist=dist, objp=objp,
        )

        # 4. Evaluate Legacy vs 5 OpenCV AX=XB solvers vs Joint Bundle Adjustment
        print(f"\n=== SOLVING HAND-EYE CALIBRATION ({N} VALID POSES) ===")
        legacy_eval = evaluate_T_tcp_cam(T_tcp_cam_init, T_base_tcps, T_cam_boards, corners_list, objp, K, dist)
        print(f"[LEGACY YAML ] reproj={legacy_eval['reproj_rmse_px']:.3f} px | "
              f"board_pos_std={legacy_eval['board_t_std_norm_mm']:.2f} mm | "
              f"board_rot_std={legacy_eval['board_rot_std_deg']:.3f} deg | "
              f"table_tilt={legacy_eval['board_tilt_deg']:.3f} deg | z={legacy_eval['board_z_mean_mm']:.2f} mm")

        R_g2b = [T[:3, :3] for T in T_base_tcps]
        t_g2b = [T[:3, 3].reshape(3, 1) for T in T_base_tcps]
        R_t2c = [T[:3, :3] for T in T_cam_boards]
        t_t2c = [T[:3, 3].reshape(3, 1) for T in T_cam_boards]

        methods = [
            ("TSAI",       cv2.CALIB_HAND_EYE_TSAI),
            ("PARK",       cv2.CALIB_HAND_EYE_PARK),
            ("HORAUD",     cv2.CALIB_HAND_EYE_HORAUD),
            ("ANDREFF",    cv2.CALIB_HAND_EYE_ANDREFF),
            ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
        ]
        best_m_name, best_m_T, best_m_eval = None, None, None
        method_results = {}
        for mname, mflag in methods:
            R_c2g, t_c2g = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=mflag)
            T_c2g = np.eye(4, dtype=np.float64)
            T_c2g[:3, :3] = R_c2g
            T_c2g[:3, 3] = t_c2g.ravel()
            ev = evaluate_T_tcp_cam(T_c2g, T_base_tcps, T_cam_boards, corners_list, objp, K, dist)
            method_results[mname] = {
                "camera_to_tcp_pose": T_to_euler_zyx_mm_rad(T_c2g),
                "reproj_rmse_px": ev["reproj_rmse_px"],
                "board_t_std_norm_mm": ev["board_t_std_norm_mm"],
                "board_rot_std_deg": ev["board_rot_std_deg"],
                "board_tilt_deg": ev["board_tilt_deg"],
                "board_z_mean_mm": ev["board_z_mean_mm"],
            }
            print(f"[{mname:12s}] reproj={ev['reproj_rmse_px']:.3f} px | "
                  f"board_pos_std={ev['board_t_std_norm_mm']:.2f} mm | "
                  f"board_rot_std={ev['board_rot_std_deg']:.3f} deg | "
                  f"table_tilt={ev['board_tilt_deg']:.3f} deg | z={ev['board_z_mean_mm']:.2f} mm")
            if best_m_eval is None or ev["reproj_rmse_px"] < best_m_eval["reproj_rmse_px"]:
                best_m_name, best_m_T, best_m_eval = mname, T_c2g, ev

        # Joint nonlinear bundle adjustment initialized from best linear AX=XB solver
        T_opt, T_bb_opt, opt_res = bundle_adjust_hand_eye(
            best_m_T, best_m_eval["T_base_board_mean"], T_base_tcps, corners_list, objp, K, dist
        )
        ba_eval = evaluate_T_tcp_cam(T_opt, T_base_tcps, T_cam_boards, corners_list, objp, K, dist)
        # Direct BA reprojection RMSE using T_bb_opt
        ba_reproj_direct = float(np.sqrt(np.mean(opt_res.fun.reshape(-1, 2).sum(axis=1) * 0 + np.sum(opt_res.fun.reshape(-1, 2) ** 2, axis=1))))
        n_opt = T_bb_opt[:3, 2]
        if n_opt[2] < 0:
            n_opt = -n_opt
        ba_tilt_opt = math.degrees(math.acos(max(-1.0, min(1.0, float(n_opt[2])))))

        new_pose6 = T_to_euler_zyx_mm_rad(T_opt)
        print(f"[BUNDLE_ADJ  ] reproj={ba_reproj_direct:.3f} px (mean_eval={ba_eval['reproj_rmse_px']:.3f}) | "
              f"board_pos_std={ba_eval['board_t_std_norm_mm']:.2f} mm | "
              f"board_rot_std={ba_eval['board_rot_std_deg']:.3f} deg | "
              f"table_tilt={ba_tilt_opt:.3f} deg | z={T_bb_opt[2,3]*1000.0:.2f} mm")

        print("\n=== PARAMETER COMPARISON (camera_to_tcp_pose: [x,y,z mm, rx,ry,rz rad]) ===")
        print("LEGACY:", [round(v, 4) for v in legacy_pose6])
        print("NEW_BA:", [round(v, 4) for v in new_pose6])
        delta_t_mm = np.linalg.norm((T_opt[:3, 3] - T_tcp_cam_init[:3, 3]) * 1000.0)
        dR = T_tcp_cam_init[:3, :3].T @ T_opt[:3, :3]
        delta_rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0))))
        print(f"Delta Legacy -> New BA: translation={delta_t_mm:.2f} mm, rotation={delta_rot_deg:.2f} deg")

        out_payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_poses": N,
            "pose_names": pose_names,
            "chessboard": {"cols": args.cols, "rows": args.rows, "square_mm": args.square_mm},
            "intrinsics": intr,
            "distortion": dist_cfg,
            "legacy_camera_to_tcp_pose": legacy_pose6,
            "calibrated_camera_to_tcp_pose": new_pose6,
            "calibrated_T_tcp_cam_m": T_opt.tolist(),
            "calibrated_T_base_board_m": T_bb_opt.tolist(),
            "delta_from_legacy": {"translation_mm": round(delta_t_mm, 3), "rotation_deg": round(delta_rot_deg, 3)},
            "metrics": {
                "legacy": {k: v for k, v in legacy_eval.items() if k != "T_base_board_mean"},
                "best_linear_method": best_m_name,
                "linear_methods": method_results,
                "bundle_adjustment": {
                    "reproj_rmse_px": round(ba_reproj_direct, 4),
                    "board_t_std_mm": [round(x, 3) for x in ba_eval["board_t_std_mm"]],
                    "board_t_std_norm_mm": round(ba_eval["board_t_std_norm_mm"], 3),
                    "board_rot_std_deg": round(ba_eval["board_rot_std_deg"], 4),
                    "board_normal_base": [round(x, 5) for x in n_opt.tolist()],
                    "board_tilt_deg": round(ba_tilt_opt, 4),
                    "board_z_mean_mm": round(float(T_bb_opt[2, 3] * 1000.0), 3),
                },
            },
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2, ensure_ascii=False)
        print(f"\n[SAVED] {OUT_JSON} and {OUT_NPZ}")
    finally:
        try:
            if args.execute:
                arm.move_joint(home_q.tolist(), is_sync=True)
        except Exception:
            pass
        cam.stop()
        env.disconnect()


if __name__ == "__main__":
    main()
