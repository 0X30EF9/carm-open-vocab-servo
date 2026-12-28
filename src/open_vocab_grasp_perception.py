#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
开放词汇分割 (SAM3) + 畸变校正中值深度 + 3D PCA/OBB 4-DoF 抓取姿态估计模块。
运行环境: ~/miniconda3/envs/sam3/bin/python
"""
import argparse
import base64
import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

# Append optional vendor SDK path so local venv torch/numpy keep priority.
CARM_SITE = os.environ.get("CARM_SDK_SITE_PACKAGES", "")
if CARM_SITE and CARM_SITE not in sys.path and os.path.isdir(CARM_SITE):
    sys.path.append(CARM_SITE)
SAM3_ROOT = os.environ.get("SAM3_ROOT", "")
if SAM3_ROOT and SAM3_ROOT not in sys.path and os.path.isdir(SAM3_ROOT):
    sys.path.insert(0, SAM3_ROOT)

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(LAB_DIR)
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

CALIB_JSON = os.environ.get("CARM_HAND_EYE_JSON", os.path.join(_REPO_ROOT, "data", "hand_eye_calib.json"))
YAML_PATH = os.environ.get("LEGACY_HAND_EYE_YAML", "")


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)


def pose7_to_T(p7) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_R(float(p7[3]), float(p7[4]), float(p7[5]), float(p7[6]))
    T[:3, 3] = np.asarray(p7[:3], dtype=np.float64)
    return T


def euler_zyx_to_T(pose6_mm_rad) -> np.ndarray:
    x, y, z, rx, ry, rz = [float(v) for v in pose6_mm_rad]
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [x / 1000.0, y / 1000.0, z / 1000.0]
    return T


def load_camera_and_handeye(method: str = "PARK"):
    """Load calibrated intrinsics, distortion, and T_tcp_cam (meters) from hand_eye_calib.json."""
    if os.path.isfile(CALIB_JSON):
        with open(CALIB_JSON, "r", encoding="utf-8") as f:
            cal = json.load(f)
        intr = cal["intrinsics"]
        dist_cfg = cal["distortion"]
        lin = cal.get("metrics", {}).get("linear_methods", {})
        if method in lin:
            pose6 = lin[method]["camera_to_tcp_pose"]
        elif method == "LEGACY":
            pose6 = cal["legacy_camera_to_tcp_pose"]
        else:
            pose6 = cal["calibrated_camera_to_tcp_pose"]
        T_tcp_cam = euler_zyx_to_T(pose6)
    else:
        with open(YAML_PATH, "r", encoding="utf-8") as f:
            crs = yaml.safe_load(f)["spec"]["config"]
        intr = crs["intrinsics"]
        dist_cfg = crs["distortion"]
        pose6 = crs["camera_to_tcp_pose"]
        T_tcp_cam = euler_zyx_to_T(pose6)

    K = np.array([[intr["fx"], 0.0, intr["cx"]],
                  [0.0, intr["fy"], intr["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([dist_cfg["k1"], dist_cfg["k2"], dist_cfg["p1"], dist_cfg["p2"], dist_cfg["k3"]], dtype=np.float64)
    return K, dist, T_tcp_cam, pose6


class RosbridgeRGBDSource:
    # Zero-dependency pure-WebSocket synchronized RGB + 16-bit Depth receiver via rosbridge.

    def __init__(self, host: str = "127.0.0.1", port: int = 9091):
        self.url = f"ws://{host}:{port}"
        self._lock = threading.Lock()
        self._rgb_bgr: Optional[np.ndarray] = None
        self._depth_mm: Optional[np.ndarray] = None
        self._rgb_t: float = 0.0
        self._depth_t: float = 0.0
        self._ws = None
        self._thread = None
        self._running = False

    def start(self, wait_sec: float = 6.0):
        import websocket
        self._running = True

        def on_open(ws):
            ws.send(json.dumps({"op": "subscribe", "topic": "/camera/color/compressed",
                                "type": "sensor_msgs/msg/CompressedImage"}))
            ws.send(json.dumps({"op": "subscribe", "topic": "/camera/depth/compressed",
                                "type": "sensor_msgs/msg/CompressedImage"}))

        def on_message(ws, message):
            try:
                obj = json.loads(message)
                topic = obj.get("topic", "")
                data = obj.get("msg", {}).get("data")
                if not data:
                    return
                raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
                buf = np.frombuffer(raw, dtype=np.uint8)
                if topic == "/camera/color/compressed":
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if img is not None:
                        with self._lock:
                            self._rgb_bgr = img
                            self._rgb_t = time.time()
                elif topic == "/camera/depth/compressed":
                    d = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                    if d is not None:
                        with self._lock:
                            self._depth_mm = d
                            self._depth_t = time.time()
            except Exception:
                pass

        self._ws = websocket.WebSocketApp(self.url, on_open=on_open, on_message=on_message)
        self._thread = threading.Thread(target=self._ws.run_forever, daemon=True)
        self._thread.start()

        t0 = time.time()
        while time.time() - t0 < wait_sec:
            with self._lock:
                if self._rgb_bgr is not None and self._depth_mm is not None:
                    return self._rgb_bgr.shape[:2], self._depth_mm.shape[:2]
            time.sleep(0.05)
        raise RuntimeError(f"等待 {self.url} 的 RGB+Depth 帧超时")

    def get_fresh_pair(self, after_ts: float = 0.0, timeout_s: float = 3.0) -> Tuple[np.ndarray, np.ndarray, float]:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self._lock:
                if (self._rgb_bgr is not None and self._depth_mm is not None
                        and self._rgb_t > after_ts and self._depth_t > after_ts):
                    return self._rgb_bgr.copy(), self._depth_mm.copy(), abs(self._rgb_t - self._depth_t)
            time.sleep(0.03)
        raise TimeoutError(f"在 {timeout_s}s 内未收到新的 RGB+Depth 帧")

    def stop(self):
        self._running = False
        try:
            if self._ws is not None:
                self._ws.close()
        except Exception:
            pass


@dataclass
class GraspTarget4DoF:
    prompt: str
    score: float
    bbox_xyxy: list
    center_px: list
    mask_area_px: int
    valid_depth_ratio: float
    cam_xyz_m: list
    base_xyz_m: list          # [x, y, z_top] in meters (arm Base frame)
    grasp_yaw_rad: float      # optimal gripper jaw orientation in Base XY plane
    major_axis_deg: float
    length_mm: float          # OBB major dimension
    width_mm: float           # OBB minor dimension (pinch width!)
    depth_iqr_mm: float
    infer_ms: float
    grasp_mode: str = 'outer'      # 'outer' | 'ring_rim'
    rim_offset_m: float = 0.0      # radial shift to center of ring wall (m)
    rim_wall_mm: float = 0.0


class OpenVocabGraspPerception:
    def __init__(
        self,
        checkpoint: Optional[str] = None,
        conf_thresh: float = 0.40,
        handeye_method: str = "PARK_LEVELED",
        device: str = "cuda",
    ):
        self.K, self.dist, self.T_tcp_cam, self.handeye_pose6 = load_camera_and_handeye(handeye_method)
        self.handeye_method = handeye_method
        self.conf_thresh = float(conf_thresh)
        self.device = device
        self._model = None
        self._processor = None
        self.checkpoint = checkpoint or os.environ.get("SAM3_CHECKPOINT", "checkpoints/sam3.pt")

    def load_sam3(self):
        if self._processor is not None:
            return
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        t0 = time.perf_counter()
        self._model = build_sam3_image_model(
            checkpoint_path=self.checkpoint,
            device=self.device,
            eval_mode=True,
            load_from_HF=False,
        )
        self._processor = Sam3Processor(self._model, confidence_threshold=self.conf_thresh)
        print(f"[SAM3] Loaded {self.checkpoint} in {time.perf_counter() - t0:.2f}s "
              f"(VRAM={torch.cuda.memory_allocated()/1024**2:.0f} MiB)")

    def estimate_4dof_from_mask(
        self,
        mask_bool: np.ndarray,
        depth_mm: np.ndarray,
        T_base_tcp: np.ndarray,
        prompt: str,
        score: float,
        bbox_xyxy: list,
        infer_ms: float,
        save_vis_path: Optional[str] = None,
        rgb_bgr: Optional[np.ndarray] = None,
    ) -> Optional[GraspTarget4DoF]:
        H, W = depth_mm.shape[:2]
        m_u8 = mask_bool.astype(np.uint8)
        area = int(m_u8.sum())
        if area < 25:
            return None

        # Erode mask to eliminate boundary depth bleed from table / background
        m_er = cv2.erode(m_u8, np.ones((5, 5), np.uint8), iterations=1) > 0
        if int(m_er.sum()) < 20:
            m_er = cv2.erode(m_u8, np.ones((3, 3), np.uint8), iterations=1) > 0
        if int(m_er.sum()) < 10:
            m_er = mask_bool

        ys, xs = np.where(m_er)
        d_raw = depth_mm[ys, xs].astype(np.float64)
        valid = (d_raw > 100.0) & (d_raw < 1200.0)
        valid_ratio = float(valid.sum()) / max(1, len(d_raw))
        if valid.sum() < 8:
            return None

        xs_v, ys_v, d_v = xs[valid].astype(np.float64), ys[valid].astype(np.float64), d_raw[valid]
        # IQR outlier rejection (keeps top surface cleanly, drops stray background/reflection pixels)
        q25, q50, q75 = np.percentile(d_v, [25, 50, 75])
        iqr = max(2.0, float(q75 - q25))
        keep = (d_v >= q25 - 1.5 * iqr) & (d_v <= q75 + 1.5 * iqr)
        xs_k, ys_k, d_k = xs_v[keep], ys_v[keep], d_v[keep]
        if len(d_k) < 8:
            xs_k, ys_k, d_k = xs_v, ys_v, d_v

        # Undistort pixels -> normalized camera rays (fixes legacy ignoring distortion!)
        pts_uv = np.stack([xs_k, ys_k], axis=1).reshape(-1, 1, 2)
        pts_norm = cv2.undistortPoints(pts_uv, self.K, self.dist).reshape(-1, 2)
        z_m = d_k / 1000.0
        pts_cam = np.stack([pts_norm[:, 0] * z_m, pts_norm[:, 1] * z_m, z_m], axis=1)

        T_base_cam = T_base_tcp @ self.T_tcp_cam
        pts_base = (T_base_cam[:3, :3] @ pts_cam.T).T + T_base_cam[:3, 3]

        # Filter to top-surface points (within 6mm of 85th-percentile Z) to reject vertical side faces!
        bz_top = float(np.percentile(pts_base[:, 2], 80))
        top_sel = pts_base[:, 2] >= (bz_top - 0.006)
        pts_top = pts_base[top_sel] if int(top_sel.sum()) >= 15 else pts_base
        cam_med = np.median(pts_cam[top_sel] if int(top_sel.sum()) >= 15 else pts_cam, axis=0)

        # Metric 2D OBB on top-surface points in Base XY plane (mm)
        xy_mm = (pts_top[:, :2] * 1000.0).astype(np.float32)
        bx = float(np.median(pts_top[:, 0]))
        by = float(np.median(pts_top[:, 1]))
        rect = cv2.minAreaRect(xy_mm)
        (rcx, rcy), (rw, rh), rangle_deg = rect
        # Determine major axis vector in Base XY
        if rw >= rh:
            length_mm, width_mm = float(rw), float(rh)
            major_rad = math.radians(rangle_deg)
        else:
            length_mm, width_mm = float(rh), float(rw)
            major_rad = math.radians(rangle_deg + 90.0)

        # Wrap major axis to [-pi/2, +pi/2]
        major_rad = ((major_rad + math.pi / 2.0) % math.pi) - math.pi / 2.0
        # Gripper pinch axis perpendicular to major axis (or aligned with major depending on jaw axis)
        grasp_yaw = major_rad

        center_px = [float(np.mean(xs_k)), float(np.mean(ys_k))]

        if save_vis_path and rgb_bgr is not None:
            vis = rgb_bgr.copy()
            overlay = vis.copy()
            overlay[mask_bool] = (0, 220, 80)
            vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)
            x0, y0, x1, y1 = [int(round(v)) for v in bbox_xyxy]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)
            cv2.circle(vis, (int(round(center_px[0])), int(round(center_px[1]))), 4, (0, 0, 255), -1)
            txt = f"{prompt} {score:.2f} | B=({bx*1000:.0f},{by*1000:.0f},{bz_top*1000:.0f})mm W={width_mm:.0f}mm yaw={math.degrees(grasp_yaw):.0f}d"
            cv2.putText(vis, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imwrite(save_vis_path, vis)

        # Automatic hollow-ring / rim-grasp detector (for tape rolls, cups, rings wider than gripper!)
        grasp_mode = "outer"
        rim_offset_m = 0.0
        rim_wall_mm = 0.0
        cnts_h, hier_h = cv2.findContours(m_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier_h is not None and len(cnts_h) >= 2:
            # Find largest outer contour and largest child (inner hole) contour
            best_hole_area = 0.0
            best_hole_cnt = None
            best_outer_cnt = None
            for ci, h in enumerate(hier_h[0]):
                if h[3] != -1:
                    ha = cv2.contourArea(cnts_h[ci])
                    if ha > best_hole_area:
                        best_hole_area = ha
                        best_hole_cnt = cnts_h[ci]
                        best_outer_cnt = cnts_h[h[3]]
            if best_hole_cnt is not None and best_hole_area >= 0.25 * area:
                # Project hole centroid & outer/inner radii into Base XY using ring top depth (median cam Z)
                z_med_m = float(np.median(pts_cam[:, 2]))
                (hcx, hcy), h_rad_px = cv2.minEnclosingCircle(best_hole_cnt)
                (ocx, ocy), o_rad_px = cv2.minEnclosingCircle(best_outer_cnt)
                # Use exact undistorted ring center (hole centroid) projected to plane z_cam = z_med_m
                hc_norm = cv2.undistortPoints(np.array([[[hcx, hcy]]], dtype=np.float64), self.K, self.dist).reshape(2)
                hc_cam = np.array([hc_norm[0] * z_med_m, hc_norm[1] * z_med_m, z_med_m])
                hc_base = T_base_cam[:3, :3] @ hc_cam + T_base_cam[:3, 3]
                px_to_mm = (z_med_m * 1000.0) / float(0.5 * (self.K[0, 0] + self.K[1, 1]))
                r_in_mm = math.sqrt(best_hole_area / math.pi) * px_to_mm
                r_out_mm = float(o_rad_px) * px_to_mm
                outer_diam_mm = 2.0 * r_out_mm
                inner_diam_mm = 2.0 * r_in_mm
                if outer_diam_mm > 56.0 and inner_diam_mm >= 24.0:
                    grasp_mode = "ring_rim"
                    bx, by = float(hc_base[0]), float(hc_base[1])
                    r_mid_mm = 0.5 * (r_in_mm + r_out_mm)
                    rim_offset_m = r_mid_mm / 1000.0
                    rim_wall_mm = max(5.0, r_out_mm - r_in_mm)
                    length_mm = outer_diam_mm
                    width_mm = rim_wall_mm
                    grasp_yaw = 0.0
                    major_rad = 0.0

        return GraspTarget4DoF(
            prompt=prompt,
            score=round(float(score), 4),
            bbox_xyxy=[round(float(v), 1) for v in bbox_xyxy],
            center_px=[round(v, 1) for v in center_px],
            mask_area_px=area,
            valid_depth_ratio=round(valid_ratio, 3),
            cam_xyz_m=[round(float(v), 5) for v in cam_med.tolist()],
            base_xyz_m=[round(bx, 5), round(by, 5), round(bz_top, 5)],
            grasp_yaw_rad=round(float(grasp_yaw), 4),
            major_axis_deg=round(math.degrees(major_rad), 2),
            length_mm=round(length_mm, 1),
            width_mm=round(width_mm, 1),
            depth_iqr_mm=round(iqr, 2),
            infer_ms=round(float(infer_ms), 1),
            grasp_mode=grasp_mode,
            rim_offset_m=round(float(rim_offset_m), 5),
            rim_wall_mm=round(float(rim_wall_mm), 1),
        )

    def detect_4dof(
        self,
        rgb_bgr: np.ndarray,
        depth_mm: np.ndarray,
        T_base_tcp: np.ndarray,
        prompt: str,
        save_vis_path: Optional[str] = None,
    ) -> Optional[GraspTarget4DoF]:
        import torch

        self.load_sam3()
        pil_img = Image.fromarray(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        with torch.autocast(self.device, dtype=torch.bfloat16):
            state = self._processor.set_image(pil_img)
            out = self._processor.set_text_prompt(state=state, prompt=prompt)
        if self.device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        scores = out["scores"].float().cpu().numpy()
        if len(scores) == 0:
            return None
        masks = out["masks"].bool().cpu().numpy()
        boxes = out["boxes"].float().cpu().numpy()

        # Pick highest-confidence instance with valid depth
        order = np.argsort(scores)[::-1]
        for idx in order:
            res = self.estimate_4dof_from_mask(
                mask_bool=masks[idx, 0],
                depth_mm=depth_mm,
                T_base_tcp=T_base_tcp,
                prompt=prompt,
                score=float(scores[idx]),
                bbox_xyxy=boxes[idx].tolist(),
                infer_ms=infer_ms,
                save_vis_path=save_vis_path,
                rgb_bgr=rgb_bgr,
            )
            if res is not None:
                return res
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="green cube")
    ap.add_argument("--ip", default=os.environ.get("CARM_ARM_IP", "10.42.0.101"))
    ap.add_argument("--npz", default="/tmp/ro_accuracy_frames.npz", help="离线测试用缓存帧，留空则走实时 rosbridge")
    ap.add_argument("--live", action="store_true", help="采集实时相机+实时机械臂位姿（只读）")
    ap.add_argument("--vis", default="/tmp/plan_a_perception.jpg")
    args = ap.parse_args()

    from carm import CArmSingleCol
    arm = CArmSingleCol(args.ip, _validate_arm=False)
    p7 = list(arm.get_cart_pose())
    arm.disconnect()
    T_bt = pose7_to_T(p7)

    if args.live:
        cam = RosbridgeRGBDSource()
        cam.start()
        rgb_bgr, depth_mm, dt = cam.get_fresh_pair(after_ts=time.time() - 0.5)
        cam.stop()
        print(f"[LIVE] RGB={rgb_bgr.shape} Depth={depth_mm.shape} dt={dt*1000:.1f}ms")
    else:
        data = np.load(args.npz, allow_pickle=True)
        rgb_bgr, depth_mm = data["rgbs"][0], data["depths"][0]

    perc = OpenVocabGraspPerception(handeye_method="PARK")
    target = perc.detect_4dof(rgb_bgr, depth_mm, T_bt, args.prompt, save_vis_path=args.vis)
    print(json.dumps(asdict(target) if target else {"found": False}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
