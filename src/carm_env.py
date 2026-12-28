#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVTE CARM A3 (6-DoF + CAN Gripper) + Camera (ROS2 / rosbridge / OpenCV) 统一安全底座。
"""
import base64
import io
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARM_SITE_PACKAGES = os.environ.get("CARM_SDK_SITE_PACKAGES", "")
if CARM_SITE_PACKAGES and CARM_SITE_PACKAGES not in sys.path and os.path.isdir(CARM_SITE_PACKAGES):
    sys.path.insert(0, CARM_SITE_PACKAGES)

MODE_IDLE = 0
MODE_POSITION = 1
MODE_MIT = 2
MODE_DRAG = 3
MODE_FORCE_POS = 4

A3_LIMIT_LOWER = np.array([-2.9671, 0.0, -3.1416, -2.6704, -1.5708, -2.8275], dtype=np.float64)
A3_LIMIT_UPPER = np.array([2.9671, 3.1416, 0.0, 2.6704, 1.5708, 2.8275], dtype=np.float64)
GRIPPER_MIN_M = 0.0
GRIPPER_MAX_M = 0.0655

# Verified centered overhead tabletop Home pose (z=0.399m, tool_z=-0.976)
DEFAULT_HOME_Q = np.array([0.0, 1.30, -1.00, 0.0, 1.05, 0.0], dtype=np.float64)
HOME_POSE_PATH = os.environ.get(
    "CARM_HOME_POSE_PATH",
    os.path.join(_REPO_ROOT, "data", "home_pose.json"),
)


def load_home_q(path: str = HOME_POSE_PATH) -> np.ndarray:
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            q = data.get("home_q")
            if isinstance(q, list) and len(q) == 6:
                return np.array([float(x) for x in q], dtype=np.float64)
        except Exception:
            pass
    return DEFAULT_HOME_Q.copy()


def save_home_q(q: np.ndarray, cart_pose: Optional[np.ndarray] = None, path: str = HOME_POSE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"home_q": [round(float(x), 5) for x in q[:6]]}
    if cart_pose is not None:
        payload["cart_pose"] = [round(float(x), 5) for x in cart_pose[:7]]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


@dataclass
class ArmObservation:
    timestamp: float
    joint_pos: np.ndarray        # (6,) rad
    joint_vel: np.ndarray        # (6,) rad/s
    joint_tau: np.ndarray        # (6,) Nm
    joint_ext_tau: np.ndarray    # (6,) Nm
    cart_pose: np.ndarray        # (7,) [x,y,z,qx,qy,qz,qw]
    gripper_pos: float           # m
    gripper_connected: bool
    servo: int
    fsm_state: str

    @property
    def state_7d(self) -> np.ndarray:
        return np.concatenate([self.joint_pos, [self.gripper_pos]]).astype(np.float32)


class SafeCarmA3:
    def __init__(
        self,
        ip: str = "10.42.0.101",
        port: int = 8090,
        timeout: float = 2.0,
        max_delta_rad: float = 0.06,
        max_ext_tau: float = 12.0,
        gripper_max_m: float = GRIPPER_MAX_M,
        limit_margin_rad: float = 0.03,
    ):
        self.ip = ip
        self.port = port
        self.timeout = timeout
        self.max_delta_rad = float(max_delta_rad)
        self.max_ext_tau = float(max_ext_tau)
        self.gripper_max_m = float(gripper_max_m)
        self.limit_lower = A3_LIMIT_LOWER + limit_margin_rad
        self.limit_upper = A3_LIMIT_UPPER - limit_margin_rad
        self.arm = None
        self._last_cmd_q: Optional[np.ndarray] = None

    def connect(self, read_only: bool = True) -> dict:
        from carm import CArmSingleCol  # type: ignore[import-not-found]

        self.arm = CArmSingleCol(self.ip, self.port, self.timeout, _validate_arm=False)
        deadline = time.time() + max(self.timeout, 2.0)
        while not self.arm.is_connected() and time.time() < deadline:
            time.sleep(0.05)
        if not self.arm.is_connected():
            raise RuntimeError(f"无法连接 CVTE A3 ({self.ip}:{self.port})")
        time.sleep(0.25)
        cfg = self.arm.get_config() or {}
        if "limit_lower" in cfg and len(cfg["limit_lower"]) == 6:
            self.limit_lower = np.array(cfg["limit_lower"], dtype=np.float64) + 0.03
            self.limit_upper = np.array(cfg["limit_upper"], dtype=np.float64) - 0.03
        st = self.arm.get_status() or {}
        if not read_only and int(st.get("servo", 0)) == 0:
            self.arm.set_ready()
            time.sleep(0.4)
        return self.arm.get_status() or {}

    def disconnect(self):
        if self.arm is not None:
            try:
                self.arm.disconnect()
            except Exception:
                pass
            self.arm = None

    def get_obs(self) -> ArmObservation:
        assert self.arm is not None
        st = self.arm.get_status() or {}
        reality = st.get("reality") or {}
        q = np.array(reality.get("pose") or self.arm.get_joint_pos() or [0.0] * 6, dtype=np.float64)
        dq = np.array(reality.get("vel") or [0.0] * 6, dtype=np.float64)
        tau = np.array(reality.get("torque") or [0.0] * 6, dtype=np.float64)
        ext = np.array(st.get("joint_external_tau") or [0.0] * 6, dtype=np.float64)
        pose = np.array(st.get("pose") or [0.0] * 7, dtype=np.float64)
        grp = st.get("gripper") or {}
        g_pos = float(grp.get("gripper_pos", 0.0))
        g_conn = bool(grp.get("is_connect", False))
        return ArmObservation(
            timestamp=time.time(),
            joint_pos=q[:6],
            joint_vel=dq[:6],
            joint_tau=tau[:6],
            joint_ext_tau=ext[:6],
            cart_pose=pose[:7],
            gripper_pos=g_pos,
            gripper_connected=g_conn,
            servo=int(st.get("servo", 0)),
            fsm_state=str(st.get("fsm_state", "")),
        )

    def set_mode(self, mode: int) -> int:
        assert self.arm is not None
        return self.arm.set_control_mode(int(mode))

    def set_gripper(self, pos_m: float, tau: float = 10.0) -> int:
        assert self.arm is not None
        pos_m = float(np.clip(pos_m, GRIPPER_MIN_M, self.gripper_max_m))
        return self.arm.set_gripper(pos_m, float(tau))

    def emergency_stop_safe(self):
        if self.arm is not None:
            try:
                self.arm.task_stop()
            except Exception:
                pass

    def check_safety(self, obs: ArmObservation) -> Optional[str]:
        if np.any(np.abs(obs.joint_ext_tau) > self.max_ext_tau):
            return f"外力矩超限: max={np.max(np.abs(obs.joint_ext_tau)):.2f} Nm > {self.max_ext_tau}"
        if not np.all(np.isfinite(obs.joint_pos)):
            return "关节状态含 NaN/Inf"
        return None

    def move_to_joint_smooth(self, target_q: np.ndarray, speed_level: float = 1.0) -> int:
        assert self.arm is not None
        q_safe = np.clip(np.asarray(target_q, dtype=np.float64), self.limit_lower, self.limit_upper)
        self.arm.set_speed_level(float(speed_level))
        self.arm.set_control_mode(MODE_POSITION)
        time.sleep(0.1)
        rc = self.arm.move_joint(q_safe.tolist(), is_sync=True)
        self._last_cmd_q = q_safe.copy()
        return rc

    def go_home(self, speed_level: float = 1.5, gripper_open_m: Optional[float] = 0.060) -> int:
        home_q = load_home_q()
        rc = self.move_to_joint_smooth(home_q, speed_level=speed_level)
        if gripper_open_m is not None:
            obs = self.get_obs()
            if obs.gripper_connected:
                self.set_gripper(gripper_open_m, tau=8.0)
        return rc

    def track_7d(self, action_7d: np.ndarray, current_obs: ArmObservation, dry_run: bool = True) -> Tuple[np.ndarray, float]:
        target_q = np.clip(np.asarray(action_7d[:6], dtype=np.float64), self.limit_lower, self.limit_upper)
        target_g = float(np.clip(action_7d[6], GRIPPER_MIN_M, self.gripper_max_m))

        ref_q = self._last_cmd_q if self._last_cmd_q is not None else current_obs.joint_pos
        delta = target_q - ref_q
        max_step = float(np.max(np.abs(delta)))
        if max_step > self.max_delta_rad:
            delta = np.clip(delta, -self.max_delta_rad, self.max_delta_rad)
            target_q = ref_q + delta
        target_q = np.clip(target_q, self.limit_lower, self.limit_upper)

        clamped = np.concatenate([target_q, [target_g]]).astype(np.float32)
        if not dry_run:
            assert self.arm is not None
            eeff_arg = target_g if current_obs.gripper_connected else -1.0
            self.arm.track_joint(target_q.tolist(), eeff_pos=eeff_arg)
        self._last_cmd_q = target_q.copy()
        return clamped, max_step


class CameraSource:
    """支持 rosbridge (/camera/color/compressed) 或 OpenCV (/dev/videoX) 双后端。"""

    def __init__(
        self,
        backend: str = "rosbridge",
        ros_host: str = "127.0.0.1",
        ros_port: int = 9091,
        topic: str = "/camera/color/compressed",
        device_index: int = 0,
        width: int = 640,
        height: int = 400,
    ):
        self.backend = backend
        self.ros_host = ros_host
        self.ros_port = ros_port
        self.topic = topic
        self.device_index = device_index
        self.width = width
        self.height = height

        self._lock = threading.Lock()
        self._frame_rgb: Optional[np.ndarray] = None
        self._stamp: float = 0.0
        self._running = False
        self._client = None
        self._sub = None
        self._cap = None
        self._thread = None

    def start(self, wait_sec: float = 5.0) -> Tuple[int, int]:
        self._running = True
        if self.backend == "rosbridge":
            import roslibpy

            self._client = roslibpy.Ros(host=self.ros_host, port=self.ros_port)
            self._client.run()
            t0 = time.time()
            while not self._client.is_connected and time.time() - t0 < wait_sec:
                time.sleep(0.05)
            if not self._client.is_connected:
                raise RuntimeError(f"rosbridge ws://{self.ros_host}:{self.ros_port} 连接超时")
            self._sub = roslibpy.Topic(self._client, self.topic, "sensor_msgs/msg/CompressedImage")
            self._sub.subscribe(self._on_ros_jpeg)
        elif self.backend == "opencv":
            import cv2

            self._cap = cv2.VideoCapture(self.device_index)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if not self._cap.isOpened():
                raise RuntimeError(f"无法打开 /dev/video{self.device_index}")
            self._thread = threading.Thread(target=self._cv_loop, daemon=True)
            self._thread.start()
        else:
            raise ValueError(f"不支持的相机后端: {self.backend}")

        t0 = time.time()
        while time.time() - t0 < wait_sec:
            img, _ = self.get_latest()
            if img is not None:
                return img.shape[1], img.shape[0]
            time.sleep(0.05)
        raise RuntimeError(
            f"在 {wait_sec}s 内未收到相机帧 (backend={self.backend}, topic={self.topic}, dev={self.device_index})"
        )

    def _on_ros_jpeg(self, msg):
        data = msg.get("data")
        if not data:
            return
        try:
            raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
            with self._lock:
                self._frame_rgb = arr
                self._stamp = time.time()
        except Exception:
            pass

    def _cv_loop(self):
        import cv2

        while self._running and self._cap is not None:
            ok, bgr = self._cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._frame_rgb = rgb
                    self._stamp = time.time()
            else:
                time.sleep(0.01)

    def get_latest(self) -> Tuple[Optional[np.ndarray], float]:
        with self._lock:
            if self._frame_rgb is None:
                return None, 0.0
            return self._frame_rgb.copy(), self._stamp

    def stop(self):
        self._running = False
        if self._sub is not None:
            try:
                self._sub.unsubscribe()
            except Exception:
                pass
        if self._client is not None:
            try:
                self._client.terminate()
            except Exception:
                pass
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass


if __name__ == "__main__":
    arm = SafeCarmA3()
    st = arm.connect(read_only=True)
    obs = arm.get_obs()
    print(f"[READ-ONLY OK] model={st.get('arm_name')} fsm={obs.fsm_state} servo={obs.servo} "
          f"gripper_conn={obs.gripper_connected} g={obs.gripper_pos:.4f}m")
    print("  joint_pos(rad):", np.round(obs.joint_pos, 4).tolist())
    print("  home_q(rad):   ", np.round(load_home_q(), 4).tolist())
    arm.disconnect()
