#!/usr/bin/env python3
"""1:1 Sim2Real MuJoCo Environment for CVTE CARM A3 + Aurora 930 Wrist Camera."""
import math
import os
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_XML = Path(
    os.environ.get(
        "CARM_SIM_XML",
        str(Path(__file__).resolve().parent / "carm-mujoco/models/carm_a3_mjcf/carm_a3_sim2real.xml"),
    )
)
HOME_Q = np.array([0.0, 1.30, -1.00, 0.0, 1.05, 0.0], dtype=np.float64)
GRIPPER_MAX_M = 0.0655
FINGER_LEN_M = 0.170


def downward_R(yaw_rad: float = 0.0) -> np.ndarray:
    """Flange rotation pointing straight down (-Z_base) with tool +X aligned to yaw_rad."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([
        [c,  s,  0.0],
        [s, -c,  0.0],
        [0., 0., -1.0],
    ], dtype=np.float64)


class CarmSimEnv:
    def __init__(self, xml_path: Path = DEFAULT_XML, width: int = 640, height: int = 400):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_flange")
        self.tl_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip_left")
        self.tr_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip_right")
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "grasp_cube")
        self.tape_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "black_tape")
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.desk_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "wood_desk_mat")
        self.cube_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "green_cube_mat")
        self.light_main_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "light_main")

        # Save nominal camera & material parameters for domain randomization
        self._nom_cam_pos = self.model.cam_pos[self.cam_id].copy()
        self._nom_cam_quat = self.model.cam_quat[self.cam_id].copy()
        self._nom_desk_rgba = self.model.mat_rgba[self.desk_mat_id].copy()
        self._nom_cube_rgba = self.model.mat_rgba[self.cube_mat_id].copy()
        self._nom_light_pos = self.model.light_pos[self.light_main_id].copy()
        self._nom_light_diff = self.model.light_diffuse[self.light_main_id].copy()

        # Find cube freejoint qpos start index
        j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
        self.cube_qpos_adr = int(self.model.jnt_qposadr[j_id])
        self.q_lo = self.model.jnt_range[:6, 0].copy()
        self.q_hi = self.model.jnt_range[:6, 1].copy()

    def reset(
        self,
        rng: np.random.Generator | None = None,
        randomize: bool = True,
        cube_xy: tuple[float, float] | None = None,
        cube_yaw: float | None = None,
        show_tape: bool | None = None,
    ) -> dict:
        if rng is None:
            rng = np.random.default_rng()
        mujoco.mj_resetData(self.model, self.data)

        # Randomize cube inside realistic overhead camera FOV workspace
        if cube_xy is None:
            cx = float(rng.uniform(0.215, 0.345)) if randomize else 0.295
            cy = float(rng.uniform(-0.145, 0.145)) if randomize else 0.0
        else:
            cx, cy = float(cube_xy[0]), float(cube_xy[1])
        if cube_yaw is None:
            cyaw = float(rng.uniform(-math.pi / 4, math.pi / 4)) if randomize else 0.0
        else:
            cyaw = float(cube_yaw)

        # Place optional black tape distractor away from cube (or hide under floor)
        if show_tape is None:
            show_tape = bool(rng.random() < 0.65) if randomize else True
        if show_tape:
            for _ in range(20):
                tx = float(rng.uniform(0.215, 0.345)) if randomize else 0.265
                ty = float(rng.uniform(-0.145, 0.145)) if randomize else -0.105
                if math.hypot(tx - cx, ty - cy) >= 0.085:
                    self.model.body_pos[self.tape_body_id] = [tx, ty, 0.0]
                    break
            else:
                self.model.body_pos[self.tape_body_id] = [0.25, -0.14 if cy >= 0 else 0.14, 0.0]
        else:
            self.model.body_pos[self.tape_body_id] = [0.25, 0.0, -0.50]

        # Domain randomization (lighting, colors, slight wrist-cam flex matching real A3)
        if randomize:
            # Wood tone & brightness
            tone = rng.uniform(0.78, 1.18)
            tint = rng.uniform(0.94, 1.06, size=3)
            self.model.mat_rgba[self.desk_mat_id, :3] = np.clip(self._nom_desk_rgba[:3] * tone * tint, 0.2, 1.0)
            # Green cube color variation
            c_jit = np.array([rng.uniform(-0.04, 0.06), rng.uniform(-0.10, 0.12), rng.uniform(-0.05, 0.07)])
            self.model.mat_rgba[self.cube_mat_id, :3] = np.clip(self._nom_cube_rgba[:3] + c_jit, 0.05, 0.90)
            # Overhead light variation
            self.model.light_pos[self.light_main_id] = self._nom_light_pos + rng.uniform(-0.5, 0.5, size=3) * [1, 1, 0.3]
            self.model.light_diffuse[self.light_main_id] = np.clip(self._nom_light_diff * rng.uniform(0.75, 1.25), 0.15, 0.85)
            # Small wrist-camera flex jitter (±2.5 mm, ±1.2 deg)
            self.model.cam_pos[self.cam_id] = self._nom_cam_pos + rng.uniform(-0.0008, 0.0008, size=3)
            dq = Rotation.from_rotvec(rng.uniform(-0.005, 0.005, size=3))
            q_nom = Rotation.from_quat([self._nom_cam_quat[1], self._nom_cam_quat[2], self._nom_cam_quat[3], self._nom_cam_quat[0]])
            qn = (dq * q_nom).as_quat()
            self.model.cam_quat[self.cam_id] = [qn[3], qn[0], qn[1], qn[2]]
        else:
            self.model.mat_rgba[self.desk_mat_id] = self._nom_desk_rgba
            self.model.mat_rgba[self.cube_mat_id] = self._nom_cube_rgba
            self.model.light_pos[self.light_main_id] = self._nom_light_pos
            self.model.light_diffuse[self.light_main_id] = self._nom_light_diff
            self.model.cam_pos[self.cam_id] = self._nom_cam_pos
            self.model.cam_quat[self.cam_id] = self._nom_cam_quat

        # Initial arm pose near HOME_Q (slight jitter teaches closed-loop feedback!)
        q0 = HOME_Q.copy()
        if randomize:
            q0[:5] += rng.uniform([-0.04, -0.03, -0.03, -0.04, -0.04], [0.04, 0.03, 0.03, 0.04, 0.04])
            q0 = np.clip(q0, self.q_lo + 0.05, self.q_hi - 0.05)

        self.data.qpos[:6] = q0
        self.data.qpos[6] = GRIPPER_MAX_M * 0.5
        self.data.qpos[7] = GRIPPER_MAX_M * 0.5
        self.data.ctrl[:6] = q0
        self.data.ctrl[6] = GRIPPER_MAX_M * 0.5

        # Set green cube pose on tabletop
        adr = self.cube_qpos_adr
        self.data.qpos[adr:adr+3] = [cx, cy, 0.0148]
        self.data.qpos[adr+3:adr+7] = [math.cos(cyaw / 2.0), 0.0, 0.0, math.sin(cyaw / 2.0)]
        mujoco.mj_forward(self.model, self.data)
        # Let settle 25 physics steps (50 ms)
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        self._init_cube_xy = (cx, cy)
        self._init_cube_yaw = cyaw
        return self.get_obs()

    def get_state_7d(self) -> np.ndarray:
        """Exact match to real SafeCarmA3.state_7d: [j1..j6 (rad), gripper_width_m (0..0.0655)]."""
        q6 = self.data.qpos[:6].astype(np.float32)
        gw = float(np.clip(self.data.qpos[6] + self.data.qpos[7], 0.0, GRIPPER_MAX_M))
        return np.concatenate([q6, [gw]]).astype(np.float32)

    def render(self, camera: str = "wrist_cam") -> np.ndarray:
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def get_obs(self) -> dict:
        return {
            "wrist_rgb": self.render("wrist_cam"),
            "state": self.get_state_7d(),
            "cube_pos": self.data.xpos[self.cube_body_id].copy(),
        }

    def step(self, action_7d: np.ndarray, n_substeps: int = 50) -> tuple[dict, dict]:
        """Step 0.10 s (10 Hz) with smooth sub-step interpolation."""
        act = np.asarray(action_7d, dtype=np.float64)
        q_tgt = np.clip(act[:6], self.q_lo + 0.02, self.q_hi - 0.02)
        g_tgt = float(np.clip(act[6], 0.0, GRIPPER_MAX_M)) * 0.5
        q_start = self.data.ctrl[:6].copy()
        g_start = float(self.data.ctrl[6])
        for k in range(1, n_substeps + 1):
            a = k / n_substeps
            self.data.ctrl[:6] = (1.0 - a) * q_start + a * q_tgt
            self.data.ctrl[6] = (1.0 - a) * g_start + a * g_tgt
            mujoco.mj_step(self.model, self.data)
        obs = self.get_obs()
        cube_z = float(obs["cube_pos"][2])
        tip_mid = 0.5 * (self.data.site_xpos[self.tl_site_id] + self.data.site_xpos[self.tr_site_id])
        dist_tip_cube = float(np.linalg.norm(tip_mid - obs["cube_pos"]))
        info = {
            "cube_z": cube_z,
            "dist_tip_cube": dist_tip_cube,
            "lifted": cube_z >= 0.085,
        }
        return obs, info

    def solve_ik_flange(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: np.ndarray | None = None,
        max_iters: int = 60,
        damping: float = 1e-3,
    ) -> tuple[np.ndarray, float]:
        """Fast damped-least-squares Jacobian IK on ee_flange (used ONLY for oracle data collection)."""
        d_ik = mujoco.MjData(self.model)
        q = self.data.qpos[:6].copy() if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        for _ in range(max_iters):
            d_ik.qpos[:6] = q
            mujoco.mj_kinematics(self.model, d_ik)
            mujoco.mj_comPos(self.model, d_ik)
            p = d_ik.site_xpos[self.ee_site_id]
            R = d_ik.site_xmat[self.ee_site_id].reshape(3, 3)
            dp = target_pos - p
            R_err = target_R @ R.T
            dr = Rotation.from_matrix(R_err).as_rotvec()
            err = np.concatenate([dp, dr])
            if np.linalg.norm(dp) < 1e-4 and np.linalg.norm(dr) < 1e-3:
                break
            mujoco.mj_jacSite(self.model, d_ik, jacp, jacr, self.ee_site_id)
            J = np.vstack([jacp[:, :6], jacr[:, :6]])
            H = J.T @ J + damping * np.eye(6)
            dq = np.linalg.solve(H, J.T @ err)
            step_norm = np.linalg.norm(dq)
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q = np.clip(q + dq, self.q_lo + 0.03, self.q_hi - 0.03)
        d_ik.qpos[:6] = q
        mujoco.mj_kinematics(self.model, d_ik)
        pos_err = float(np.linalg.norm(target_pos - d_ik.site_xpos[self.ee_site_id]))
        return q, pos_err

    def close(self):
        self.renderer.close()
