#!/usr/bin/env python3
# Aligned Oracle Demo Collector v5: exact calibrated wrist_cam, full tabletop workspace, yaw-free p_look.
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from carm_sim_env import CarmSimEnv, GRIPPER_MAX_M, downward_R

TASK_PROMPT = "Pick up the green cube and lift it."


def encode_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def rollout_oracle_episode(env: CarmSimEnv, rng: np.random.Generator) -> tuple[bool, dict]:
    obs = env.reset(rng=rng, randomize=True)
    cx, cy = env._init_cube_xy
    cyaw = env._init_cube_yaw
    R_look = downward_R(0.0)
    R_grasp = downward_R(cyaw)

    # At z=0.285 with yaw=0, wrist_cam is at (+98.7, +11.5, -75.7) mm from flange and tilted 18 deg back (-x),
    # so optical axis hits desk (z=15mm) at flange + (+36.0, +11.5) mm -> offset flange by (-0.036, -0.0115)!
    p_look  = np.array([cx - 0.038, cy - 0.010, 0.285], dtype=np.float64)
    p_pre   = np.array([cx,         cy,         0.255], dtype=np.float64)
    p_grasp = np.array([cx,         cy,         0.184], dtype=np.float64)  # tip_z = 14.0 mm (cube center 14.8 mm)
    p_lift  = np.array([cx,         cy,         0.295], dtype=np.float64)

    q_cur = obs["state"][:6].astype(np.float64)
    q_look, e1 = env.solve_ik_flange(p_look, R_look, q_init=q_cur)
    q_pre,  e2 = env.solve_ik_flange(p_pre,  R_grasp, q_init=q_look)
    q_grasp,e3 = env.solve_ik_flange(p_grasp,R_grasp, q_init=q_pre)
    q_lift, e4 = env.solve_ik_flange(p_lift, R_grasp, q_init=q_grasp)
    if max(e1, e2, e3, e4) > 0.0025:
        return False, {}

    slerp_look2pre = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R_look, R_grasp], axis=0)))

    actions = []
    # Phase 1 (14 steps): Move to centered yaw-free close-up look pose (cube huge & dead-center in wrist_cam!)
    for k in range(1, 15):
        u = 0.5 * (1.0 - math.cos(math.pi * k / 14.0))
        q = (1.0 - u) * q_cur + u * q_look
        actions.append(np.concatenate([q, [GRIPPER_MAX_M]]))
    # Phase 2 (10 steps): Shift forward to pre-grasp directly above cube while aligning wrist yaw to cube
    q_prev = q_look.copy()
    for k in range(1, 11):
        u = 0.5 * (1.0 - math.cos(math.pi * k / 10.0))
        p = (1.0 - u) * p_look + u * p_pre
        R_u = slerp_look2pre([u]).as_matrix()[0]
        q, _ = env.solve_ik_flange(p, R_u, q_init=q_prev)
        q_prev = q
        actions.append(np.concatenate([q, [GRIPPER_MAX_M]]))
    # Phase 3 (10 steps): Straight vertical Cartesian descent to grasp height (tip_z = 14.0 mm)
    for k in range(1, 11):
        u = k / 10.0
        p = (1.0 - u) * p_pre + u * p_grasp
        q, _ = env.solve_ik_flange(p, R_grasp, q_init=q_prev)
        q_prev = q
        actions.append(np.concatenate([q, [GRIPPER_MAX_M]]))
    # Phase 4 (8 steps): Close gripper firmly onto cube
    for k in range(1, 9):
        u = min(1.0, k / 5.0)
        g = (1.0 - u) * GRIPPER_MAX_M + u * 0.018
        actions.append(np.concatenate([q_grasp, [g]]))
    # Phase 5 (12 steps lift + 6 steps hold)
    q_prev = q_grasp.copy()
    for k in range(1, 13):
        u = 0.5 * (1.0 - math.cos(math.pi * k / 12.0))
        p = (1.0 - u) * p_grasp + u * p_lift
        q, _ = env.solve_ik_flange(p, R_grasp, q_init=q_prev)
        q_prev = q
        actions.append(np.concatenate([q, [0.018]]))
    for _ in range(6):
        actions.append(np.concatenate([q_lift, [0.018]]))

    jpegs, states, acts = [], [], []
    last_info = {}
    for act in actions:
        jpegs.append(encode_jpeg(obs["wrist_rgb"]))
        states.append(obs["state"].copy())
        acts.append(act.astype(np.float32))
        obs, last_info = env.step(act)

    ok = bool(last_info.get("cube_z", 0.0) >= 0.095)
    return ok, {
        "jpegs": jpegs,
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(acts, dtype=np.float32),
        "cube_xy": [cx, cy],
        "cube_yaw": cyaw,
        "final_cube_z": float(last_info.get("cube_z", 0.0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--seed", type=int, default=5050)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data/sim_grasp_demos_v5.pt")
    args = parser.parse_args()

    os.environ["MUJOCO_GL"] = "egl"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = CarmSimEnv()
    rng = np.random.default_rng(args.seed)

    episodes = []
    attempts = 0
    t0 = time.perf_counter()
    while len(episodes) < args.episodes:
        attempts += 1
        ok, ep = rollout_oracle_episode(env, rng)
        if ok:
            episodes.append(ep)
            if len(episodes) % 20 == 0 or len(episodes) == args.episodes:
                dt = time.perf_counter() - t0
                print(f"[COLLECT v5] {len(episodes):3d}/{args.episodes} ok ({attempts} tries, {len(episodes)/attempts*100:.1f}%, {dt:.1f}s)", flush=True)
        if attempts > args.episodes * 3:
            raise RuntimeError("Too many failed oracle attempts")

    env.close()
    total_frames = sum(len(ep["actions"]) for ep in episodes)
    torch.save({"task": TASK_PROMPT, "fps": 10, "episodes": episodes}, args.out)
    meta = {
        "episodes": len(episodes),
        "attempts": attempts,
        "oracle_success_rate": round(len(episodes) / attempts, 4),
        "total_frames": total_frames,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[COLLECT v5 DONE]", json.dumps(meta))


if __name__ == "__main__":
    main()
