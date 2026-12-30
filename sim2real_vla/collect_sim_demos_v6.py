#!/usr/bin/env python3
import argparse, json, math, os, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from scipy.spatial.transform import Rotation, Slerp
from carm_sim_env import CarmSimEnv, GRIPPER_MAX_M, downward_R

TASK_PROMPT = "Pick up the green cube and lift it."

def encode_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()

def rollout_dagger_episode(env: CarmSimEnv, rng: np.random.Generator) -> tuple[bool, dict]:
    obs = env.reset(rng=rng, randomize=True)
    cx, cy = env._init_cube_xy
    cyaw = env._init_cube_yaw

    # DAgger perturbation at p_look: teaches Stage 2 to visually cancel +/-25mm XY, +/-15mm Z, +/-18deg yaw errors!
    dx_jit = float(rng.uniform(-0.025, 0.025))
    dy_jit = float(rng.uniform(-0.025, 0.025))
    dz_jit = float(rng.uniform(-0.015, 0.015))
    yaw_jit = float(rng.uniform(-0.32, 0.32))

    R_look = downward_R(yaw_jit)
    R_grasp = downward_R(cyaw)

    p_look  = np.array([cx - 0.038 + dx_jit, cy - 0.010 + dy_jit, 0.285 + dz_jit], dtype=np.float64)
    p_pre   = np.array([cx,                  cy,                  0.255], dtype=np.float64)
    p_grasp = np.array([cx,                  cy,                  0.184], dtype=np.float64)
    p_lift  = np.array([cx,                  cy,                  0.295], dtype=np.float64)

    q_cur = obs["state"][:6].astype(np.float64)
    q_look, e1 = env.solve_ik_flange(p_look, R_look, q_init=q_cur)
    q_pre,  e2 = env.solve_ik_flange(p_pre,  R_grasp, q_init=q_look)
    q_grasp,e3 = env.solve_ik_flange(p_grasp,R_grasp, q_init=q_pre)
    q_lift, e4 = env.solve_ik_flange(p_lift, R_grasp, q_init=q_grasp)
    if max(e1, e2, e3, e4) > 0.0025:
        return False, {}

    slerp_l2p = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R_look, R_grasp], axis=0)))
    actions = []
    # Phase 1 (14 steps): HOME_Q -> perturbed p_look
    for k in range(1, 15):
        u = 0.5 * (1.0 - math.cos(math.pi * k / 14.0))
        q = (1.0 - u) * q_cur + u * q_look
        actions.append(np.concatenate([q, [GRIPPER_MAX_M]]))
    # Phase 2 (10 steps): Visual-servo correction from perturbed p_look -> exact centered p_pre over [cx, cy]
    q_prev = q_look.copy()
    for k in range(1, 11):
        u = 0.5 * (1.0 - math.cos(math.pi * k / 10.0))
        p = (1.0 - u) * p_look + u * p_pre
        R_u = slerp_l2p([u]).as_matrix()[0]
        q, _ = env.solve_ik_flange(p, R_u, q_init=q_prev)
        q_prev = q
        actions.append(np.concatenate([q, [GRIPPER_MAX_M]]))
    # Phase 3 (10 steps): Vertical descent to grasp center (tip_z = 14.0 mm)
    for k in range(1, 11):
        u = k / 10.0
        p = (1.0 - u) * p_pre + u * p_grasp
        q, _ = env.solve_ik_flange(p, R_grasp, q_init=q_prev)
        q_prev = q
        actions.append(np.concatenate([q, [GRIPPER_MAX_M]]))
    # Phase 4 (8 steps): Firm gripper close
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data/sim_grasp_demos_v6.pt")
    args = ap.parse_args()
    os.environ["MUJOCO_GL"] = "egl"
    env = CarmSimEnv()
    rng = np.random.default_rng(args.seed)
    episodes, attempts = [], 0
    t0 = time.perf_counter()
    while len(episodes) < args.episodes:
        attempts += 1
        ok, ep = rollout_dagger_episode(env, rng)
        if ok:
            episodes.append(ep)
            if len(episodes) % 25 == 0 or len(episodes) == args.episodes:
                print(f"[COLLECT v6] {len(episodes):3d}/{args.episodes} ok ({attempts} tries, {len(episodes)/attempts*100:.1f}%, {time.perf_counter()-t0:.1f}s)", flush=True)
        if attempts > args.episodes * 3:
            raise RuntimeError("Too many failed oracle attempts")
    env.close()
    all_s = np.concatenate([e["states"] for e in episodes], axis=0)
    all_a = np.concatenate([e["actions"] for e in episodes], axis=0)
    stats = {
        "observation.state": {"mean": all_s.mean(0).tolist(), "std": np.maximum(all_s.std(0), 1e-3).tolist()},
        "action": {"mean": all_a.mean(0).tolist(), "std": np.maximum(all_a.std(0), 1e-3).tolist()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"task": TASK_PROMPT, "fps": 10, "stats": stats, "episodes": episodes}, args.out)
    print(f"[COLLECT v6 DONE] {len(episodes)}/{attempts} ({100*len(episodes)/attempts:.1f}%), {len(all_s)} frames in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
