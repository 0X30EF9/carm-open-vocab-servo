#!/usr/bin/env python3
"""Pure SmolVLA Closed-Loop Evaluation in MuJoCo (ZERO oracle, ZERO IK).

Matches the deployed two-stage real-arm query schedule (`--plan-steps 0,14` by default)
and produces reports directly comparable to `reports/sim_eval_v7_report.json`.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
from safetensors.torch import load_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from carm_sim_env import CarmSimEnv, HOME_Q

TASK_PROMPT = "Pick up the green cube and lift it."
DEFAULT_PLAN_STEPS = (0, 14)


def parse_plan_steps(spec: str) -> tuple[int, ...]:
    steps = tuple(sorted({int(x.strip()) for x in spec.split(",") if x.strip()}))
    if not steps or steps[0] != 0:
        raise ValueError(f"--plan-steps must include step 0, got {spec!r}")
    return steps


def load_trained_smolvla(ckpt_dir: Path, which: str = "trainable_best.safetensors"):
    base = Path(os.environ.get("SMOLVLA_BASE_DIR", "models/base")).resolve()
    vlm  = Path(os.environ.get("SMOLVLM_DIR", "models/vlm")).resolve()
    cfg = PreTrainedConfig.from_pretrained(base)
    cfg.device = "cuda"
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(vlm)
    cfg.push_to_hub = False
    cfg.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 400, 640)),
    }
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (7,))}
    policy = SmolVLAPolicy.from_pretrained(base, config=cfg, strict=True, local_files_only=True)
    policy.float().eval()
    sd = load_file(ckpt_dir / which)
    policy.load_state_dict(sd, strict=False)
    stats_raw = json.loads((ckpt_dir / "stats.json").read_text(encoding="utf-8"))
    stats_t = {k: {f: torch.tensor(v, dtype=torch.float32) for f, v in d.items()} for k, d in stats_raw.items()}
    pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats_t)
    return policy, pre, post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path(__file__).resolve().parent / "checkpoints/smolvla_carm_a3_v7")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument(
        "--plan-steps",
        type=str,
        default="0,14",
        help="Comma-separated query steps (default '0,14' matches real-arm two-stage schedule)",
    )
    parser.add_argument(
        "--replan",
        type=int,
        default=None,
        help="Optional legacy periodic replan interval (overrides --plan-steps when set)",
    )
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=9090)
    parser.add_argument("--save-video", action="store_true", help="Save 3-episode side-by-side rollout MP4")
    args = parser.parse_args()

    plan_steps = None if args.replan is not None else parse_plan_steps(args.plan_steps)
    policy, pre, post = load_trained_smolvla(args.ckpt)
    env = CarmSimEnv()
    ee_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "link6")
    rng = np.random.default_rng(args.seed)

    episodes = []
    video_frames = []
    infer_ms = []

    for ep_i in range(args.episodes):
        obs = env.reset(rng=rng, randomize=True)
        cx, cy = env._init_cube_xy
        cyaw = env._init_cube_yaw
        policy.reset()
        max_cube_z = float(obs["cube_pos"][2])
        min_xy = 999.0
        min_tip_3d = 999.0
        chunk_buf = None
        chunk_idx = 0

        for step in range(args.max_steps):
            if plan_steps is not None:
                need_query = (step in plan_steps) or (chunk_buf is None) or (chunk_idx >= len(chunk_buf))
            else:
                need_query = (chunk_buf is None) or (chunk_idx >= args.replan) or (chunk_idx >= len(chunk_buf))

            if need_query:
                policy.reset()
                batch = {
                    "observation.images.wrist": torch.from_numpy(obs["wrist_rgb"].copy()).permute(2, 0, 1).float().div_(255.0),
                    "observation.state": torch.from_numpy(obs["state"].copy()),
                    "task": TASK_PROMPT,
                }
                t0 = time.perf_counter()
                with torch.inference_mode():
                    act_chunk = post(policy.predict_action_chunk(pre(batch)))[0].cpu().numpy()
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
                chunk_buf = act_chunk
                chunk_idx = 0

            act = chunk_buf[chunk_idx]
            chunk_idx += 1
            obs, info = env.step(act)
            max_cube_z = max(max_cube_z, float(info["cube_z"]))
            min_tip_3d = min(min_tip_3d, float(info["dist_tip_cube"]))
            if step >= 22:
                xy_dist = float(np.linalg.norm(env.data.xpos[ee_id][:2] - env.data.xpos[env.cube_body_id][:2]))
                min_xy = min(min_xy, xy_dist)

            if args.save_video and ep_i < 3:
                ov = env.render("overview")
                wr = obs["wrist_rgb"]
                panel = np.hstack([cv2.cvtColor(wr, cv2.COLOR_RGB2BGR), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)])
                cv2.putText(
                    panel,
                    f"Pure SmolVLA Closed-Loop | Ep {ep_i+1} Step {step+1} | cube_z={info['cube_z']*1000:.1f}mm",
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
                )
                video_frames.append(panel)

        ok = bool(info.get("cube_z", 0.0) >= 0.085)
        rec = {
            "ep": ep_i,
            "ok": ok,
            "cube_xy_mm": [round(cx * 1000.0, 1), round(cy * 1000.0, 1)],
            "cube_yaw_deg": round(math.degrees(cyaw), 1),
            "min_xy_mm": round(min_xy * 1000.0, 1),
            "min_tip_3d_mm": round(min_tip_3d * 1000.0, 1),
            "final_z_mm": round(float(info.get("cube_z", 0.0)) * 1000.0, 1),
            "max_z_mm": round(max_cube_z * 1000.0, 1),
        }
        episodes.append(rec)
        print(
            f"[EVAL {ep_i:02d}/{args.episodes}] {'OK  ' if ok else 'FAIL'} | cube={rec['cube_xy_mm']}mm "
            f"yaw={rec['cube_yaw_deg']:+5.1f}deg | min_xy={rec['min_xy_mm']:4.1f}mm | final_z={rec['final_z_mm']:5.1f}mm",
            flush=True,
        )

    env.close()
    n_pass = sum(1 for r in episodes if r["ok"])
    med_xy = float(np.median([r["min_xy_mm"] for r in episodes]))
    summary = {
        "model": args.ckpt.name,
        "seed": args.seed,
        "init_pose_q": HOME_Q.tolist(),
        "plan_steps": list(plan_steps) if plan_steps is not None else None,
        "replan_steps": args.replan,
        "max_steps": args.max_steps,
        "success_criterion": "final_cube_z_m >= 0.085",
        "error_reference": "min_xy_mm: min 2D distance between link6 flange XY and cube center XY for step >= 22",
        "success": n_pass,
        "total": args.episodes,
        "rate": round(n_pass / args.episodes, 4),
        "median_min_xy_mm": round(med_xy, 1),
        "infer_ms_median": round(float(np.median(infer_ms)), 1),
        "episodes": episodes,
    }
    out_json = args.ckpt / "sim_eval_report.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if video_frames:
        vid_path = args.ckpt / "smolvla_sim_rollout.mp4"
        h, w = video_frames[0].shape[:2]
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
        for f in video_frames:
            vw.write(f)
        vw.release()
        print(f"SAVED VIDEO: {vid_path} ({len(video_frames)} frames)")
    print("EVAL_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "episodes"}))


if __name__ == "__main__":
    main()
