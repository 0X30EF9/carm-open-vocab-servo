#!/usr/bin/env python3
"""Pure SmolVLA Closed-Loop Evaluation in MuJoCo (ZERO oracle, ZERO IK)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from carm_sim_env import CarmSimEnv

TASK_PROMPT = "Pick up the green cube and lift it."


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
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--replan", type=int, default=8, help="Execute N actions from chunk before re-querying SmolVLA")
    parser.add_argument("--max-steps", type=int, default=65)
    parser.add_argument("--seed", type=int, default=7777)
    args = parser.parse_args()

    policy, pre, post = load_trained_smolvla(args.ckpt)
    env = CarmSimEnv()
    rng = np.random.default_rng(args.seed)

    results = []
    video_frames = []
    infer_ms = []

    for ep_i in range(args.episodes):
        obs = env.reset(rng=rng, randomize=True)
        policy.reset()
        max_cube_z = float(obs["cube_pos"][2])
        min_tip_dist = 1e9
        chunk_buf = None
        chunk_idx = 0

        for step in range(args.max_steps):
            if chunk_buf is None or chunk_idx >= args.replan or chunk_idx >= len(chunk_buf):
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
            max_cube_z = max(max_cube_z, info["cube_z"])
            min_tip_dist = min(min_tip_dist, info["dist_tip_cube"])

            if ep_i < 3:
                ov = env.render("overview")
                wr = obs["wrist_rgb"]
                panel = np.hstack([cv2.cvtColor(wr, cv2.COLOR_RGB2BGR), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)])
                cv2.putText(panel, f"Pure SmolVLA Closed-Loop | Ep {ep_i+1} Step {step+1} | cube_z={info['cube_z']*1000:.1f}mm",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                video_frames.append(panel)

        success = bool(info["cube_z"] >= 0.085)
        rec = {
            "episode": ep_i + 1,
            "cube_xy_mm": [round(env._init_cube_xy[0]*1000, 1), round(env._init_cube_xy[1]*1000, 1)],
            "cube_yaw_deg": round(np.degrees(env._init_cube_yaw), 1),
            "final_cube_z_mm": round(info["cube_z"] * 1000.0, 1),
            "max_cube_z_mm": round(max_cube_z * 1000.0, 1),
            "min_tip_cube_mm": round(min_tip_dist * 1000.0, 1),
            "success": success,
        }
        results.append(rec)
        print(f"[EVAL {ep_i+1:2d}/{args.episodes}] {'PASS' if success else 'FAIL'} cube_xy={rec['cube_xy_mm']} final_z={rec['final_cube_z_mm']}mm max_z={rec['max_cube_z_mm']}mm min_dist={rec['min_tip_cube_mm']}mm", flush=True)

    env.close()
    n_pass = sum(1 for r in results if r["success"])
    summary = {
        "episodes": args.episodes,
        "success_count": n_pass,
        "success_rate_pct": round(100.0 * n_pass / args.episodes, 1),
        "infer_ms_median": round(float(np.median(infer_ms)), 1),
        "replan_steps": args.replan,
        "results": results,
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
    print("EVAL_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}))


if __name__ == "__main__":
    main()
