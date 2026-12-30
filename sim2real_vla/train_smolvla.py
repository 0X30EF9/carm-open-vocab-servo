#!/usr/bin/env python3
"""Fine-tune local SmolVLAPolicy on X99 GTX TITAN X with Sim2Real visual augmentation."""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def decode_jpeg(buf: bytes) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def augment_sim2real(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast CPU photorealistic Sim2Real augmentation for wrist camera."""
    img = rgb.astype(np.float32)
    # 1. Brightness & contrast jitter
    alpha = float(rng.uniform(0.78, 1.24))
    beta = float(rng.uniform(-22.0, 22.0))
    img = np.clip(img * alpha + beta, 0.0, 255.0)
    # 2. Channel white-balance / saturation shift
    wb = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
    img = np.clip(img * wb, 0.0, 255.0)
    # 3. Mild sensor noise
    if rng.random() < 0.7:
        sigma = float(rng.uniform(1.5, 7.0))
        img = np.clip(img + rng.normal(0.0, sigma, img.shape).astype(np.float32), 0.0, 255.0)
    out = img.astype(np.uint8)
    # 4. Occasional slight optical blur
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0.6)
    # 5. Small random pixel translation (±6 px) simulating camera flex / mounting tolerance
    if False:
        dx = int(rng.integers(-6, 7))
        dy = int(rng.integers(-6, 7))
        if dx != 0 or dy != 0:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            out = cv2.warpAffine(out, M, (out.shape[1], out.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return out


def sample_batch(episodes, bs: int, chunk: int, task: str, rng: np.random.Generator, augment: bool):
    imgs, states, actions = [], [], []
    for _ in range(bs):
        ep = episodes[int(rng.integers(0, len(episodes)))]
        T = len(ep["states"])
        # Bias slightly toward approach/descent/grasp frames (first 75% of episode)
        t = int(rng.integers(0, max(1, int(T * 0.80)))) if rng.random() < 0.8 else int(rng.integers(0, T))
        rgb = decode_jpeg(ep["jpegs"][t])
        if augment:
            rgb = augment_sim2real(rgb, rng)
        imgs.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
        s = ep["states"][t].copy()
        if augment:
            # Tiny proprioception noise matching real encoder jitter
            s[:6] += rng.normal(0.0, 0.004, size=6).astype(np.float32)
        states.append(torch.from_numpy(s))
        idx = np.minimum(np.arange(t, t + chunk), T - 1)
        actions.append(torch.from_numpy(ep["actions"][idx].copy()))
    return {
        "observation.images.wrist": torch.stack(imgs, dim=0),
        "observation.state": torch.stack(states, dim=0),
        "action": torch.stack(actions, dim=0),
        "task": [task] * bs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data/sim_grasp_demos_v5.pt")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "checkpoints/smolvla_carm_a3_v5")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ds = torch.load(args.data, weights_only=False)
    task = ds["task"]
    stats_raw = ds["stats"]
    episodes = ds["episodes"]
    train_eps = episodes[:-8]
    val_eps = episodes[-8:]
    print(f"[DATA] task={task!r} train_eps={len(train_eps)} val_eps={len(val_eps)}", flush=True)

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
    policy.float()
    if args.resume is not None:
        from safetensors.torch import load_file
        policy.load_state_dict(load_file(args.resume), strict=False)
        print(f'[RESUME] Loaded weights from {args.resume}', flush=True)

    stats_t = {
        k: {f: torch.tensor(v, dtype=torch.float32) for f, v in d.items()}
        for k, d in stats_raw.items()
    }
    pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats_t)

    params = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=1e-4, foreach=False)
    warmup = min(100, args.steps // 10)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stats.json").write_text(json.dumps(stats_raw, indent=2), encoding="utf-8")

    chunk = cfg.chunk_size
    t0 = time.monotonic()
    best_val = float("inf")
    history = []

    for step in range(1, args.steps + 1):
        policy.train()
        batch = sample_batch(train_eps, args.bs, chunk, task, rng, augment=True)
        opt.zero_grad(set_to_none=True)
        loss, _ = policy(pre(batch))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.monotonic() - t0
            lr_now = sched.get_last_lr()[0]
            msg = f"[STEP {step:4d}/{args.steps}] train_loss={loss.item():.5f} lr={lr_now:.2e} elapsed={elapsed:.1f}s"
            val_loss = None
            if step % 200 == 0 or step == args.steps:
                policy.eval()
                vlosses = []
                with torch.inference_mode():
                    vrng = np.random.default_rng(999)
                    for _ in range(6):
                        vb = sample_batch(val_eps, args.bs, chunk, task, vrng, augment=False)
                        vl, _ = policy(pre(vb))
                        vlosses.append(float(vl.item()))
                val_loss = float(np.mean(vlosses))
                msg += f" val_loss={val_loss:.5f}"
                if val_loss < best_val:
                    best_val = val_loss
                    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, args.out / "trainable_best.safetensors")
                    msg += " [BEST]"
            print(msg, flush=True)
            history.append({"step": step, "train_loss": round(float(loss.item()), 5), "val_loss": round(val_loss, 5) if val_loss is not None else None, "elapsed_s": round(elapsed, 1)})

    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, args.out / "trainable_last.safetensors")
    report = {
        "task": task,
        "steps": args.steps,
        "batch_size": args.bs,
        "lr": args.lr,
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "best_val_loss": round(best_val, 5),
        "total_train_s": round(time.monotonic() - t0, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "gpu": torch.cuda.get_device_name(0),
        "history": history,
    }
    (args.out / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAIN_DONE:", json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
