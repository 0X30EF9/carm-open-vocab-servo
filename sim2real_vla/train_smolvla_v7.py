#!/usr/bin/env python3
# SmolVLA v7: Decoupled Two-Stage Training
#   - Stage 1 (t=0, HOME_Q -> p_look): sampled EXCLUSIVELY from noiseless deterministic v5 demos
#   - Stage 2 (t in {13,14,15}, p_look -> centered grasp/lift): sampled from v5 + DAgger-perturbed v6 demos (380 eps)
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np, torch
from safetensors.torch import save_file, load_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from train_smolvla import decode_jpeg, augment_sim2real


def sample_decoupled_batch(clean_eps, dagger_eps, bs: int, chunk: int, task: str, rng: np.random.Generator, augment: bool):
    imgs, states, actions = [], [], []
    all_stage2 = clean_eps + dagger_eps
    for _ in range(bs):
        r = float(rng.random())
        if r < 0.40:
            # Stage 1 (t=0): ONLY noiseless deterministic v5 trajectories!
            ep = clean_eps[int(rng.integers(0, len(clean_eps)))]
            t = 0
        elif r < 0.90:
            # Stage 2 (t in {13,14,15}): BOTH clean v5 AND DAgger-perturbed v6 trajectories!
            ep = all_stage2[int(rng.integers(0, len(all_stage2)))]
            t = int(rng.choice([13, 14, 14, 14, 15]))
        else:
            # Light regularization on clean trajectory frames (no noisy Stage-1 targets)
            ep = clean_eps[int(rng.integers(0, len(clean_eps)))]
            t = int(rng.integers(0, min(len(ep["states"]), 42)))

        T = len(ep["states"])
        rgb = decode_jpeg(ep["jpegs"][t])
        if augment:
            rgb = augment_sim2real(rgb, rng)
        imgs.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
        s = ep["states"][t].copy()
        if augment:
            s[:6] += rng.normal(0.0, 0.003, size=6).astype(np.float32)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-data", type=Path, required=True)
    ap.add_argument("--dagger-data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--seed", type=int, default=7070)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ds_clean = torch.load(args.clean_data, weights_only=False)
    ds_dagger = torch.load(args.dagger_data, weights_only=False)
    task = ds_clean["task"]
    # Keep exact v5 normalization stats for smooth warm-start!
    stats_raw = ds_clean["stats"]

    def split_eps(eps, seed):
        p = np.random.default_rng(seed).permutation(len(eps))
        nv = max(8, len(eps) // 18)
        return [eps[i] for i in p[nv:]], [eps[i] for i in p[:nv]]

    c_tr, c_val = split_eps(ds_clean["episodes"], 42)
    d_tr, d_val = split_eps(ds_dagger["episodes"], 43)
    print(f"[DATA v7] clean: tr={len(c_tr)} val={len(c_val)} | dagger: tr={len(d_tr)} val={len(d_val)}", flush=True)

    base = os.environ.get("SMOLVLA_BASE_DIR", "models/base")
    vlm = os.environ.get("SMOLVLM_DIR", "models/vlm")
    cfg = PreTrainedConfig.from_pretrained(base, local_files_only=True)
    cfg.vlm_model_name = vlm
    cfg.load_vlm_weights = False
    cfg.device = "cuda"
    cfg.chunk_size = 50
    cfg.n_action_steps = 50
    cfg.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 400, 640)),
    }
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (7,))}

    policy = SmolVLAPolicy.from_pretrained(base, config=cfg, strict=True, local_files_only=True)
    policy.float()
    if args.resume is not None:
        policy.load_state_dict(load_file(args.resume), strict=False)
        print(f"[RESUME] Warm-started from {args.resume}", flush=True)

    stats_t = {k: {f: torch.tensor(v, dtype=torch.float32) for f, v in d.items()} for k, d in stats_raw.items()}
    pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats_t)
    params = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(list(params.values()), lr=args.lr, weight_decay=1e-4, foreach=False)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stats.json").write_text(json.dumps(stats_raw, indent=2), encoding="utf-8")

    best_val = 1e9
    t0 = time.monotonic()
    policy.train()
    for step in range(1, args.steps + 1):
        if step <= 50:
            lr_now = args.lr * step / 50.0
        else:
            prog = (step - 50) / max(1, args.steps - 50)
            lr_now = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = sample_decoupled_batch(c_tr, d_tr, args.bs, cfg.chunk_size, task, rng, augment=True)
        opt.zero_grad(set_to_none=True)
        loss, _ = policy.forward(pre(batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            if step % 200 == 0 or step == args.steps:
                policy.eval()
                vl = []
                vrng = np.random.default_rng(777)
                with torch.inference_mode():
                    for _ in range(14):
                        vb = sample_decoupled_batch(c_val, d_val, args.bs, cfg.chunk_size, task, vrng, augment=False)
                        vloss, _ = policy.forward(pre(vb))
                        vl.append(float(vloss.item()))
                val_loss = float(np.mean(vl))
                policy.train()
                tag = ""
                if val_loss < best_val:
                    best_val = val_loss
                    save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, args.out / "trainable_best.safetensors")
                    tag = " [BEST]"
                print(f"[STEP {step:4d}/{args.steps}] train_loss={loss.item():.5f} lr={lr_now:.2e} elapsed={time.monotonic()-t0:.1f}s val_loss={val_loss:.5f}{tag}", flush=True)
            else:
                print(f"[STEP {step:4d}/{args.steps}] train_loss={loss.item():.5f} lr={lr_now:.2e} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, args.out / "trainable_last.safetensors")
    rep = {"task": task, "steps": args.steps, "lr": args.lr, "best_val_loss": round(best_val, 5), "total_train_s": round(time.monotonic()-t0, 1)}
    (args.out / "train_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("TRAIN_V7_DONE:", json.dumps(rep), flush=True)

if __name__ == "__main__":
    main()
