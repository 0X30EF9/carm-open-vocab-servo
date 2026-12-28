#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVTE A3 ACT 实时闭环推理脚本（默认 --dry-run，必须显式 --execute 才驱动真机）。
"""
import argparse
import time

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from carm_env import CameraSource, MODE_POSITION, SafeCarmA3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="pretrained_model 目录")
    ap.add_argument("--ip", default="10.42.0.101")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-delta", type=float, default=0.05, help="单步最大关节变化 rad")
    ap.add_argument("--max-ext-tau", type=float, default=12.0, help="关节外力矩急停阈值 Nm")
    ap.add_argument("--n-action-steps", type=int, default=0, help=">0 时覆盖 chunk 内执行步数")
    ap.add_argument("--cam", choices=["rosbridge", "opencv"], default="rosbridge")
    ap.add_argument("--topic", default="/camera/color/compressed")
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--no-go-home", action="store_true", help="--execute 时不先自动回 Home")
    ap.add_argument("--execute", action="store_true", help="真正驱动机械臂（不加则为安全 dry-run）")
    args = ap.parse_args()

    dry_run = not args.execute
    print(f"[MODE] {'DRY-RUN (只读推理)' if dry_run else 'LIVE EXECUTE (真机闭环! 请守在急停旁)'}")

    policy = ACTPolicy.from_pretrained(args.ckpt)
    if args.n_action_steps > 0:
        policy.config.n_action_steps = min(args.n_action_steps, int(policy.config.chunk_size))
    policy.eval()
    policy.reset()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.ckpt)
    print(f"[OK] 模型加载完成 device={policy.config.device} chunk={policy.config.chunk_size} n_action={policy.config.n_action_steps}")

    cam = CameraSource(backend=args.cam, topic=args.topic, device_index=args.dev)
    w, h = cam.start(wait_sec=6.0)
    print(f"[OK] 相机就绪: {w}x{h}")

    arm = SafeCarmA3(ip=args.ip, max_delta_rad=args.max_delta, max_ext_tau=args.max_ext_tau)
    arm.connect(read_only=dry_run)
    if not dry_run:
        if not args.no_go_home:
            print("[HOME] 先平稳返回居中俯视 Home 并张开夹爪...")
            arm.go_home(speed_level=1.5, gripper_open_m=0.060)
            time.sleep(0.5)
        arm.set_mode(MODE_POSITION)
        input(">>> 确认桌面物体就位、工作区净空且手在急停旁，按 Enter 开始闭环控制...")

    dt = 1.0 / args.fps
    step = 0
    try:
        while True:
            t0 = time.time()
            obs = arm.get_obs()
            err = arm.check_safety(obs)
            if err:
                print(f"\n[SAFETY STOP] {err}")
                arm.emergency_stop_safe()
                break
            rgb, img_ts = cam.get_latest()
            if rgb is None or (time.time() - img_ts) > 0.5:
                print("[WARN] 相机帧超时，跳过本帧")
                time.sleep(0.05)
                continue

            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            state_t = torch.from_numpy(obs.state_7d).unsqueeze(0)
            batch = pre({"observation.images.front": img_t, "observation.state": state_t})
            with torch.inference_mode():
                act_t = policy.select_action(batch)
            act_t = post(act_t)
            act_7d = act_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

            clamped, max_step = arm.track_7d(act_7d, obs, dry_run=dry_run)
            step += 1
            if step % 10 == 0 or dry_run:
                print(
                    f"[{step:04d}] max_step={max_step:.4f}rad "
                    f"q_cur={np.round(obs.joint_pos, 3).tolist()} -> "
                    f"q_cmd={np.round(clamped[:6], 3).tolist()} g={clamped[6]:.3f}m"
                )
            sleep_s = dt - (time.time() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[STOP] 收到 Ctrl+C，发送 task_stop()")
        arm.emergency_stop_safe()
    finally:
        cam.stop()
        arm.disconnect()


if __name__ == "__main__":
    main()
