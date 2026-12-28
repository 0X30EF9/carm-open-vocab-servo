#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 collect_drag.py 录制的 CVTE A3 拖动数据转换为 LeRobot 0.5.1 数据集。

动作构造：
  observation.state[t] = [j0..j5, gripper] at frame t (rad, m)
  action[t]            = [j0..j5, gripper_cmd] at frame t+1 (下一帧目标，拖动示教标准对齐)
"""
import argparse
import csv
import os
import shutil

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

NAMES = [f"j{i}" for i in range(6)] + ["gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="local/carm_a3_task")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--task", default="pick and place the object")
    ap.add_argument("--resize", type=str, default="keep", help="WxH, e.g. 480x360 or keep")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()

    eps = sorted(
        os.path.join(args.src, d)
        for d in os.listdir(args.src)
        if os.path.isdir(os.path.join(args.src, d)) and os.path.isfile(os.path.join(args.src, d, "data.csv"))
    )
    if not eps:
        raise SystemExit(f"在 {args.src} 下未找到有效 episode")

    first_img = sorted(os.listdir(os.path.join(eps[0], "images")))[0]
    with Image.open(os.path.join(eps[0], "images", first_img)) as im:
        W, H = im.size
    if args.resize != "keep":
        W, H = (int(x) for x in args.resize.lower().split("x"))

    if os.path.exists(args.root):
        if args.overwrite:
            shutil.rmtree(args.root)
        else:
            raise SystemExit(f"{args.root} 已存在，请加 --overwrite")

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features={
            "observation.images.front": {
                "dtype": "image" if args.no_videos else "video",
                "shape": (3, H, W),
                "names": ["channels", "height", "width"],
            },
            "observation.state": {"dtype": "float32", "shape": (7,), "names": NAMES},
            "action": {"dtype": "float32", "shape": (7,), "names": NAMES},
        },
        root=args.root,
        robot_type="cvte_carm_a3",
        use_videos=(not args.no_videos),
    )

    total = 0
    for idx, ep_dir in enumerate(eps, 1):
        with open(os.path.join(ep_dir, "data.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) < 5:
            print(f"[SKIP] {ep_dir}: too short ({len(rows)})")
            continue
        for t in range(len(rows) - 1):
            r = rows[t]
            r_next = rows[t + 1]
            im = Image.open(os.path.join(ep_dir, "images", r["image"])).convert("RGB")
            if im.size != (W, H):
                im = im.resize((W, H))
            state = np.array([float(r[f"j{i}"]) for i in range(6)] + [float(r["gripper"])], dtype=np.float32)
            action = np.array(
                [float(r_next[f"j{i}"]) for i in range(6)] + [float(r_next["gripper_cmd"])],
                dtype=np.float32,
            )
            ds.add_frame({
                "observation.images.front": np.asarray(im, dtype=np.uint8),
                "observation.state": state,
                "action": action,
                "task": args.task,
            })
        ds.save_episode()
        total += len(rows) - 1
        print(f"[{idx}/{len(eps)}] {os.path.basename(ep_dir)}: {len(rows)-1} frames")
    print(f"[DONE] total={total} frames -> {args.root}")


if __name__ == "__main__":
    main()
