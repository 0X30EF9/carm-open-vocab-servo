#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVTE A3 拖动示教数采脚本（15 Hz 同步录制 RGB + 6 轴关节 + 夹爪 + 速度 + 力矩）。

安全设计：
  - 启动默认保持 POSITION(1) 锁位，绝不突然泄力；手扶稳机械臂后再按 [m] 进入拖动示教！
  - [h] 一键平稳回居中俯视 Home 并张开夹爪（保持锁位），方便每条示范严格同起点！

按键说明（终端无需回车）：
  [h]     平稳回到居中俯视 Home 位姿并张开夹爪（保持锁位）
  [m]     切换 拖动示教 MODE_DRAG(3) <-> 保持锁位 MODE_POSITION(1)
  [Space] 开始 / 结束当前 Episode 录制
  [g]     切换夹爪 张开(0.060m) / 闭合(0.004m)
  [c]     将当前关节位姿保存为新的 Home (home_pose.json)
  [d]     删除上一条录坏的 Episode
  [q]     安全退出（切回锁位并断开）
"""
import argparse
import csv
import os
import select
import shutil
import sys
import termios
import time
import tty

import numpy as np
from PIL import Image

from carm_env import (
    CameraSource,
    MODE_DRAG,
    MODE_POSITION,
    SafeCarmA3,
    load_home_q,
    save_home_q,
)


def next_ep_index(out_dir: str) -> int:
    if not os.path.isdir(out_dir):
        return 1
    nums = []
    for d in os.listdir(out_dir):
        if d.startswith("ep_") and d[3:].isdigit():
            nums.append(int(d[3:]))
    return max(nums, default=0) + 1


def poll_key() -> str:
    dr, _, _ = select.select([sys.stdin], [], [], 0.0)
    if dr:
        return sys.stdin.read(1)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="10.42.0.101")
    ap.add_argument("--out", default=os.path.expanduser("~/carm_act_lab/raw_data/pick_v1"))
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--cam", choices=["rosbridge", "opencv"], default="rosbridge")
    ap.add_argument("--topic", default="/camera/color/compressed")
    ap.add_argument("--ros-port", type=int, default=9091)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--gripper-open", type=float, default=0.060)
    ap.add_argument("--gripper-close", type=float, default=0.004)
    ap.add_argument("--home-speed", type=float, default=1.5)
    ap.add_argument("--no-enable", action="store_true", help="仅被动读取状态，不上使能")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cam = CameraSource(
        backend=args.cam,
        ros_port=args.ros_port,
        topic=args.topic,
        device_index=args.dev,
    )
    print(f"[INFO] 启动相机 backend={args.cam} ...")
    w, h = cam.start(wait_sec=6.0)
    print(f"[OK] 相机就绪: {w}x{h}")

    arm = SafeCarmA3(ip=args.ip)
    st = arm.connect(read_only=args.no_enable)
    obs = arm.get_obs()
    print(f"[OK] 机械臂已连接: {st.get('arm_name')} servo={obs.servo} gripper_conn={obs.gripper_connected}")
    print(f"[OK] 已载入 Home 位姿: {np.round(load_home_q(), 4).tolist()}")

    drag_on = False
    if not args.no_enable:
        arm.set_mode(MODE_POSITION)
        print("[SAFE] 当前为 POSITION(1) 锁位状态。请先扶稳机械臂，再按 [m] 进入拖动示教。")

    gripper_is_open = True
    gripper_cmd = args.gripper_open
    if not args.no_enable and obs.gripper_connected:
        arm.set_gripper(gripper_cmd, tau=8.0)

    recording = False
    ep_idx = next_ep_index(args.out)
    last_saved_dir = None
    rows = []
    ep_dir = ""
    img_dir = ""
    frame_idx = 0
    dt = 1.0 / args.fps

    print("\n=== [h]回Home | [m]拖动/锁位 | [Space]开始/停录 | [g]开合夹爪 | [c]存当前为Home | [d]删上条 | [q]退出 ===\n")
    old_tty = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            t_loop = time.time()
            k = poll_key()
            if k == "q":
                print("\n[INFO] 安全退出数采...")
                break
            elif k == "h" and not recording and not args.no_enable:
                print("\n[HOME] 切回锁位并慢速返回居中俯视 Home ...")
                drag_on = False
                rc = arm.go_home(speed_level=args.home_speed, gripper_open_m=args.gripper_open)
                gripper_is_open = True
                gripper_cmd = args.gripper_open
                print(f"[HOME DONE] rc={rc}（当前锁位，手扶稳后按 [m] 进拖动，再按 [Space] 开录）")
            elif k == "c" and not recording:
                o = arm.get_obs()
                save_home_q(o.joint_pos, o.cart_pose)
                print(f"\n[HOME SAVED] 新 Home 已写入 home_pose.json: {np.round(o.joint_pos, 4).tolist()}")
            elif k == " ":
                if not recording:
                    ep_dir = os.path.join(args.out, f"ep_{ep_idx:03d}")
                    img_dir = os.path.join(ep_dir, "images")
                    os.makedirs(img_dir, exist_ok=True)
                    rows = []
                    frame_idx = 0
                    recording = True
                    print(f"\n[REC START] ep_{ep_idx:03d} ...")
                else:
                    recording = False
                    csv_path = os.path.join(ep_dir, "data.csv")
                    fieldnames = (
                        ["frame", "timestamp", "image"]
                        + [f"j{i}" for i in range(6)]
                        + ["gripper", "gripper_cmd"]
                        + [f"vel{i}" for i in range(6)]
                        + [f"tau{i}" for i in range(6)]
                    )
                    with open(csv_path, "w", newline="", encoding="utf-8") as f:
                        w_csv = csv.DictWriter(f, fieldnames=fieldnames)
                        w_csv.writeheader()
                        w_csv.writerows(rows)
                    last_saved_dir = ep_dir
                    print(f"\n[REC SAVED] {ep_dir} ({len(rows)} frames, {len(rows)/args.fps:.1f}s) — 按 [h] 回 Home")
                    ep_idx += 1
            elif k == "g":
                gripper_is_open = not gripper_is_open
                gripper_cmd = args.gripper_open if gripper_is_open else args.gripper_close
                if not args.no_enable:
                    rc = arm.set_gripper(gripper_cmd, tau=10.0)
                    print(f"\n[GRIPPER] {'OPEN' if gripper_is_open else 'CLOSE'} -> {gripper_cmd:.4f}m (rc={rc})")
                else:
                    print(f"\n[GRIPPER-DRY] cmd={gripper_cmd:.4f}m")
            elif k == "m" and not args.no_enable:
                drag_on = not drag_on
                rc = arm.set_mode(MODE_DRAG if drag_on else MODE_POSITION)
                print(f"\n[MODE] {'DRAG(3) 可手拖' if drag_on else 'POSITION(1) 已锁位'} rc={rc}")
            elif k == "d" and not recording and last_saved_dir and os.path.isdir(last_saved_dir):
                shutil.rmtree(last_saved_dir)
                print(f"\n[DELETED] {last_saved_dir}")
                last_saved_dir = None
                ep_idx = next_ep_index(args.out)

            if recording:
                obs = arm.get_obs()
                rgb, img_ts = cam.get_latest()
                if rgb is not None and (time.time() - img_ts) < 0.5:
                    img_name = f"{frame_idx:06d}.jpg"
                    Image.fromarray(rgb).save(os.path.join(img_dir, img_name), quality=92)
                    row = {
                        "frame": frame_idx,
                        "timestamp": f"{obs.timestamp:.6f}",
                        "image": img_name,
                        "gripper": f"{obs.gripper_pos if obs.gripper_connected else gripper_cmd:.5f}",
                        "gripper_cmd": f"{gripper_cmd:.5f}",
                    }
                    for i in range(6):
                        row[f"j{i}"] = f"{obs.joint_pos[i]:.6f}"
                        row[f"vel{i}"] = f"{obs.joint_vel[i]:.6f}"
                        row[f"tau{i}"] = f"{obs.joint_tau[i]:.6f}"
                    rows.append(row)
                    frame_idx += 1
                    if frame_idx % int(max(1, args.fps)) == 0:
                        sys.stdout.write(f"\r  recording ep_{ep_idx:03d}: {frame_idx} frames | g={gripper_cmd:.3f}m ")
                        sys.stdout.flush()

            sleep_s = dt - (time.time() - t_loop)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        if not args.no_enable:
            try:
                arm.set_mode(MODE_POSITION)
            except Exception:
                pass
        cam.stop()
        arm.disconnect()


if __name__ == "__main__":
    main()
