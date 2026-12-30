#!/usr/bin/env python3
"""Guarded Sim2Real SmolVLA Client for Real CVTE CARM A3 + Aurora 930.

Default mode is --shadow (read-only: queries X99 SmolVLA with live Aurora 930 RGB + real state_7d
and verifies FK/safety without moving the arm). Pass --execute only after shadow-mode passes.
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

A3_LIMIT_LOWER = np.array([-2.92, 0.04, -3.10, -2.62, -1.52, -2.78], dtype=np.float64)
A3_LIMIT_UPPER = np.array([ 2.92, 3.10, -0.04,  2.62,  1.52,  2.78], dtype=np.float64)
GRIPPER_MAX_M = 0.0655
HOME_Q = np.array([0.0, 1.30, -1.00, 0.0, 1.05, 0.0], dtype=np.float64)


def query_vla(server_url: str, bgr: np.ndarray, state_7d: np.ndarray, task: str) -> tuple[np.ndarray, float]:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    payload = json.dumps({
        "image_jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "state_7d": [float(x) for x in state_7d],
        "task": task,
    }).encode("utf-8")
    req = urllib.request.Request(f"{server_url.rstrip('/')}/predict", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    assert res.get("ok"), f"VLA server error: {res}"
    return np.asarray(res["actions"], dtype=np.float64), float(res["infer_ms"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default=os.environ.get("VLA_SERVER_URL", "http://127.0.0.1:8765"))
    parser.add_argument("--task", default="Pick up the green cube and lift it.")
    parser.add_argument("--execute", action="store_true", help="Actually move the real CARM A3 arm (default: shadow mode)")
    parser.add_argument("--replan", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--max-step-rad", type=float, default=0.06, help="Hard per-10Hz-step joint clamp")
    parser.add_argument("--min-flange-z", type=float, default=0.175, help="Hard safety floor (170mm fingers => z_tip >= 5mm)")
    args = parser.parse_args()

    repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    from carm_env import SafeCarmA3, MODE_POSITION, load_home_q
    import websocket

    # Live Aurora 930 RGB via ROSBridge
    latest = {"img": None, "seq": 0}
    lock = threading.Lock()
    def on_open(ws):
        ws.send(json.dumps({"op": "subscribe", "topic": "/camera/color/compressed", "type": "sensor_msgs/CompressedImage"}))
    def on_msg(ws, msg):
        d = json.loads(msg)
        if d.get("topic") == "/camera/color/compressed" and "msg" in d:
            im = cv2.imdecode(np.frombuffer(base64.b64decode(d["msg"]["data"]), np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                with lock:
                    latest["img"] = im
                    latest["seq"] += 1
    ws = websocket.WebSocketApp("ws://127.0.0.1:9091", on_open=on_open, on_message=on_msg)
    threading.Thread(target=ws.run_forever, daemon=True).start()
    for _ in range(100):
        with lock:
            if latest["img"] is not None:
                break
        time.sleep(0.05)
    assert latest["img"] is not None, "Timed out waiting for Aurora 930 RGB"

    home_q = load_home_q()
    env = SafeCarmA3()
    env.connect(read_only=not args.execute)
    arm = env.arm
    try:
        if args.execute:
            arm.set_speed_level(1.0)
            arm.move_joint(home_q.tolist(), is_sync=True)
            arm.set_gripper(GRIPPER_MAX_M, 10.0)
            time.sleep(0.5)

        chunk = None
        c_idx = 0
        steps = args.max_steps if args.execute else 1
        for step in range(steps):
            q_cur = np.asarray(arm.get_joint_pos(), dtype=np.float64)
            g_cur = float(arm.get_gripper_pos()) if hasattr(arm, "get_gripper_pos") else GRIPPER_MAX_M
            state_7d = np.concatenate([q_cur, [np.clip(g_cur, 0.0, GRIPPER_MAX_M)]])
            with lock:
                bgr = latest["img"].copy()

            if step in (0, 14) or chunk is None or c_idx >= len(chunk):
                chunk, ms = query_vla(args.server, bgr, state_7d, args.task)
                c_idx = 0
                fk_mid, fk_end = [0.0] * 7, [0.0] * 7
                arm.forward_kine(1, chunk[min(15, len(chunk)-1), :6].tolist(), fk_mid)
                arm.forward_kine(1, chunk[-1, :6].tolist(), fk_end)
                print(f"[STEP {step:2d}] SmolVLA {ms:.1f}ms | q0_delta={np.round(chunk[0,:6]-q_cur, 3)} | fk@1.5s={np.round(fk_mid[:3], 3)} | fk@5s={np.round(fk_end[:3], 3)} | g_min={chunk[:,6].min()*1000:.1f}mm")

            act = chunk[c_idx]
            c_idx += 1
            q_cmd = np.clip(act[:6], q_cur - args.max_step_rad, q_cur + args.max_step_rad)
            q_cmd = np.clip(q_cmd, A3_LIMIT_LOWER, A3_LIMIT_UPPER)
            fk_cmd = [0.0] * 7
            arm.forward_kine(1, q_cmd.tolist(), fk_cmd)
            if fk_cmd[2] < args.min_flange_z:
                print(f"[SAFETY BLOCK] Predicted flange_z={fk_cmd[2]:.3f}m < floor {args.min_flange_z:.3f}m — halting!")
                break
            if args.execute:
                g_cmd = float(np.clip(act[6], 0.0, GRIPPER_MAX_M))
                arm.set_control_mode(MODE_POSITION)
                arm.track_joint(q_cmd.tolist(), eeff_pos=-1.0)
                if g_cmd < 0.038:
                    arm.set_gripper(0.014, 12.0)
                time.sleep(0.10)
    finally:
        if args.execute:
            try:
                arm.move_joint(home_q.tolist(), is_sync=True)
            except Exception:
                pass
        ws.close()
        env.disconnect()


if __name__ == "__main__":
    main()
