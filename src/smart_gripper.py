#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVTE CARM A3 通用力控/停转检测夹爪模块。
解决原 GrabCtrlAbility 抓未知宽度物体必卡 30s 超时报错的问题：
通过实时融合 eeff_pos + eeff_vel + eeff_tau 在 <1.5s 内精准区分：
  - REACHED        : 到达目标开合宽度
  - GRASPED_OBJECT : 夹住物体停转保力（返回实测物体宽度与夹持力矩）
  - EMPTY_GRASP    : 闭合到底未夹到物体
  - TIMEOUT / ERROR
"""
import argparse
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carm_env import GRIPPER_MAX_M, GRIPPER_MIN_M, SafeCarmA3


@dataclass
class GripperResult:
    status: str                  # REACHED | GRASPED_OBJECT | EMPTY_GRASP | TIMEOUT | ERROR
    success: bool
    object_detected: bool
    target_width_m: float
    actual_width_m: float
    object_width_mm: Optional[float]
    peak_tau: float
    final_tau: float
    elapsed_s: float
    message: str


class SmartGripper:
    def __init__(self, arm, max_width_m: float = GRIPPER_MAX_M, min_width_m: float = GRIPPER_MIN_M):
        self.arm = arm
        self.max_width_m = float(max_width_m)
        self.min_width_m = float(min_width_m)

    def read_state(self):
        pos = float(self.arm.get_gripper_pos())
        vel = float(self.arm.get_gripper_vel())
        tau = float(self.arm.get_gripper_tau())
        return pos, vel, tau

    def move_to(
        self,
        target_width_m: float,
        tau: float = 10.0,
        timeout_s: float = 4.0,
        pos_tol_m: float = 0.0025,
        stall_vel_thresh: float = 0.002,
        stall_pos_eps_m: float = 0.0005,
        stall_hold_s: float = 0.25,
        min_motion_wait_s: float = 0.25,
        detect_grasp: bool = False,
        empty_width_m: float = 0.004,
    ) -> GripperResult:
        target = max(self.min_width_m, min(self.max_width_m, float(target_width_m)))
        if not self.arm.get_eeff_connect():
            return GripperResult("ERROR", False, False, target, -1.0, None, 0.0, 0.0, 0.0, "gripper not connected")

        p0, _, _ = self.read_state()
        closing = target < p0 - pos_tol_m
        rc = self.arm.set_gripper(target, float(tau))
        if rc != 1:
            return GripperResult("ERROR", False, False, target, p0, None, 0.0, 0.0, 0.0, f"set_gripper rc={rc}")

        t0 = time.time()
        peak_tau = 0.0
        stall_start = None
        last_pos = p0

        while True:
            now = time.time()
            elapsed = now - t0
            pos, vel, cur_tau = self.read_state()
            peak_tau = max(peak_tau, abs(cur_tau))

            # 1. Reached commanded width
            if abs(pos - target) <= pos_tol_m:
                if detect_grasp and closing and pos <= empty_width_m:
                    return GripperResult(
                        "EMPTY_GRASP", False, False, target, pos, None,
                        round(peak_tau, 3), round(cur_tau, 3), round(elapsed, 3),
                        f"Closed to {pos*1000:.1f}mm (<= {empty_width_m*1000:.1f}mm): no object grasped"
                    )
                return GripperResult(
                    "REACHED", True, False, target, pos, None,
                    round(peak_tau, 3), round(cur_tau, 3), round(elapsed, 3),
                    f"Reached {pos*1000:.1f}mm in {elapsed:.2f}s"
                )

            # 2. Stall detection (after initial acceleration window)
            if elapsed >= min_motion_wait_s:
                pos_moved = abs(pos - last_pos)
                is_still = (abs(vel) <= stall_vel_thresh) and (pos_moved <= stall_pos_eps_m)
                if is_still:
                    if stall_start is None:
                        stall_start = now
                    elif (now - stall_start) >= stall_hold_s:
                        # Stalled before reaching target!
                        if closing and pos > target + pos_tol_m:
                            return GripperResult(
                                "GRASPED_OBJECT", True, True, target, pos, round(pos * 1000.0, 2),
                                round(peak_tau, 3), round(cur_tau, 3), round(elapsed, 3),
                                f"Object grasped at width={pos*1000:.2f}mm (tau={cur_tau:.2f}N, peak={peak_tau:.2f}N)"
                            )
                        return GripperResult(
                            "REACHED", True, False, target, pos, None,
                            round(peak_tau, 3), round(cur_tau, 3), round(elapsed, 3),
                            f"Settled at {pos*1000:.2f}mm (target={target*1000:.1f}mm)"
                        )
                else:
                    stall_start = None
            last_pos = pos

            if elapsed >= timeout_s:
                return GripperResult(
                    "TIMEOUT", False, False, target, pos, None,
                    round(peak_tau, 3), round(cur_tau, 3), round(elapsed, 3),
                    f"Timeout at {pos*1000:.2f}mm (target={target*1000:.1f}mm)"
                )
            time.sleep(0.025)

    def open(self, width_m: float = 0.055, tau: float = 8.0) -> GripperResult:
        return self.move_to(width_m, tau=tau, detect_grasp=False)

    def grasp(self, min_width_m: float = 0.0, tau: float = 10.0, empty_width_m: float = 0.004) -> GripperResult:
        return self.move_to(min_width_m, tau=tau, detect_grasp=True, empty_width_m=empty_width_m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="运行安全空载开合与空抓判定测试")
    ap.add_argument("--grasp-test", action="store_true", help="闭合抓取测试（手放物体到夹爪中间测物体宽度与力矩）")
    args = ap.parse_args()

    env = SafeCarmA3()
    env.connect(read_only=(not (args.test or args.grasp_test)))
    g = SmartGripper(env.arm)
    try:
        p, v, t = g.read_state()
        print(f"[STATE] pos={p*1000:.2f}mm vel={v:.4f} tau={t:.3f}N")
        if args.test:
            for name, fn in [
                ("1. Open -> 55mm", lambda: g.open(0.055)),
                ("2. Mid  -> 30mm", lambda: g.move_to(0.030, tau=8.0)),
                ("3. Empty Grasp -> 0mm", lambda: g.grasp(0.0, tau=8.0)),
                ("4. Restore -> 50mm", lambda: g.open(0.050)),
            ]:
                r = fn()
                print(f"[{name}] {asdict(r)}")
        elif args.grasp_test:
            print("[GRASP] Closing with stall+torque detection...")
            r = g.grasp(0.0, tau=10.0)
            print(asdict(r))
    finally:
        env.disconnect()


if __name__ == "__main__":
    main()
