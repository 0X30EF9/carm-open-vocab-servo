# carm-open-vocab-servo

> **Open-Vocabulary Eye-in-Hand Visual Servoing, 1.5 mm-Clearance Peg-in-Hole Assembly, and Zero-Shot Sim2Real SmolVLA (`sim` branch) on a Real 6-DoF CVTE CARM A3 Cobot Arm**
>
> - **`main` 分支**：SAM3 开放词汇分割 + 多姿态 $AX=XB$ 手眼标定与水平自调平 + Eye-in-Hand 近距视觉伺服 + 力控夹爪，真机完成 `~1.5 mm` 间隙精密轴孔装配。
> - **`sim` 分支（[`sim2real_vla/README.md`](sim2real_vla/README.md)）**：1:1 标定 MuJoCo 数字孪生（`0.007 mm` FK 对齐 + `< 2 px` 相机像素对齐）+ 零人工遥操作自动 Oracle 采数 + 解耦两阶段 **SmolVLA v7** 微调，真机 10 轮全自动换位零样本 Sim2Real 抓取：**9 个独立位姿首次命中 `8/9 (88.9%)`，含 1 次无人工原位自恢复 `9/10 (90.0%)`**，相对编码器放点真值 2D 中位误差 **`7.8 mm`**（X 轴偏置 `+0.9 mm`）。

---

## 1. Real-Hardware Verification Highlights（真机验收实拍）

### 1.0 Live Demo GIFs（真机抓取与 1.5 mm 精密入孔动图）

| Closed-Loop Visual-Servo Grasp (`move_line_pose` + `SmartGripper`) | ~1.5 mm Radial-Clearance Peg-in-Hole Insertion (`\|dXY\| = 0.21 mm`, `\|dFz\| = 0.63 N`) |
| :---: | :---: |
| <img src="assets/videos/grasp_green_cube.gif" alt="Closed-loop grasp of green cube on CVTE CARM A3" width="320" /> | <img src="assets/videos/insert_1_5mm_hole.gif" alt="1.5mm radial clearance peg-in-hole insertion seated flush" width="320" /> |

> Full continuous 21.7 s HD video: [`assets/videos/carm_pih_demo.mp4`](assets/videos/carm_pih_demo.mp4) · Online web player: [al-1s.top/portfolio](https://al-1s.top/portfolio/)

### 1.1 High-Precision Peg-in-Hole Assembly (~1.5 mm Radial Clearance)
Task: Pick a `29.5 × 29.2 mm` green cube (diagonal `41.5 mm`) and insert it into the center hole of an unseen black electrical tape roll (inner diameter `~43–44 mm`, **radial clearance ~1.5 mm** at all four corners) with **no calibration board and no taught waypoints**.

| Iteration #1: Inner-Hole Contour Parallax (~2 mm on lower rim) | Iteration #2: Outer-Ellipse Concentric Fix (0.21 mm Servo, 100% Flush Seated) |
| :---: | :---: |
| ![Attempt 1](assets/pih_attempt1_rim_edge.jpg) | ![Attempt 2](assets/pih_attempt2_flush_seated.jpg) |
| Inner cardboard-wall occlusion & semantic boundary flicker (`D: 46.2 ↔ 41.9 mm`) pulled hole center `-2.5 mm`, catching one bottom corner on the rim. | Switched to razor-sharp outer black-on-wood contour `cv2.fitEllipse` + 3-step visual servo → **`\|dXY\| = 0.21 mm`**, insertion force **`\|dFz\| = 0.63 N`**, **100% flush seated on Attempt #0**. |

### 1.2 Open-Vocabulary Generalization & Automatic Hollow-Ring Rim Grasp

| Unseen IR-Absorbing Black Tape (`69.6%` Depth Holes, `68 mm` > `65.5 mm` Gripper Max) | Dual-Object Survey (`green cube` + `black tape`) | Close-Range Hole Servo (`\|dXY\| = 0.21 mm`) | Close-Range Cube Servo (`\|dXY\| = 1.52 mm`) |
| :---: | :---: | :---: | :---: |
| ![Black Tape Mask](assets/tape_sam3_mask.jpg) | ![Dual Survey](assets/pih_survey.jpg) | ![Hole Servo](assets/pih_hole_servo2.jpg) | ![Cube Servo](assets/pih_cube_servo2.jpg) |

### 1.3 Demo Media（实机演示媒体）
- [`assets/videos/grasp_green_cube.gif`](assets/videos/grasp_green_cube.gif) — 视觉伺服对准、笛卡尔直线下探与力控夹爪抓取绿方块
- [`assets/videos/insert_1_5mm_hole.gif`](assets/videos/insert_1_5mm_hole.gif) — `~1.5 mm` 间隙精密入孔、齐平落座与无碰张爪抬起
- [`assets/videos/carm_pih_demo.mp4`](assets/videos/carm_pih_demo.mp4)（或在线播放：[al-1s.top/portfolio](https://al-1s.top/portfolio/)）— 完整 21.7 s 连续实拍高清 MP4

---

## 2. Engineering Motivation: Quantifying the Legacy Open-Loop Ceiling

Before building a new stack, we audited the factory open-loop grasping pipeline (`YOLORealAbility + PointCloudSystem + ArmCtrlAbility + GrabCtrlAbility`) on the real **CVTE CARM A3 + Deptrum Aurora 930** hardware and exposed five root-cause bottlenecks:

| Dimension | Legacy Factory Pipeline | This Repo (`carm-open-vocab-servo`) |
| :--- | :--- | :--- |
| **Target Generalization** | Closed-set 16-class YOLO (`best-nmg.pt`); hallucinated `blplate` false positives on empty table/chessboard | **SAM3 text-prompted open-vocab segmentation** (`0.90–0.96` conf, 0 false positives on unseen objects) |
| **Depth & Orientation** | Single center pixel `depth[cy, cx]`, ignores lens distortion, no yaw/OBB; fails on holes or hollow rings | **Mask erosion + IQR median depth + `cv2.undistortPoints` + 3D top-surface OBB 4-DoF Yaw** (`95.6%` valid depth on cube; survives `69.6%` depth holes on black tape) |
| **Hand-Eye Calibration & Flex Ceiling** | Static single-image PnP (`dist=0`) with `+7.85 mm` Z bias; **$AX=XB$ rotation invariant proved `2.51°` non-rigid gravity-sag / wrist-flex** imposing a `~6.5 mm` open-loop ceiling | **10-pose spherical Look-At $AX=XB$ (`PARK`) + horizontal gravity-sag self-leveling (`2.531° → 0.0000°`) + 2–3 step Eye-in-Hand visual servo** (`\|dXY\| = 0.21–0.60 mm`) |
| **Descent & Geometry** | Joint-space arc (`move_joint`), fixed outer pinch only (impossible when `outer_diam > 65.5 mm`) | **Cartesian straight-line `move_line_pose`** + **automatic topological hollow-ring rim-grasp planner** + **same-yaw pick-place bias cancellation** |
| **Gripper Control** | Position-only poll (`\|pos - target\| <= 3 mm`) → **hangs 30 s and returns timeout error** whenever grabbing an unknown-width object | **Velocity-stall + torque fusion `SmartGripper`** → `GRASPED_OBJECT` / `EMPTY_GRASP` in **`0.43–0.85 s`** + post-lift zero-slip retention check |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Aurora 930 RGB-D<br/>640x400 @ 15Hz"] --> B["SAM3 Open-Vocab<br/>Text Segmentation"]
    B --> C["Mask Erosion + IQR Depth<br/>Undistort + 3D Top-Face OBB"]
    C --> D{"Hollow Ring<br/>D_out > 56mm?"}
    D -- "Yes (Tape/Cup)" --> E["Ring-Rim Planner<br/>Shift Y by +r_mid"]
    D -- "No (Solid)" --> F["4-DoF OBB Yaw<br/>(4-fold / 2-fold wrap)"]
    E --> G["Eye-in-Hand PBVS<br/>2-3 Step Visual Servo<br/>(|dXY| <= 1.0 mm)"]
    F --> G
    G --> H["Cartesian move_line_pose<br/>Vertical Descent"]
    H --> I["SmartGripper<br/>Vel-Stall + Torque Fusion"]
    I --> J["Vertical Lift &<br/>Slip Retention Check"]
    J --> K["Same-Yaw Peg-in-Hole<br/>Fz Force Guard + Micro-Search"]
```

### Key Algorithmic Insights
1. **$X$-Independent $AX=XB$ Rotation Invariant Diagnosis**: In `scripts/replay_offline_benchmark.py`, comparing $\theta(R_{A,ij})$ vs $\theta(R_{B,ij})$ across all 45 pairs of real captured poses proved that while single-view PnP is sub-pixel (`0.19–0.37 px`, camera RMS `0.271 px`), the lightweight quasi-direct-drive arm exhibits up to **`2.51°` non-rigid gravity sag / wrist cable flex** across large swings—mathematically proving why closed-loop visual servoing is mandatory for sub-millimeter manipulation.
2. **Same-Height, Same-Yaw Relative Bias Cancellation**: For the `~1.5 mm` clearance peg-in-hole task, both the target hole and the peg are visually servoed at the **identical camera height (`z_servo = 0.36 m`)** and **pick/place share the identical wrist yaw (`yaw_place == yaw_pick`)**, cancelling any residual static camera-to-flange offset $\varepsilon_x$:
   $$\Delta x_{\text{insert}} = (x_{\text{hole}}^{\text{cam}} + \varepsilon_x) - (x_{\text{cube}}^{\text{cam}} + \varepsilon_x) = x_{\text{hole}}^{\text{true}} - x_{\text{cube}}^{\text{true}}$$
3. **Zero-Interference Half-Inserted Release**: Since the `30 mm` cube protrudes `~17–18 mm` below the fingertips after a `12 mm` top grasp, stopping the fingertips **`+5 mm` above the tape rim** already inserts the cube bottom **`~12 mm` inside the hole** while allowing the fingers to open wide (`56 mm`) without touching the tape wall.

---

## 4. Offline Reproducibility (No Robot Arm / No GPU Required!)

Every calibration metric, rotation-invariant proof, and geometric claim in this repository is backed by **real captured hardware data** (`data/hand_eye_samples.npz`, `data/hand_eye_calib.json`, `data/last_grasp_run.json`) and can be independently reproduced on any CPU laptop in **< 2 seconds**:

```bash
pip install -r requirements.txt
python scripts/verify_all_offline.py
```

Expected verified output:
- Syntax compilation of all Python modules
- SE(3) downward quaternion, synthetic hollow-ring ellipse fitting (`< 0.5 px`), and pick-place bias-cancellation unit tests
- Full replay of `data/hand_eye_samples.npz` reproducing:
  - Single-view `solvePnP` RMSE: **`0.190 – 0.374 px`** (`calibrateCamera` RMS **`0.2707 px`**)
  - 45-pair $AX=XB$ rotation invariant: mean **`0.666°`**, max **`2.510°`**
  - Legacy YAML (`reproj=9.05 px, board_z=+7.85 mm`) vs `TSAI / PARK` (`reproj=7.17–7.23 px, board_z=+0.24–0.30 mm`)
  - Gravity-sag horizontal self-leveling: **`2.531° → 0.0000°`** (removing `-11.3 mm` forward X bias at `256 mm` servo range)

---

## 5. Real-Hardware Execution Guide (CVTE CARM A3 + Aurora 930)

Hardware stack tested:
- **Arm**: CVTE CARM A3 (`A3_DM86_C`, 6-DoF + CAN parallel gripper `maxWidth = 65.5 mm`, controller WebSocket `10.42.0.101:8090`)
- **Camera**: Eye-in-Hand Deptrum Aurora 930 RGB-D (`640×400 @ 15 Hz`, ROS 2 Jazzy + `rosbridge` `:9091`)
- **Workstation**: Ubuntu 24.04, RTX 5050 Laptop (8 GB VRAM; SAM3 `bfloat16` uses `3,410 MiB` VRAM, `~380–690 ms/frame`)

```bash
# 1. Safe dry-run & execution of multi-pose Eye-in-Hand AX=XB calibration
python src/calibrate_hand_eye.py --dry-run
python src/calibrate_hand_eye.py --execute --speed-level 1.0

# 2. Torque + velocity-stall gripper self-test (no 30s timeout!)
python src/smart_gripper.py --test

# 3. Open-vocabulary closed-loop grasp (solid or hollow ring automatically detected!)
python src/closed_loop_grasp.py --prompt "green cube" --mode hover
python src/closed_loop_grasp.py --prompt "green cube" --mode grasp --place-back
python src/closed_loop_grasp.py --prompt "black tape" --mode grasp --place-back

# 4. ~1.5 mm clearance Peg-in-Hole assembly (green cube -> black tape center hole)
python src/peg_in_hole_demo.py --pick "green cube" --hole "black tape" --check-only
python src/peg_in_hole_demo.py --pick "green cube" --hole "black tape"
```

---

## 6. Repository Structure

```text
carm-open-vocab-servo/
├── src/
│   ├── carm_env.py                      # Safe CVTE CARM A3 HAL (joint limits, drag mode, telemetry)
│   ├── calibrate_hand_eye.py            # Spherical Look-At AX=XB (5 solvers) + LM bundle adjustment
│   ├── smart_gripper.py                 # Torque + velocity-stall gripper state machine
│   ├── open_vocab_grasp_perception.py   # SAM3 + eroded IQR depth + undistort + 3D OBB + ring-rim planner
│   ├── closed_loop_grasp.py             # 4-stage Eye-in-Hand visual-servo closed-loop grasp
│   ├── peg_in_hole_demo.py              # Dual-target bias-cancelling visual servo + Fz-guarded insertion
│   └── act_pipeline/                    # Isolated drag-teleop + LeRobot ACT pipeline (next-stage comparison)
├── scripts/
│   ├── replay_offline_benchmark.py      # Standalone CPU replay of real hand_eye_samples.npz
│   └── verify_all_offline.py            # Full offline verification suite (syntax + math + data replay)
├── data/
│   ├── hand_eye_samples.npz             # Raw 10-pose robot FK + 400 subpixel chessboard corners
│   ├── hand_eye_calib.json              # Full multi-solver & PARK_LEVELED calibration report
│   ├── home_pose.json                   # Verified overhead tabletop Home joint pose
│   └── last_grasp_run.json              # Real black-tape rim-grasp run telemetry
└── assets/                              # Real verification photos & video showcase folder
```

## License
MIT License — see [LICENSE](LICENSE).
