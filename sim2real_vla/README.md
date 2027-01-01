# Zero-Shot Sim2Real SmolVLA on CVTE CARM A3 (`sim` branch)

> **Zero Manual Teleoperation · Zero Real-World Demonstrations · Zero Runtime CV/IK**
>
> A 1:1 calibrated MuJoCo digital twin of the **CVTE CARM A3 (6-DoF) + Deptrum Aurora 930** wrist camera, automated domain-randomized Oracle demo generation, decoupled two-stage **SmolVLA** fine-tuning (`float32`, `3.26 GB` peak VRAM on GTX TITAN X 12 GB), and **9/10 (90.0%)** fully autonomous Zero-Shot Sim2Real real-hardware grasping across the full tabletop.

![Sim2Real SmolVLA v7 Overview](assets/sim2real_v7_overview.jpg)

---

## 1. Real-Hardware 10-Trial Autonomous Repeatability Benchmark (`SmolVLA v7`)

Protocol: Starting from `HOME_Q = [0, 1.30, -1.00, 0, 1.05, 0]`, each trial runs pure two-stage end-to-end SmolVLA v7 (`plan@[0, 14]`, zero runtime YOLO/SAM/IK). Whenever the CAN gripper encoder confirms an object is held (`17–38 mm`) at lift height (`>= 250 mm`), the arm autonomously relocates the cube to a **new unseen tabletop pose** (`x: 240–320 mm`, `y: -115..+115 mm`, `yaw: -30°..+25°`, spanning both sides of the black electrical tape distractor) and returns to `HOME_Q` with **zero human intervention**.

- **Success Rate**:
  - **Distinct-pose first-attempt**: **`8 / 9` (`88.9%`)** (Trial 7 clipped the edge at `[255, +115] mm` next to left cables; Trial 8 autonomously retried the same pose and succeeded)
  - **Total consecutive trials (incl. 1 autonomous retry)**: **`9 / 10` (`90.0%`)** in `557.0 s` (`0` safety violations, `0` table collisions; `min_fk_z = 180.7–191.1 mm`, fingertips `10.7–21.1 mm` above desk)
- **Grasp Position Error Definitions** (both independently recomputed by `python sim2real_vla/verify_sim2real_offline.py`):
  - **vs. Robot-Encoder Placement Ground Truth** (`PLACEMENTS`, Trials 2–10): Mean X bias **`+0.9 mm`**, median 2D XY error **`7.8 mm`** (best **`3.5 mm`**, **`5.4 mm`**, **`6.1 mm`**, **`6.7 mm`**)
  - **vs. `HOME_Q` Camera Projection** (`true_cube.xy_mm`, all 10 trials): Mean 2D XY error **`10.8 mm`**, median **`11.9 mm`** (includes `~6 mm` top-face perspective offset at `z = 29.5 mm`)
- **Inference Latency**: `340–421 ms` per 50-step chunk (`10 Hz` policy horizon = `5.0 s`) on GTX TITAN X 12 GB (`sm_52`, `float32`, `3.26 GB` peak VRAM)
- **One-Command CPU Verification (no GPU / no arm required)**:
  ```bash
  python sim2real_vla/verify_sim2real_offline.py
  ```

| Trial | Cube Ground-Truth Pose (mm, deg) | Close Flange XYZ (mm) | True Error (dx, dy) / 2D | Gripper Encoder | Lift Z | Outcome |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | `[243.5, -105.2]`, `0°` *(initial)* | `[232.0, -102.7, 181.6]` | `-11.5, +2.5` / `11.8 mm` | `20.27 mm` | `291.3 mm` | **PASS** |
| **02** | `[275.0, -105.0]`, `-20°` *(right)* | `[273.6, -101.8, 190.7]` | **`-1.4, +3.2` / `3.5 mm`** | `20.13 mm` | `294.5 mm` | **PASS** |
| **03** | `[240.0,  -85.0]`, `+18°` *(near-right)* | `[244.8,  -88.7, 189.3]` | **`+4.8, -3.7` / `6.1 mm`** | `20.27 mm` | `291.9 mm` | **PASS** |
| **04** | `[315.0,  -75.0]`, `-15°` *(far-right)* | `[308.6,  -58.3, 191.1]` | `-6.4, +16.7` / `17.9 mm` | `20.12 mm` | `290.7 mm` | **PASS** |
| **05** | `[320.0,  +10.0]`, `+25°` *(center-far)* | `[315.0,  +16.0, 185.3]` | **`-5.0, +6.0` / `7.8 mm`** | `19.53 mm` | `292.1 mm` | **PASS** |
| **06** | `[310.0,  +75.0]`, `-25°` *(far-left)* | `[315.4,  +68.9, 191.1]` | **`+5.4, -6.1` / `8.1 mm`** | `20.88 mm` | `293.1 mm` | **PASS** |
| **07** | `[255.0, +115.0]`, `+15°` *(left limit)* | `[261.5, +100.5, 195.6]` | `+6.5, -14.5` / `15.9 mm` | `13.99 mm` | `291.7 mm` | FAIL *(edge clip)* |
| **08** | `[255.0, +115.0]`, `+15°` *(auto-retry)* | `[251.5, +120.7, 190.7]` | **`-3.5, +5.7` / `6.7 mm`** | `19.08 mm` | `294.1 mm` | **PASS** |
| **09** | `[295.0, -115.0]`, `+22°` *(right limit)* | `[297.5,  -90.8, 194.2]` | `+2.5, +24.2` / `24.3 mm` | `18.89 mm` | `294.5 mm` | **PASS** |
| **10** | `[315.0,  +55.0]`, `-10°` *(left-back)* | `[320.2,  +56.5, 188.9]` | **`+5.2, +1.5` / `5.4 mm`** | `20.15 mm` | `290.9 mm` | **PASS** |

Raw JSON logs: [`reports/real_benchmark_10trials_v7.json`](reports/real_benchmark_10trials_v7.json).

### Real-Hardware Proof Captures (Zero-Shot Stage 0 → Stage 1 → Stage 2 Lift)

| Calibrated MuJoCo Twin (`HOME_Q`) | Real Aurora 930 (`HOME_Q`, Trial 10 Left-of-Tape) | Real Stage-1 Close-Up (`p_look`) | Real Stage-2 Mid-Air Lift (`290.9 mm`) |
| :---: | :---: | :---: | :---: |
| ![Sim Aligned](assets/sim_aligned_home.jpg) | ![Real Trial 10 Home](assets/real_trial10_step0.jpg) | ![Real Stage 1](assets/real_first_grasp_step14.jpg) | ![Real Lift](assets/real_trial10_after_lift.jpg) |

---

## 2. 1:1 MuJoCo Digital Twin Calibration (`models/carm_a3_sim2real.xml`)

Every millimeter and pixel of the MuJoCo digital twin was verified against the live CVTE CARM A3 controller before Sim2Real transfer:

| Calibration Item | Real Hardware | Calibrated MuJoCo Twin | Measured Agreement |
| :--- | :--- | :--- | :--- |
| **`HOME_Q` Flange FK** | `[183.210, -0.050, 398.620] mm` | `[183.217, -0.049, 398.620] mm` | **`0.007 mm`** (`link6 pos="0 0.102 0"`) |
| **`J6` Wrist Rotation Axis** | `q6 = ±0.5 rad → ∓29.2°` | `q6 = ±0.5 rad → ∓29.2°` | **`0.00°`** |
| **Wrist Camera Extrinsics** | `PARK_LEVELED` (`[98.65, -11.47, 75.71] mm`) | `quat="0.108193 0.703292 0.693559 0.112472"` | **`0.000°`** optical axis error |
| **Wrist Camera Intrinsics** | `fx=419.225, fy=420.012, cx=323.733, cy=185.150` | `focalpixel="419.225 420.012"`, `principalpixel="-3.733 14.850"` | **`du = +1.8 px, dv = -0.1 px`** (`~1.2 mm` on desk) |
| **Physics & Contact Solver** | 6-DoF position control + 170 mm pads | `integrator="implicitfast"`, native `gravcomp="1"`, `contype="0"` visual STLs | `0.02 mm` static tracking; **`100%` (380/380) Oracle success** |

---

## 3. Iteration & Ablation Log (`v4 → v8`)

Every design decision is backed by quantitative closed-loop simulation and real-hardware ablations (raw reports in [`reports/`](reports/)):

| Version | Key Architectural / Data Change | Sim Closed-Loop Eval | Real Hardware Result | Engineering Takeaway |
| :---: | :--- | :---: | :---: | :--- |
| **v4** | Implicitfast + `gravcomp=1`, 2-stage `plan@[0, 14]` (avoids blind low-Z replanning after cube exits FOV), `y ∈ [-85, +85] mm` | `9/12` (`75.0%`), `7.0 mm` | Shadow-Mode caught `11.1°` cam roll + `15 px` `cy` bug | Always verify real-vs-sim pixel projection before executing! |
| **v5** | Exact `PARK_LEVELED` OpenGL quat + `principalpixel="-3.733 14.850"` (`< 2 px` alignment), expanded full desk `y ∈ [-145, +145] mm` | `6/12` (`50.0%`), `13.3 mm` | **2/2 (`100%`)** first-try grasps, `-12..-20 mm` backward X bias | Uniform `t ∈ [0..59]` wasted `96%` of batches on unqueried timesteps; noiseless Stage 1 caused `step 14` covariate shift. |
| **v6** | Added `±25 mm` XY / `±18°` yaw DAgger perturbation at `p_look` + 85% keyframe-focused sampling (`t=0` & `t=13..15`) | `9/12` (`75.0%`), `9.1 mm` | Fixed X (`0.3 mm`), but noisy `t=0` target shrank Stage-1 Y (`-41 mm`) | Perturbing `p_look` injects unobservable label noise into `t=0` if Stage 1 & Stage 2 share the same perturbed episodes. |
| **v7 (Active)** | **Decoupled Two-Stage Training**: `t=0` sampled exclusively from noiseless `v5` (180 eps); `t ∈ {13,14,15}` from `v5 + v6` DAgger (380 eps) | **`10/12` (`83.3%`)**, `8.1 mm` | **`9/10` (`90.0%`)**, **`7.8 mm` median XY**, **`+0.7 mm` X bias** | Clean Stage-1 + DAgger Stage-2 combines sub-cm centering with robust closed-loop recovery across the full desk. |
| **v8 (Ablation)** | Closer `p_look` (`z=248 mm`), narrow `±4.5°` yaw jitter, `2.5×` `J6` loss weight | `10/12` (`83.3%`), `3.0 mm`, `3.4°` sim yaw | `2/5` (`40%`) on real arm (`reports/real_v8_yaw_ablation.json`) | Narrow `±4.5°` Stage-2 corridor + smaller FOV made real Stage-1 drift OOD; frozen VLM (`384×384` patches) attenuates real matte-cube yaw. **Rolled back to `v7`.** |

---

## 4. Reproducing the Full Sim2Real Pipeline

### 4.1 Prepare Official MuJoCo Meshes & Calibrated Scene
```bash
cd sim2real_vla
git clone https://github.com/cvte-robotics/carm-mujoco.git
cp models/carm_a3_sim2real.xml carm-mujoco/models/carm_a3_mjcf/carm_a3_sim2real.xml
# Generate matte oak wood texture (wood_desk.png) inside carm-mujoco/models/carm_a3_mjcf/meshes/
python build_scene.py
```

### 4.2 Collect Automated Domain-Randomized Oracle Demos (Zero Manual Teleop)
```bash
# 1) 180 clean deterministic Stage-1 trajectories (~55 s, 100% physics-verified)
MUJOCO_GL=egl python collect_sim_demos_v5.py --episodes 180 --out data/sim_grasp_demos_v5.pt

# 2) 200 DAgger-perturbed Stage-2 trajectories (~62 s, +/-25 mm XY, +/-15 mm Z, +/-18 deg yaw at step 14)
MUJOCO_GL=egl python collect_sim_demos_v6.py --episodes 200 --out data/sim_grasp_demos_v6.pt
```

### 4.3 Fine-Tune SmolVLA v7 (Decoupled Two-Stage Training)
Set `SMOLVLA_BASE_DIR` and `SMOLVLM_DIR` to your local `lerobot/smolvla_base` and `SmolVLM2-500M-Video-Instruct` paths:
```bash
# Stage A: Base full-workspace pre-adaptation (v5, ~12 min on GTX TITAN X 12 GB, 3.26 GB VRAM)
python train_smolvla.py \
  --data data/sim_grasp_demos_v5.pt \
  --out checkpoints/smolvla_carm_a3_v5 \
  --steps 1400 --bs 4 --lr 7e-5

# Stage B: Decoupled Clean-Stage1 + DAgger-Stage2 polish (v7, ~9.5 min)
python train_smolvla_v7.py \
  --clean-data data/sim_grasp_demos_v5.pt \
  --dagger-data data/sim_grasp_demos_v6.pt \
  --resume checkpoints/smolvla_carm_a3_v5/trainable_best.safetensors \
  --out checkpoints/smolvla_carm_a3_v7 \
  --steps 1000 --bs 4 --lr 4.5e-5
```

### 4.4 Deploy on Real CVTE CARM A3 + Aurora 930
1. Start the GPU inference server (defaults to `checkpoints/smolvla_carm_a3_v7`):
   ```bash
   MUJOCO_GL=egl python sim2real_vla_server.py --ckpt checkpoints/smolvla_carm_a3_v7 --host 0.0.0.0 --port 8765
   ```
2. Always run read-only **Shadow-Mode** first on the robot host (`min_flange_z >= 0.175 m` hard safety floor verified via real controller `forward_kine`):
   ```bash
   python sim2real_carm_client.py --server http://<GPU_HOST>:8765
   ```
3. Execute closed-loop two-stage `plan@[0, 14]` Sim2Real grasp:
   ```bash
   python sim2real_carm_client.py --server http://<GPU_HOST>:8765 --execute
   ```
