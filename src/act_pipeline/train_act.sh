#!/bin/bash
set -euo pipefail
DATASET_ROOT="${1:-$HOME/carm_act_lab/datasets/pick_v1}"
OUT_DIR="${2:-$HOME/carm_act_lab/runs/act_pick_v1}"
REPO_ID="${3:-local/carm_a3_pick_v1}"
STEPS="${4:-15000}"

export PYTHONUNBUFFERED=1
~/act_venv/bin/lerobot-train \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=act \
  --policy.device=cuda \
  --policy.repo_id="local/act_carm_a3" \
  --policy.push_to_hub=false \
  --output_dir="$OUT_DIR" \
  --job_name="act_carm_a3" \
  --batch_size=8 \
  --steps="$STEPS" \
  --save_freq=2500 \
  --save_checkpoint=true \
  --log_freq=50 \
  --num_workers=8 \
  --policy.use_amp=true \
  --seed=42 \
  --wandb.enable=false
