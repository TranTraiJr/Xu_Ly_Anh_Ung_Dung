#!/usr/bin/env bash
# Ablation study. Each run starts from configs/ours.yaml and changes one thing.
# Usage: bash scripts/run_ablation.sh [epochs]
set -e
EP=${1:-50}
PY=${PY:-python}
mkdir -p logs

run() {  # name, overrides...
  local name=$1; shift
  echo ">> $name"
  $PY train_dce.py --config configs/ours.yaml --set name=abl_$name epochs=$EP workers=0 "$@" > logs/abl_$name.log 2>&1
  $PY evaluate.py --methods abl_$name --ckpt checkpoints/abl_$name/best.pth --out results/ablation --no_lpips | tail -2
}

# 1) loss terms
run full
run no_spa  loss.w_spa=0
run no_col  loss.w_col=0
run no_tv   loss.w_tv=0
run no_ssim loss.w_ssim=0
run no_l1   loss.w_l1=0
run add_exp loss.w_exp=10
# 2) number of curve iterations
run iter4   n_iter=4
run iter12  n_iter=12
