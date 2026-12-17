#!/usr/bin/env bash
# Ablation for the Retinex-guided U-Net: same budget for every run, one
# component removed at a time. Results go to results/ablation_v2/.
# Usage: bash scripts/run_ablation.sh [iters]
set -e
IT=${1:-8000}
PY=${PY:-python}
mkdir -p logs

run() {  # name, overrides...
  local name=$1; shift
  if [ -f checkpoints/abl2_$name/best.pth ]; then echo "skip $name"; return; fi
  echo ">> $name $(date +%H:%M)"
  $PY train.py --config configs/v2_lolv1.yaml --set name=abl2_$name iters=$IT val_every=2000 \
      workers=2 cache=false "$@" > logs/abl2_$name.log 2>&1
}

run full
run no_prior model.use_prior=false
run no_vgg   loss.w_vgg=0
run no_color loss.w_angle=0 loss.w_chroma=0
run no_aug   p_identity=0 exposure=null

for n in full no_prior no_vgg no_color no_aug; do
  $PY evaluate.py --methods abl2_$n --ckpt checkpoints/abl2_$n/best.pth --out results/ablation_v2 --save_images | grep dataset
done
# real photos: does the model leave already bright images alone?
$PY evaluate.py --methods $(for n in full no_prior no_vgg no_color no_aug; do echo -n "abl2_$n "; done) \
    --ckpt $(for n in full no_prior no_vgg no_color no_aug; do echo -n "checkpoints/abl2_$n/best.pth "; done) \
    --folder data/DICM --niqe --save_images --out results/ablation_v2 | grep dataset
