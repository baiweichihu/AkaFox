#!/usr/bin/env bash
set -euo pipefail

# Train-only AkaFox Stage 2 pipeline for 16-vCPU + RTX 4090D (all Arena evals offloaded to local CPU)
WORKDIR="${1:-/root/autodl-tmp/akafox}"
PY="${PY:-/root/miniconda3/bin/python}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf}"
export TMPDIR="${TMPDIR:-/root/autodl-tmp/tmp}"
export HF_HUB_DISABLE_XET=1
mkdir -p "$TMPDIR"
cd "$WORKDIR"

GRP_CKPT="${GRP_CKPT:-runs/grp_full/grp.pt}"
BC_DIR="${BC_DIR:-runs/bc_maplenet_full}"
PPO_DIR="${PPO_DIR:-runs/ppo_akafox_full}"

BC_BEST="$BC_DIR/ckpt_best.pt"
[ -f "$BC_BEST" ] || BC_BEST="$BC_DIR/ckpt_latest.pt"
if [ ! -f "$BC_BEST" ]; then
  echo "[error] missing BC checkpoint: $BC_BEST" >&2
  exit 1
fi
if [ ! -f "$GRP_CKPT" ]; then
  echo "[error] missing GRP checkpoint: $GRP_CKPT" >&2
  exit 1
fi

echo "=== Stage 2 (Train-Only): PPO + Dual-Head Oracle Critic + GRP PBRS (--eval-every 0) ==="
"$PY" scripts/train_ppo.py \
  --bc-ckpt "$BC_BEST" \
  --grp-ckpt "$GRP_CKPT" \
  --mortal-onnx assets/mortal3/mortal.onnx \
  --out-dir "$PPO_DIR" \
  --iters 200 \
  --games-per-iter 256 \
  --batch-size 512 \
  --ppo-epochs 2 \
  --actor-lr 1e-5 \
  --critic-lr 5e-5 \
  --kl-coef 0.05 \
  --kl-min 0.005 \
  --ent-coef 0.01 \
  --critic-warmup-iters 3 \
  --pool-size 8 \
  --pool-save-every 5 \
  --eval-every 0 \
  --eval-games 0 \
  --save-every 2 \
  --device cuda \
  --amp \
  --resume

echo "=== Stage 2 Complete: Packaging export bundle (snapshots retained in $PPO_DIR/snapshots/) ==="
mkdir -p export
cp -f "$GRP_CKPT" "$BC_BEST" "$PPO_DIR/ppo_latest.pt" export/ 2>/dev/null || true
[ -f "$PPO_DIR/ppo_best.pt" ] && cp -f "$PPO_DIR/ppo_best.pt" export/ || true
cp -f "$BC_DIR/train_log.json" "$PPO_DIR/ppo_log.json" cluster_run.log export/ 2>/dev/null || true
ls -lh export/
df -h /root/autodl-tmp

echo "[pipeline] completed cleanly at $(date)"
if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[pipeline] AUTO_SHUTDOWN=1 -> shutting down in 10s..."
  sleep 10
  shutdown -h now
fi
