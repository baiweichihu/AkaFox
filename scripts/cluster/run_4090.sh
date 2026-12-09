#!/usr/bin/env bash
set -euo pipefail

# High-throughput AkaFox pipeline for 16-vCPU + RTX 4090D (24GB VRAM, 62GB RAM)
WORKDIR="${1:-/root/autodl-tmp/akafox}"
PY="${PY:-/root/miniconda3/bin/python}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf}"
export TMPDIR="${TMPDIR:-/root/autodl-tmp/tmp}"
export HF_HUB_DISABLE_XET=1
mkdir -p "$TMPDIR"
cd "$WORKDIR"

RAW_DIR="${RAW_DIR:-data/raw_full}"
GRP_DIR="${GRP_DIR:-data/grp_full}"
VAL_DIR="${VAL_DIR:-data/val_fixed}"
GRP_CKPT="${GRP_CKPT:-runs/grp_full/grp.pt}"
BC_DIR="${BC_DIR:-runs/bc_maplenet_full}"
PPO_DIR="${PPO_DIR:-runs/ppo_akafox_full}"

echo "=== Step 1: Ensure GRP + fixed validation shards ==="
if [ ! -f "$GRP_CKPT" ]; then
  if [ ! -f "$GRP_DIR/grp_train.npz" ]; then
    "$PY" scripts/extract_dataset.py \
      --raw-dir "$RAW_DIR" \
      --out-dir "$GRP_DIR" \
      --limit-games 500000 \
      --val-ratio 0.02 \
      --workers 12 \
      --chunk-games 128 \
      --grp-only
  fi
  "$PY" scripts/train_grp.py \
    --data-dir "$GRP_DIR" \
    --out "$GRP_CKPT" \
    --epochs 20 \
    --batch-size 4096 \
    --lr 1e-3 \
    --device cuda \
    --resume
else
  echo "Reusing existing GRP checkpoint: $GRP_CKPT"
fi

if [ ! -d "$VAL_DIR/val" ]; then
  "$PY" scripts/extract_dataset.py \
    --raw-dir "$RAW_DIR" \
    --out-dir "$VAL_DIR" \
    --limit-games 3000 \
    --val-ratio 0.2 \
    --only-split val \
    --shard-size 50000 \
    --workers 12 \
    --chunk-games 32
fi

echo "=== Step 3: Stage 1b BC + Belief Pretraining (21M MapleNet, 1024 batch, 8 workers) ==="
"$PY" scripts/train_bc.py \
  --parquet-dir "$RAW_DIR" \
  --val-data-dir "$VAL_DIR" \
  --out-dir "$BC_DIR" \
  --preset default \
  --batch-size 1024 \
  --grad-accum 1 \
  --max-steps 150000 \
  --lr 3e-4 \
  --min-lr 1e-5 \
  --warmup-steps 2000 \
  --eval-every 2000 \
  --save-every 2000 \
  --log-every 100 \
  --num-workers 8 \
  --device cuda \
  --amp \
  --compile \
  --augmented \
  --resume

echo "=== Step 4: Evaluate BC checkpoint in 1v3 Duplicate Arena vs mortal.onnx (GPU ORT) ==="
BC_BEST="$BC_DIR/ckpt_best.pt"
[ -f "$BC_BEST" ] || BC_BEST="$BC_DIR/ckpt_latest.pt"
"$PY" scripts/eval_arena.py \
  --champion-onnx assets/mortal3/mortal.onnx \
  --challenger-ckpt "$BC_BEST" \
  --num-games 400 \
  --device cuda \
  --amp \
  --out-json "$BC_DIR/arena_bc_400g.json" \
  --show-progress

echo "=== Step 5: Stage 2 PPO + Dual-Head Oracle Critic + GRP PBRS ==="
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
  --eval-every 10 \
  --eval-games 100 \
  --save-every 2 \
  --device cuda \
  --amp \
  --resume

echo "=== Step 6: Final 2000-game 1v3 Duplicate Arena Benchmark ==="
PPO_BEST="$PPO_DIR/ppo_best.pt"
[ -f "$PPO_BEST" ] || PPO_BEST="$PPO_DIR/ppo_latest.pt"
"$PY" scripts/eval_arena.py \
  --champion-onnx assets/mortal3/mortal.onnx \
  --challenger-ckpt "$PPO_BEST" \
  --num-games 2000 \
  --device cuda \
  --amp \
  --out-json "$PPO_DIR/arena_final_2000g.json" \
  --show-progress

echo "=== Step 7: Stage export bundle ==="
mkdir -p export
cp -f "$GRP_CKPT" "$BC_BEST" "$PPO_BEST" export/ 2>/dev/null || true
cp -f "$BC_DIR"/arena_*.json "$BC_DIR"/train_log.json "$PPO_DIR"/arena_*.json "$PPO_DIR"/ppo_log.json cluster_run.log export/ 2>/dev/null || true
ls -lh export/

echo "[pipeline] completed cleanly at $(date)"
if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "[pipeline] AUTO_SHUTDOWN=1 -> shutting down in 10s..."
  sleep 10
  shutdown -h now
fi
