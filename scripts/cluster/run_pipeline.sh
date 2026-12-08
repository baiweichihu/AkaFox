#!/usr/bin/env bash
set -euo pipefail

# Full resumable AkaFox training pipeline on single RTX 2080 Ti (11GB VRAM, FP16)
WORKDIR="${1:-$PWD}"
PY="${PY:-/homes/lliel/jev/bin/python}"
[ -x "$PY" ] || PY="$(which python3.9 || which python)"
export HF_HOME="${HF_HOME:-/homes/lliel/hf}"
export TMPDIR="${TMPDIR:-/homes/lliel/tmp}"
export HF_HUB_DISABLE_XET=1
mkdir -p "$TMPDIR"
cd "$WORKDIR"

RAW_DIR="${RAW_DIR:-data/raw_full}"
GRP_DIR="${GRP_DIR:-data/grp_full}"
VAL_DIR="${VAL_DIR:-data/val_fixed}"
GRP_CKPT="${GRP_CKPT:-runs/grp_full/grp.pt}"
BC_DIR="${BC_DIR:-runs/bc_maplenet_full}"
PPO_DIR="${PPO_DIR:-runs/ppo_akafox_full}"

echo "=== Step 1: Extract GRP kyoku records (500k games ≈ 18M rank samples) + fixed validation shards ==="
if [ ! -f "$GRP_DIR/grp_train.npz" ]; then
  "$PY" scripts/extract_dataset.py \
    --raw-dir "$RAW_DIR" \
    --out-dir "$GRP_DIR" \
    --limit-games 500000 \
    --val-ratio 0.02 \
    --workers 2 \
    --chunk-games 128 \
    --grp-only
fi

if [ ! -d "$VAL_DIR/val" ]; then
  "$PY" scripts/extract_dataset.py \
    --raw-dir "$RAW_DIR" \
    --out-dir "$VAL_DIR" \
    --limit-games 3000 \
    --val-ratio 0.2 \
    --only-split val \
    --shard-size 50000 \
    --workers 2 \
    --chunk-games 32
fi

echo "=== Step 2: Train Global Reward Predictor (GRP) ==="
"$PY" scripts/train_grp.py \
  --data-dir "$GRP_DIR" \
  --out "$GRP_CKPT" \
  --epochs 20 \
  --batch-size 4096 \
  --lr 1e-3 \
  --device cuda \
  --resume

echo "=== Step 3: Stage 1b BC + Belief Pretraining (21M MapleNet, FP16, streaming) ==="
# 2080 Ti 11GB fits batch_size=512 FP16 easily; grad_accum=2 -> effective batch 1024
"$PY" scripts/train_bc.py \
  --parquet-dir "$RAW_DIR" \
  --val-data-dir "$VAL_DIR" \
  --out-dir "$BC_DIR" \
  --preset default \
  --batch-size 512 \
  --grad-accum 2 \
  --max-steps 150000 \
  --lr 3e-4 \
  --min-lr 1e-5 \
  --warmup-steps 2000 \
  --eval-every 2000 \
  --save-every 2000 \
  --log-every 100 \
  --num-workers 1 \
  --device cuda \
  --amp \
  --compile \
  --augmented \
  --resume

echo "=== Step 4: Evaluate BC checkpoint in 1v3 Duplicate Arena vs mortal.onnx ==="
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

echo "=== Step 5: Stage 2 PPO + Oracle Critic + GRP PBRS + Opponent Pool ==="
"$PY" scripts/train_ppo.py \
  --bc-ckpt "$BC_BEST" \
  --grp-ckpt "$GRP_CKPT" \
  --mortal-onnx assets/mortal3/mortal.onnx \
  --out-dir "$PPO_DIR" \
  --iters 200 \
  --games-per-iter 256 \
  --batch-size 256 \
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
