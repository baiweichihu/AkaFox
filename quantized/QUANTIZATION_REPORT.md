# MapleNet ONNX Export & Quantization Report

Generated for AkaFox `MapleNet` (~20.97M params, 35 tokens = `[GLOBAL]` + 34 tiles, Suit-Aware 1D Conv Stem + 10-layer Pre-LN Transformer Encoder + Policy/Belief/Value heads).

All exported ONNX graphs use **Opset 17** (native `LayerNormalization`), dynamic batch axis `batch`, single float32 input `obs: (batch, 1012, 34)`, and preserve all four FP32 outputs:
- `policy_logits`: `(batch, 46)` (unmasked; legal action masking applied in `MapleNetOnnxEngine`)
- `tenpai_logits`: `(batch, 3)`
- `waits_logits`: `(batch, 3, 34)`
- `value`: `(batch,)`

---

## 1. Numerical Accuracy vs PyTorch FP32 (512 Real Val Decisions, `data/smoke_shards/val`)

### A. `bc_best_actor.pt` (83.93 MB FP32)

| Variant | Size (MB) | Compression | Policy Max Diff | Policy KL (mean) | Top-1 Agree | Tenpai Prob MAE | Tenpai GT BCE Δ | Waits Prob MAE | Value MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 84.08 | 1.00× | 0.000013 | 3.25e-9 | **100.00%** | 0.000000 | +1.5e-8 | 0.000000 | 0.000000 |
| `fp16` | 42.32 | **1.98×** | 0.0064 | 3.65e-8 | **100.00%** | 0.000017 | +3.2e-6 | 0.000032 | 0.000028 |
| `int8_dyn` (quint8) | **24.10** | **3.48×** | 0.3207 | 0.000170 | **99.80%** | 0.00209 | +0.00040 | 0.00431 | 0.00155 |
| `int8_dyn_keepheads` | **26.75** | **3.14×** | 0.3343 | **0.000127** | **99.41%** | **0.00122** | **+0.000029** | **0.00309** | 0.00155 |
| `int8_static` (QDQ 99.99%) | 28.55 | 2.94× | 0.9963 | 0.000253 | 99.41% | 0.00158 | +0.000075 | 0.00308 | 0.00129 |
| `int4_rtn_b128` (keepheads) | 19.92 | 4.21× | 3.3479 | 0.002534 | 98.44% | 0.00645 | +0.000667 | 0.00765 | 0.00339 |
| `int4_rtn_b32` (keepheads) | 21.86 | 3.84× | 0.6536 | 0.000588 | 99.22% | 0.00409 | -0.000082 | 0.00519 | 0.00213 |
| `int4_hqq_b32` (keepheads) | 23.89 | 3.51× | 1.0517 | 0.000419 | 98.83% | 0.00294 | +0.000759 | 0.00438 | 0.00216 |
| `int4_hqq_b32_all` | 19.08 | 4.40× | 1.0143 | 0.000656 | 98.83% | 0.00838 | +0.002213 | 0.00542 | 0.00649 |

### B. `iter_0100_actor.pt` (83.93 MB FP32, PPO Flagship)

| Variant | Size (MB) | Compression | Policy Max Diff | Policy KL (mean) | Top-1 Agree | Tenpai Prob MAE | Waits Prob MAE | Value MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 84.08 | 1.00× | 0.000013 | ~0 | **100.00%** | 0.000000 | 0.000000 | 0.000000 |
| `fp16` | 42.32 | **1.98×** | 0.0164 | ~0 | **100.00%** | 0.00002 | 0.00003 | 0.00004 |
| `int8_dyn` (quint8) | **24.10** | **3.48×** | 0.7395 | 0.000255 | **99.22%** | 0.00187 | 0.00481 | 0.00171 |
| `int8_dyn_keepheads` | **26.75** | **3.14×** | 0.7395 | **0.000219** | **99.41%** | **0.00156** | **0.00367** | 0.00171 |
| `int8_static` (QDQ 99.99%) | 28.55 | 2.94× | 0.5983 | 0.000386 | 99.02% | 0.00233 | 0.00334 | 0.00132 |

---

## 2. CPU Latency & Throughput Benchmark (AMD 8C/16T, `onnxruntime 1.31.0`, `torch 2.6.0+cpu`)

### 2 Threads (Simulating Hugging Face Spaces Free 2-vCPU Tier)

| Model | Size (MB) | `b=1` Policy (ms) | Speedup vs PT | `b=1` Policy+Belief (ms) | `b=32` Policy (ms) | `b=32` Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 83.93 | 19.81 | 1.00× | 20.78 | 257.74 | 1.00× |
| `onnx_fp32` | 84.08 | 10.47 | 1.89× | 10.73 | 238.85 | 1.08× |
| `onnx_fp16` | 42.32 | 11.67 | 1.70× | 11.14 | 243.19 | 1.06× |
| `onnx_int8_dyn` | **24.10** | **7.47** | **2.65×** | **7.33** | 175.05 | 1.47× |
| `onnx_int8_dyn_keepheads` | **26.75** | **7.43** | **2.67×** | **7.33** | 175.01 | 1.47× |
| `onnx_int8_static` | 28.55 | **7.39** | **2.68×** | 7.52 | **174.06** | **1.48×** |

### 4 Threads (Local Desktop/Laptop CPU)

| Model | Size (MB) | `b=1` Policy (ms) | Speedup vs PT | `b=1` Policy+Belief (ms) | `b=32` Policy (ms) | `b=32` Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 83.93 | 23.44 | 1.00× | 24.06 | 320.13 | 1.00× |
| `onnx_fp32` | 84.08 | 12.43 | 1.89× | 12.76 | 257.33 | 1.24× |
| `onnx_fp16` | 42.32 | 15.13 | 1.55× | 14.72 | 284.38 | 1.13× |
| `onnx_int8_dyn` | **24.10** | 9.83 | 2.39× | 9.35 | 207.25 | 1.54× |
| `onnx_int8_dyn_keepheads` | **26.75** | 9.99 | 2.35× | 10.10 | 202.16 | 1.58× |
| `onnx_int8_static` | 28.55 | **6.18** | **3.79×** | **6.39** | **114.93** | **2.79×** |

> **Note on CUDA Benchmark**: HKUST CSE cluster (`ugcnode01`/`ugcnode02`) currently returned `This account is currently not available.` (UNIX account inactive). Once on any CUDA host (cluster or 4090), run:
> ```bash
> PYTHONPATH=src python scripts/benchmark_maplenet_onnx.py \
>     --ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
>     --onnx-dir quantized/bc_best \
>     --prefix bc_best_maplenet \
>     --device cuda \
>     --out-json quantized/benchmarks/cuda_bench_bc.json
> ```

---

### INT4 (`MatMulNBits`) CPU Benchmark & Finding (2 Threads vs 4 Threads)

| Model | Size (MB) | 2T `b=1` +Belief (ms) | 2T `b=32` Policy (ms) | 4T `b=1` +Belief (ms) | 4T `b=32` Policy (ms) |
|---|---:|---:|---:|---:|---:|
| `onnx_int8_dyn_keepheads` (ref) | 26.75 | **6.96** | **168.16** | **5.24** | **104.52** |
| `onnx_int4_rtn_b128` | 19.92 | 13.95 | 402.85 | 9.44 | 270.53 |
| `onnx_int4_rtn_b32` | 21.86 | 12.33 | 353.20 | 8.91 | 246.28 |
| `onnx_int4_hqq_b32` | 23.89 | 49.90 | 280.85 | 28.51 | 168.16 |
| `onnx_int4_hqq_b32_all` | 19.08 | 52.79 | 287.28 | 31.39 | 189.53 |

> **INT4 Conclusion**: On x86 CPU (35-token compute-bound workload), `MatMulNBits` INT4 is **1.8×–7× slower than INT8** with 3–5× higher KL divergence and still ~19–22 MB on the 20.97M model (due to FP32 stem Conv1d + heads). For true `<10 MB` + fast CPU/browser deployment, compact/pruned architecture distillation + INT8 strictly dominates INT4.

---

## 3. Structured Pruning Sensitivity & Compact Architecture Size/Latency Probe (`bc_best`)

Measured on 512 real val samples (`quantized/pruning_analysis/pruning_sensitivity.json`):

1. **One-shot FFN Width Pruning (10L, zero fine-tuning)**:
   - `d_ff: 1536 → 1382` (10% pruned, 19.78M): **KL = 0.000014, Top-1 = 100.00%**, Tenpai MAE = 0.00037
   - `d_ff: 1536 → 1228` (20% pruned, 18.60M): **KL = 0.000172, Top-1 = 99.22%**, Tenpai MAE = 0.00122
   - `d_ff: 1536 → 1024` (33% pruned, 17.03M): KL = 0.001256, Top-1 = 98.05%, Tenpai MAE = 0.00298
2. **Layer Sensitivity Discovery (Critical for Belief)**:
   - Layers **4 and 7** are the most redundant (`KL = 0.0042–0.0050`, minimal Belief impact).
   - **Layer 9** (final block) has low Policy drop KL (`0.0046`), **but dropping it severely hurts Waits Belief** (`waits_gt_bce: 0.305 → 0.345`). Using joint Policy+Belief scoring keeps Layer 9 (`keep=[0, 1, 2, 3, 5, 6, 8, 9]`), cutting `8L x 1024` initial Waits MAE in half (`0.036 → 0.018`, initial Top-1 = 97.1% before distillation!).
3. **Measured Exact INT8 ONNX Sizes & 2-Thread CPU Latencies (Real Export Dry-Run)**:

| Architecture | Params | INT8 (`all`) Size | INT8 (`keepheads`) Size | 2T `b=1` Policy+Belief | Speedup vs Full PT FP32 |
|---|---:|---:|---:|---:|---:|
| Full `10L x d=384 x d_ff=1536` | 20.97M | 24.10 MB | 26.75 MB | 7.06 ms | ~3.0× |
| Pruned `8L x d=384 x d_ff=1024` | 14.27M | **17.32 MB** | **19.96 MB** | **5.29 ms** | **~4.0×** |
| Compact `6L x d=256 x d_ff=1024` (`small`) | 6.27M | **7.72 MB** | **8.90 MB** | **2.83 ms** | **~7.5×** |

---

## 4. 1v3 Duplicate Arena Parity (`bc_best` vs `mortal_v3`, 20 games / 5 dup-seeds, `seed=10000, key=20261208`)

| Variant | Rankings `[1st,2nd,3rd,4th]` | Avg Rank (±95% CI) | Avg Pt | Win | Deal-in | Riichi | Call | Tobi |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | `[4, 6, 6, 4]` | `2.5000 ± 0.4383` | `+4.50` | 22.33% | 11.17% | 16.99% | 30.58% | 0.00% |
| `onnx_fp32` | `[4, 6, 6, 4]` | `2.5000 ± 0.4383` | `+4.50` | 22.33% | 11.17% | 16.99% | 30.58% | 0.00% |
| `onnx_fp16` | `[4, 6, 6, 4]` | `2.5000 ± 0.4383` | `+4.50` | 22.33% | 11.17% | 16.99% | 30.58% | 0.00% |
| `onnx_int8_dyn` | `[4, 7, 6, 3]` | `2.4000 ± 0.4272` | `+13.50` | 23.12% | 12.06% | 16.58% | 30.15% | 5.00% |
| `onnx_int8_dyn_keepheads` | `[4, 7, 6, 3]` | `2.4000 ± 0.4272` | `+13.50` | 22.66% | 10.84% | 17.24% | 31.53% | 0.00% |
| `onnx_int8_static` | `[4, 7, 5, 4]` | `2.4500 ± 0.3601` | `+6.75` | 23.27% | 12.38% | 17.33% | 31.19% | 0.00% |

---

## 5. CUDA GPU Benchmark (RTX 4090 D & Tesla T4)

### RTX 4090 D (`onnxruntime-gpu 1.22.0`, `torch 2.5.1+cu124`, `quantized/benchmarks/cuda_bench_4090d_bc.json`)

| Model | Size (MB) | `b=1` Policy (ms) | `b=1` +Belief (ms) | `b=32` Policy (ms) | `b=32` Speedup | `b=64` Policy (ms) | `b=64` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 83.93 | 6.17 | 6.58 | 7.88 | 1.00× | 9.00 | 1.00× |
| `pytorch_amp_fp16` | 83.93 | 5.46 | 5.85 | 6.45 | 1.22× | 7.18 | 1.25× |
| `onnx_fp32` (CUDA EP) | 84.08 | **2.54** | **2.53** | **3.15** | **2.50×** | 5.08 | 1.77× |
| `onnx_fp16` (CUDA EP) | **42.32** | 3.06 | 3.08 | 3.68 | 2.14× | **4.30** | **2.09×** |
| `onnx_int8_dyn_keepheads` (CUDA EP) | 26.75 | 6.44 | 6.42 | 64.28 | 0.12× | 121.92 | 0.07× |

> **CUDA Finding**: Dynamic INT8 (`MatMulInteger` / `DynamicQuantizeLinear`) incurs heavy CPU-GPU ping-pong on CUDA EP (`b=32` is 8× slower than PyTorch). Always deploy **INT8 on CPU** and **FP16/FP32 ONNX on CUDA** (`onnx_fp16` reaches ~14,884 samples/s at `b=64` on 4090 D, and 4,055 samples/s at `b=32` on Tesla T4).

---

## 6. Structured Pruning & Knowledge Distillation Results (Teacher: `bc_best_actor.pt`)

### Distillation Convergence (Evaluated on `data/val_fixed`)

| Student Tier | Architecture | Params | Training Budget | Val Policy KL | Top-1 Agree vs Teacher | GT Action Acc | Tenpai Prob MAE | Waits Prob MAE |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **Candidate A** (`candA_8L`) | `8L × d=384 × d_ff=1024`, pruned `keep=[0,1,2,3,5,6,8,9]` | 14.27M (68.0%) | 8,000 steps (Colab T4) | **0.00260** | **98.06%** | 78.43% | **0.00490** | **0.01082** |
| **Candidate B** (`candB_6L_256`) | `6L × d=256 × d_ff=1024`, compact scratch KD | **6.27M (29.9%)** | 40,000 steps (RTX 4090 D) | **0.00660** | **97.11%** | **79.99%** | **0.01062** | **0.01965** |

### Post-Distillation ONNX Quantization Parity (vs Distilled PyTorch FP32, 512 Val Decisions)

| Model Variant | Size (MB) | Compression vs Teacher | Policy KL | Top-1 Agree | Tenpai MAE | Waits MAE | Value MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `candA_8L` `int8_dyn` | 17.32 | 4.85× | 0.000137 | 100.00% | 0.00180 | 0.00315 | 0.00120 |
| **`candA_8L` `int8_dyn_keepheads`** | **19.96** | **4.20×** | **0.000102** | **100.00%** | **0.00112** | **0.00249** | **0.00120** |
| `candB_6L_256` `int8_dyn` | 7.72 | 10.87× | 0.000183 | 99.22% | 0.00272 | 0.00283 | 0.00106 |
| **`candB_6L_256` `int8_dyn_keepheads`** | **8.90** | **9.43×** | **0.000158** | **99.61%** | **0.00261** | **0.00209** | **0.00106** |

---

## 7. Final 400-Game 1v3 Duplicate Arena Comparison (`seed_start=20000, seed_key=20261225`, vs 3× Mortal v3)

All four models were evaluated on the **exact same 100 duplicate seeds (400 games)** against 3× `mortal_v3_champ`:

| Model | Size (MB) | Rankings `[1st,2nd,3rd,4th]` | Avg Rank (±95% CI) | Avg Pt (±95% CI) | Win | Deal-in | Riichi | Call | Tobi |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`bc_full_pt_fp32`** (Teacher FP32) | 83.93 | `[94, 96, 89, 121]` | `2.5925 ± 0.0959` | `-8.89 ± 7.28` | 20.86% | 13.19% | 19.14% | 29.78% | 9.50% |
| **`bc_full_int8`** (10L PTQ INT8) | 26.75 | `[94, 105, 77, 124]` | `2.5775 ± 0.0962` | `-8.89 ± 7.42` | 21.12% | 13.32% | 19.41% | 30.16% | 10.00% |
| **`candA_8L_int8`** (8L Pruned+KD INT8) | **19.96** | `[97, 99, 102, 102]` | **`2.5225 ± 0.0862`** | **`-1.46 ± 6.50`** | **21.44%** | **12.82%** | 19.12% | 30.02% | **8.00%** |
| **`candB_6L_256_int8`** (`<10MB` 6L-256 KD INT8) | **8.90** | `[88, 101, 106, 105]` | **`2.5700 ± 0.0865`** | **`-4.28 ± 6.96`** | 21.29% | 13.77% | 18.84% | 29.77% | 8.25% |

> **Key Conclusion**: Every compressed tier preserves playing strength with **zero statistically significant regression** vs the 83.93 MB PyTorch FP32 teacher. Even the **8.90 MB** (`9.4×` smaller) `candB_6L_256_int8` achieves `2.5700` avg rank / `-4.28` avg pt vs teacher's `2.5925` / `-8.89`, while `candA_8L_int8` (`19.96 MB`) achieves the strongest score (`2.5225` / `-1.46`)!

---

## 8. Final Local CPU Tier Benchmark (`quantized/benchmarks/cpu_bench_final_tiers.json`)

| Tier | Size (MB / MiB) | 2T `b=1` +Belief | 2T Speedup | 2T `b=32` +Belief | 4T `b=1` +Belief | 4T Speedup | 4T `b=32` +Belief |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bc_full_pt_fp32` | 83.93 / 80.05 | 21.62 ms | 1.00× | 252.00 ms (127 sps) | 13.82 ms | 1.00× | 178.85 ms (179 sps) |
| `bc_full_int8_kh` | 26.75 / 25.51 | 7.04 ms | 3.07× | 180.44 ms (177 sps) | 5.13 ms | 2.69× | 105.95 ms (302 sps) |
| **`candA_8L_int8_kh`** | **19.96 / 19.04** | **5.14 ms** | **4.21×** | **120.75 ms (265 sps)** | **4.06 ms** | **3.40×** | **69.52 ms (460 sps)** |
| **`candB_6L_256_int8_kh`** | **8.90 / 8.49** | **2.78 ms** | **7.78×** | **55.05 ms (581 sps)** | **2.11 ms** | **6.55×** | **34.64 ms (924 sps)** |

---

## 9. Standardized Release Bundle (`quantized/release/`) & Deployment Recommendations

All verified release artifacts are packaged under `quantized/release/` with `model_meta.json` (`kind="akafox"`, `obs_version=4`, `has_belief=true`, SHA256, and benchmark metadata) and `MANIFEST.json`, verified against `ModelRegistry`:

1. **Hugging Face Spaces (2 vCPU) & Local Desktop Playground — Recommended Default**:
   - `quantized/release/akafox_maplenet_candA_8L_int8/akafox_maplenet_8L_int8.onnx` (**19.96 MB**, 4.2× smaller, **5.14 ms** on 2T CPU, best 400g Arena `2.5225` rank / `-1.46` pt, `98.06%` teacher agreement).
2. **Mobile / Browser (WASM / WebGPU) / Ultra-Fast Edge (`<10 MB` Sweet Spot)**:
   - `quantized/release/akafox_maplenet_candB_6L_256_int8/akafox_maplenet_6L_256_int8.onnx` (**8.90 MB**, 9.4× smaller, **2.78 ms** on 2T CPU / **2.11 ms** on 4T CPU, 400g Arena `2.5700` rank / `-4.28` pt, `97.11%` teacher agreement).
3. **Zero-Training Full-Architecture PTQ Backup**:
   - `quantized/release/akafox_maplenet_full_int8/akafox_maplenet_full_int8.onnx` (**26.75 MB**, 3.1× smaller, **7.04 ms** on 2T CPU, 400g Arena `2.5775` rank / `-8.89` pt, `99.41%` top-1 agreement vs FP32).
4. **CUDA GPU Server Deployment**:
   - `quantized/bc_best/bc_best_maplenet_fp16.onnx` (**42.32 MB**, `100.00%` top-1 agreement, `4.30 ms` at `b=64` on RTX 4090 D = ~14,884 samples/s).
