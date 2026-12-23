# Benchmarks

All measurements below were collected on a single consumer GPU with no multi-GPU sharding or cloud hardware.

## Hardware & Environment

| Component | Spec |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Ti (Ada Lovelace, `sm_89`, 34 SMs) |
| VRAM | 8.24 GB total (~6.2–6.5 GB usable alongside desktop) |
| PyTorch / CUDA / Triton | `2.15.0+cu132` / CUDA `13.2` / Triton `3.9.0` |
| `torchao` | `0.18.0` |
| Model | `287m` preset (24L / 16H / 4 KVH / 1024d, SwiGLU, GQA, FP32 RoPE, weight-tied, vocab 16,384, `287,363,072` params) |
| Data Loader | Async sequential `--slab-pool` (~0.24–0.33 ms/step I/O) |
| SDPA Backends | `FLASH_ATTENTION` (selected by default), `CUDNN_ATTENTION`, `EFFICIENT_ATTENTION`, `MATH` |

### Measured Hardware GEMM Ceiling (`4096 × 1024 × 5632`)

| Precision | Time | Throughput | Theoretical 6N Ceiling (`287.4M`) |
| --- | ---: | ---: | ---: |
| BF16 Tensor Cores | 0.644 ms | 73.4 TFLOPs | 42,559 tok/s |
| FP8 E4M3 (`_scaled_mm`) | 0.408 ms | 115.7 TFLOPs (`1.58×`) | ~67,000 tok/s |

### Micro-Benchmarks

| Kernel / Op | Config | Latency |
| --- | --- | ---: |
| SDPA GQA (`4×16×512×64`, fwd+bwd) | `FLASH_ATTENTION` | **0.307 ms/layer** |
| SDPA GQA (`4×16×512×64`, fwd+bwd) | `CUDNN_ATTENTION` | 0.380 ms/layer |
| SDPA GQA (`4×16×512×64`, fwd+bwd) | `EFFICIENT_ATTENTION` | 0.448 ms/layer |
| RoPE (fwd+bwd) | FP32 | 0.272 ms/call |
| RoPE (fwd+bwd) | BF16 | 0.170 ms/call (`−37.5%`) |
| Cross-Entropy (`2048 × 16384`, fwd+bwd) | Standard `F.cross_entropy` | 4.41 ms (239.1 MB peak) |
| Cross-Entropy (`2048 × 16384`, fwd+bwd) | `linear-chunked` (`chunk=1024`) | 11.63 ms (377.5 MB peak) |
| Cross-Entropy (`2048 × 16384`, fwd+bwd) | In-place Triton `--fused-ce` | **3.21 ms** (**151.2 MB peak**) |

---

## Short-Context Pretraining (`block_size=512`, Muon `ns=5`)

Steady-state measurements after `torch.compile` warmup (`--fuse-mlp --compile --slab-pool`). Excludes periodic validation and checkpoint writes.

| Configuration | Batch (`tok/step`) | tok/s | Step Time | Peak VRAM (alloc) | 12B ETA | vs Baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (BF16, eager SR Muon, `ns=5`) | `b4×16` (32,768) | 20,367 | 1.609 s | 4.27 GB | 163.7 h | — |
| BF16 + `addmm`/Triton SR Muon (`ns=5`) | `b4×16` (32,768) | 20,891 | 1.569 s | 4.27 GB | 159.5 h | +2.6% (−4.2 h) |
| BF16 + `addmm`/Triton SR Muon (`ns=4`) | `b4×16` (32,768) | 21,317 | 1.537 s | 4.27 GB | 156.4 h | +4.7% (−7.3 h) |
| BF16 + `addmm`/Triton SR Muon (`ns=3`) | `b4×16` (32,768) | 21,613 | 1.516 s | 4.27 GB | 154.2 h | +6.1% (−9.5 h) |
| FP8 `torchao` default (`--fp8`) | `b4×16` (32,768) | 21,028 | 1.558 s | **3.71 GB** | 158.5 h | +3.2% (−5.2 h) |
| FP8 `torchao` `fast_accum` | `b8×8` (32,768) | 22,122 | 1.481 s | 4.99 GB | 150.7 h | +8.6% (−13.0 h) |
| FP8 `torchao` `fast_accum` | `b8×16` (65,536) | 23,722 | 2.763 s | 4.99 GB | 140.5 h | +16.5% (−23.2 h) |
| **`--fp8-cached`** (weight cache once/step) | `b4×32` (65,536) | 23,676 | 2.768 s | 4.56 GB | 140.8 h | +16.2% (−22.9 h) |
| **`--fp8-cached`** (weight cache once/step) | **`b6×21` (64,512)** | **24,611** | **2.621 s** | **5.34 GB** | **135.4 h** | **+20.8% (−28.3 h)** |

### Baseline Step Breakdown (`profile_step.py`, `b4×16`, `block_size=512`)

| Stage | Time / Step | Share |
| --- | ---: | ---: |
| Forward (incl. ~37.7 ms CE) | 396.0 ms | 24.6% |
| Backward | 950.1 ms | 59.1% |
| Muon Optimizer (`ns=5`, before opt) | 255.1 ms | 15.9% |
| Muon Optimizer (`ns=5`, `addmm` + Triton SR) | **205.2 ms** | — |
| Muon Optimizer (`ns=3`, `addmm` + Triton SR) | **162.6 ms** | — |
| Grad Clip / Sync | 7.3 ms | 0.5% |
| Data I/O (`--slab-pool`) | 0.33 ms | <0.1% |

---

## Architecture Variants (`block_size=1024`, `--fuse-mlp --compile`)

Measured via `bench_compare.py --bench-only`.

| Variant | tok/s | Peak VRAM (alloc) | Notes |
| --- | ---: | ---: | --- |
| Baseline (`mhc_streams=1`, `b4×16`, `ckpt=none`) | **16,581** | 4.48 GB | Standard residual stream |
| KromHC (`mhc_streams=4`, `--mhc-checkpoint`, `b2×32`, `ckpt=selective`) | 11,272 | **4.13 GB** | Exact 2×2 doubly stochastic Kronecker factors |

---

## Long-Context Training (`block_size=32768`, `ckpt=full`)

Measured on `287m` (`batch=1`, `32,768` tokens/micro-step). Hybrid sliding-window attention replaces `O(T²)` global attention with sparse compiled `FlexAttention` on local layers while keeping periodic global layers across the full 32K context.

| Configuration | Attention | Offload | tok/s | ms/step | Peak VRAM (alloc) | Speedup vs Eager Global |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Global + CPU offload (eager) | All global | CPU | 4,428 | 7,400 | **3.23 GB** | 0.96× |
| Global no-offload (eager) | All global | None | 4,619 | 7,094 | 4.27 GB | 1.00× |
| CompAct (`rank=128`, `--compile`) | All global | None | 4,657 | 7,036 | 5.23 GB | 1.01× |
| Global + CPU offload (`--compile`) | All global | CPU | 5,619 | 5,832 | 6.08 GB | 1.22× |
| Hybrid `local-2048/g6` (`chunked`) | Local 2048 | None | 2,280 | 14,370 | 4.53 GB | 0.49× |
| Hybrid `local-2048/g6` (`flex`) | Local 2048 | None | 7,227 | 4,534 | 4.28 GB | **1.56×** |
| Hybrid `local-1024/g6` (`flex`) | Local 1024 | None | 7,851 | 4,174 | 4.28 GB | **1.70×** |
| Hybrid `local-1024/g8` (`flex`) | Local 1024 | None | 8,250 | 3,972 | 4.27 GB | **1.79×** |
| Hybrid `local-512/g8` (`flex`) | Local 512 | None | 8,437 | 3,884 | 4.27 GB | **1.83×** |
| **Hybrid `local-1024/g12` (`flex`)** | **Local 1024** | **None** | **8,448** | **3,879** | **4.28 GB** | **1.83×** |

---

## Reproducing These Numbers

```bash
# Exact steady-state step breakdown
python profile_step.py --label baseline --block-size 512 --batch-size 4 --accum-steps 16

# Fastest short-context pretraining command (24.6k tok/s on RTX 4060 Ti)
python train.py --data-dir data/pretrain-12b-plus-python-edu --ckpt-dir checkpoints/run1 --preset 287m --position-encoding rope --block-size 512 --batch-size 6 --accum-steps 21 --checkpoint none --optimizer muon --weight-dtype bf16 --fuse-mlp --compile --fp8-cached --slab-pool

# Fast 32K long-context training with hybrid FlexAttention (8.25k tok/s, 4.27 GB)
python train.py --data-dir data/pretrain-12b-plus-python-edu --ckpt-dir checkpoints/run32k --preset 287m --position-encoding rope --block-size 32768 --batch-size 1 --accum-steps 1 --checkpoint full --no-offload-activations --local-window 1024 --global-every 8 --local-backend flex --optimizer muon --weight-dtype bf16 --fuse-mlp --slab-pool

# Baseline vs KromHC vs CompAct comparison
python bench_compare.py --bench-only
```
