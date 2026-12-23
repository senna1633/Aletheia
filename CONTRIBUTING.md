# Contributing

Thanks for helping improve Aletheia! The goal of this project is simple: let anyone pretrain and fine-tune strong language models quickly on a single consumer GPU.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify your GPU and environment:

```bash
python doctor.py
```

## Repository Layout

| File | Responsibility |
| --- | --- |
| `model.py` | Decoder architecture (RMSNorm, SwiGLU, GQA, FP32 RoPE, Flash SDPA, KV-cache) |
| `optim.py` | `MuonAdamW` (Newton-Schulz + stochastic rounding), `DeviceAdafactor`, optimizer factory |
| `fp8_linear.py` | Optional cached-weight FP8 linear layer for Ada Lovelace (`sm_89+`) GPUs |
| `linear_loss.py` | Chunked and fused Triton cross-entropy backends |
| `data.py` | Streaming pretraining data builder and SentencePiece `Tokenizer` |
| `train.py` | Pretraining entry point with auto-VRAM config, dashboard, and atomic pause/resume |
| `sft.py` | Lightweight BF16 supervised fine-tuning (full or LoRA) with assistant-only masking |
| `chat.py` | Interactive terminal chat with KV-cache streaming |
| `soup.py` | FP32 checkpoint averaging with `_orig_mod.` prefix stripping |
| `profile_step.py` | Steady-state CUDA event profiler (`fwd`, `bwd`, `ce`, `optim`, `data`, VRAM, tok/s) |
| `bench_compare.py` | Fair A/B throughput and wall-clock val-loss benchmark |

## What Makes a Good Pull Request

1. **Stay focused.** Keep each PR limited to one fix, feature, or measured optimization.
2. **Protect checkpoint compatibility.** Do not break loading or resuming existing `--fuse-mlp` checkpoints. Put experimental features behind CLI flags that default to off.
3. **Include real numbers for performance changes.** Report `tok/s`, `peak VRAM (GB)`, and (when precision or optimizer math changes) `val loss` on the same step budget or wall-clock time.
4. **Run the checks.**
   ```bash
   python optim.py
   python -m pytest tests/
   ```
   For training-loop speed changes, include output from:
   ```bash
   python profile_step.py --label my-change --block-size 512 --batch-size 4 --accum-steps 16
   ```

## Reporting Issues

Please include:
- GPU model and VRAM (`python doctor.py` output)
- PyTorch, CUDA, and Triton versions
- The exact command you ran and the error or unexpected metric
