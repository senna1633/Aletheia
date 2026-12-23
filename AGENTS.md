# AGENTS.md

Guidelines for AI coding agents working in this repository.

## Core Principles

- **Keep changes minimal, modular, and strictly scoped.** Do not rewrite working training loops, optimizers, or data loaders unless explicitly asked.
- **Preserve checkpoint compatibility.** Any change to `model.py` or `train.py` must keep existing `--fuse-mlp` checkpoints loadable and resumable. Gate experimental architecture options behind CLI flags that default to off.
- **Measure before claiming speedups.** On single-GPU workloads, back every performance claim with an A/B timing and peak VRAM run. Revert any optimization that is not demonstrably faster on the target hardware.
- **Keep layers cleanly decoupled.**
  - `model.py` — model architecture, attention, SwiGLU, optional KromHC/CompAct, KV-cache generation.
  - `optim.py` — optimizers (`MuonAdamW`, `DeviceAdafactor`, factory).
  - `fp8_linear.py` — optional Ada Lovelace (`sm_89+`) cached-weight FP8 linear layer.
  - `linear_loss.py` — memory-bounded and optional fused Triton cross-entropy kernels.
  - `data.py` — streaming tokenization, dataset mixes, SentencePiece tokenizer wrapper.
  - `train.py` — CLI, hardware detection, training loop, dashboard, atomic pause/resume.
  - `sft.py` / `chat.py` / `soup.py` — post-training, interactive CLI, checkpoint averaging.
- **Never disable safety guards.** Do not bypass the non-empty `--ckpt-dir` guard (when `--resume` is omitted), `fuse_mlp`/`mhc_streams` mismatch checks, or atomic `GracefulStop` checkpointing.

## Verification

Before finishing any code change:

1. Syntax check touched files:
   ```bash
   python -m py_compile model.py optim.py data.py train.py
   ```
2. Run relevant tests:
   ```bash
   python optim.py
   python -m pytest tests/
   ```
3. Confirm `state_dict` keys match baseline whenever modifying `model.py` or `fp8_linear.py`.

## Style

- Write code, comments, CLI help text, and documentation in clear English.
- Add Python type hints on new public functions and modules.
- Avoid introducing heavy dependencies for optional features; fail soft with a clear message when an optional package is absent.
