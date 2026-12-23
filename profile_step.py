#!/usr/bin/env python3
"""profile_step.py - Accurate CUDA-event steady-state profiler for Aletheia on a single GPU.

Prints per optimizer step (averaged over N steady-state steps after compile warmup):
  forward ms | backward ms | cross-entropy ms | muon ms | data ms | sync/overhead ms |
  peak VRAM GB | tok/s | 12B ETA
"""
from __future__ import annotations

import argparse
import os
import time
from contextlib import nullcontext
from typing import Dict, List

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, PRESETS
from optim import create_optimizer
from train import SyntheticSource, WindowSource, make_optimizer, raw_model

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")


def probe_sdpa_backend(device: torch.device, n_head: int = 16, n_kv_head: int = 4, hd: int = 64, seq_len: int = 512) -> str:
    """Detect which SDPA backend PyTorch selects on this GPU for BF16 GQA."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn((4, n_head, seq_len, hd), device=device, dtype=torch.bfloat16)
    k = torch.randn((4, n_kv_head, seq_len, hd), device=device, dtype=torch.bfloat16)
    v = torch.randn((4, n_kv_head, seq_len, hd), device=device, dtype=torch.bfloat16)
    available = []
    for name, backend in (
        ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
        ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
        ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
        ("MATH", SDPBackend.MATH),
    ):
        try:
            with torch.no_grad(), sdpa_kernel([backend]):
                F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            available.append(name)
        except Exception:
            pass
    return ", ".join(available) if available else "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile exact Aletheia training step breakdown.")
    ap.add_argument("--preset", default="350m", choices=list(PRESETS))
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum-steps", type=int, default=16)
    ap.add_argument("--checkpoint", choices=("none", "selective", "full"), default="none")
    ap.add_argument("--optimizer", default="muon", choices=("muon", "adafactor-sr", "adamw"))
    ap.add_argument("--fuse-mlp", action="store_true", default=True)
    ap.add_argument("--no-fuse-mlp", action="store_false", dest="fuse_mlp")
    ap.add_argument("--fused-ce", action="store_true", default=False)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile-mode", default="default", choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead"))
    ap.add_argument("--nan-check", default="step", choices=("step", "window", "off"))
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--muon-batched", action="store_true", default=False)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--data-dir", default="data/pretrain-12b-plus-python-edu")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--label", default="baseline")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    preset = dict(PRESETS[args.preset])
    loss_backend = "fused-ce" if args.fused_ce else "chunked"
    cfg = GPTConfig(
        **preset,
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        fuse_mlp=args.fuse_mlp,
        loss_backend=loss_backend,
    )
    strides = {"none": 0, "selective": 2, "full": 1}

    print(f"[profile] label={args.label} SDPA_GQA_backends=[{probe_sdpa_backend(device, cfg.n_head, cfg.n_kv_head or cfg.n_head, cfg.n_embd // cfg.n_head, args.block_size)}]", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    model = GPT(cfg).to(device=device, dtype=torch.bfloat16)
    model.set_checkpoint_stride(strides[args.checkpoint])
    model.configure_gqa(device, torch.bfloat16)

    compile_t0 = time.perf_counter()
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)

    opt = make_optimizer(model, 6e-4, fused=True, optimizer_name=args.optimizer)
    # Apply optional Muon flags if supported
    if args.optimizer == "muon":
        for g in opt.param_groups:
            if g.get("muon"):
                g["ns_steps"] = args.ns_steps
        if hasattr(opt, "batched"):
            opt.batched = args.muon_batched

    real_data = os.path.exists(f"{args.data_dir}/train_ids.bin")
    src = (
        WindowSource(
            f"{args.data_dir}/train_ids.bin",
            None,
            args.block_size,
            args.batch_size,
            device,
            use_slab_pool=True,
        )
        if real_data
        else SyntheticSource(cfg.vocab_size, args.block_size, args.batch_size, device)
    )
    amp = torch.autocast("cuda", dtype=torch.bfloat16)
    model.train()

    # Measure cross-entropy time cleanly using raw_model in a tiny separate eager probe
    # so we NEVER cause a torch.compile graph break inside forward() during steady-state timing!
    rm = raw_model(model)
    ce_probe_ms = 0.0
    try:
        h_p = torch.randn((args.batch_size, args.block_size, cfg.n_embd), device=device, dtype=torch.bfloat16)
        t_p = torch.randint(0, cfg.vocab_size, (args.batch_size, args.block_size), device=device, dtype=torch.long)
        with amp:
            for _ in range(3):
                _ = rm._chunked_cross_entropy(h_p, t_p)
        torch.cuda.synchronize(device)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        with amp:
            for _ in range(5):
                _ = rm._chunked_cross_entropy(h_p, t_p)
        e1.record()
        torch.cuda.synchronize(device)
        ce_probe_ms = (e0.elapsed_time(e1) / 5.0) * args.accum_steps
        del h_p, t_p
    except Exception:
        ce_probe_ms = 0.0

    # Warmup (includes torch.compile)
    for _ in range(args.warmup):
        for _ in range(args.accum_steps):
            x, y, m = src.get_batch()
            with amp:
                _, loss = model(x, y, m)
            (loss / args.accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    warmup_s = time.perf_counter() - compile_t0

    # Steady-state measurement
    totals: Dict[str, float] = {
        "data": 0.0,
        "forward": 0.0,
        "backward": 0.0,
        "ce": 0.0,
        "opt": 0.0,
        "sync": 0.0,
        "step": 0.0,
    }
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()
    for _ in range(args.steps):
        s_t0 = time.perf_counter()
        data_ev, fwd_ev, bwd_ev = [], [], []
        for _ in range(args.accum_steps):
            ed0 = torch.cuda.Event(enable_timing=True)
            ed1 = torch.cuda.Event(enable_timing=True)
            ef1 = torch.cuda.Event(enable_timing=True)
            eb1 = torch.cuda.Event(enable_timing=True)

            ed0.record()
            x, y, m = src.get_batch()
            ed1.record()
            with amp:
                _, loss = model(x, y, m)
            ef1.record()
            (loss / args.accum_steps).backward()
            eb1.record()

            data_ev.append((ed0, ed1))
            fwd_ev.append((ed1, ef1))
            bwd_ev.append((ef1, eb1))

        eo0 = torch.cuda.Event(enable_timing=True)
        eo1 = torch.cuda.Event(enable_timing=True)
        es0 = torch.cuda.Event(enable_timing=True)
        es1 = torch.cuda.Event(enable_timing=True)

        es0.record()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if args.nan_check == "step":
            _ = bool(torch.isfinite(norm).item())
        es1.record()

        eo0.record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        eo1.record()

        torch.cuda.synchronize(device)
        s_dt = (time.perf_counter() - s_t0) * 1000.0
        totals["step"] += s_dt
        totals["data"] += sum(a.elapsed_time(b) for a, b in data_ev)
        totals["forward"] += sum(a.elapsed_time(b) for a, b in fwd_ev)
        totals["backward"] += sum(a.elapsed_time(b) for a, b in bwd_ev)
        totals["ce"] += ce_probe_ms
        totals["sync"] += es0.elapsed_time(es1)
        totals["opt"] += eo0.elapsed_time(eo1)

    wall_s = time.perf_counter() - t_wall0
    tok_per_step = args.batch_size * args.block_size * args.accum_steps
    tps = (args.steps * tok_per_step) / wall_s
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    eta_12b_h = (12e9 / tps) / 3600.0
    n = float(args.steps)
    other_ms = max(0.0, totals["step"] / n - (totals["data"] + totals["forward"] + totals["backward"] + totals["opt"] + totals["sync"]) / n)
    print(
        f"[profile:{args.label}] warmup={warmup_s:.1f}s | "
        f"fwd={totals['forward']/n:.1f}ms | bwd={totals['backward']/n:.1f}ms | "
        f"ce_in_fwd={totals['ce']/n:.1f}ms | {args.optimizer}={totals['opt']/n:.1f}ms | "
        f"data={totals['data']/n:.2f}ms | clip/sync={totals['sync']/n:.1f}ms | "
        f"overhead={other_ms:.1f}ms | step={totals['step']/n:.1f}ms | "
        f"peak={peak_gb:.2f}GB | tok/s={tps:,.0f} | ETA_12B={eta_12b_h:.1f}h",
        flush=True,
    )
    if hasattr(src, "close"):
        src.close()


if __name__ == "__main__":
    main()
