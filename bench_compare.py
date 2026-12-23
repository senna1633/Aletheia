#!/usr/bin/env python3
"""bench_compare.py - Fair A/B benchmark for Aletheia on a single RTX 4060 Ti (8 GB).

Compares:
  1. baseline     (mhc_streams=1, compact_rank=0)
  2. kromhc-n4    (mhc_streams=4, mhc_checkpoint=True, compact_rank=0)
  3. compact-32k  (block_size=32768, compact_rank=128, no CPU offload)

Reports tok/s, peak VRAM (GB), and val loss after a fixed wall-clock budget (default 15 min)
in a single table.

Examples:
    # Quick throughput & VRAM check (no checkpoints saved)
    python bench_compare.py --bench-only

    # Fair 15-minute wall-clock val-loss comparison on real data
    python bench_compare.py --data-dir data/pretrain-12b-plus-python-edu --minutes 15
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class BenchVariant:
    name: str
    extra_args: List[str]


def default_variants(preset: str, batch_size: int, accum_steps: int, block_size: int, compile_on: bool) -> List[BenchVariant]:
    common = [
        "--preset", preset,
        "--position-encoding", "rope",
        "--optimizer", "muon",
        "--weight-dtype", "bf16",
        "--fuse-mlp",
        "--no-dashboard",
        "--compile" if compile_on else "--no-compile",
    ]
    return [
        BenchVariant(
            name="baseline (n=1, compact=0)",
            extra_args=[
                *common,
                "--block-size", str(block_size),
                "--batch-size", str(batch_size),
                "--accum-steps", str(accum_steps),
                "--mhc-streams", "1",
                "--compact-rank", "0",
            ],
        ),
        BenchVariant(
            name="KromHC (n=4, mhc-ckpt, b2x32, ckpt=sel)",
            extra_args=[
                *common,
                "--block-size", str(block_size),
                "--batch-size", str(max(1, batch_size // 2)),
                "--accum-steps", str(accum_steps * 2),
                "--checkpoint", "selective",
                "--mhc-streams", "4",
                "--mhc-checkpoint",
                "--compact-rank", "0",
            ],
        ),
        BenchVariant(
            name="CompAct (32K, rank=128)",
            extra_args=[
                *common,
                "--block-size", "32768",
                "--batch-size", "1",
                "--accum-steps", "1",
                "--checkpoint", "full",
                "--no-offload-activations",
                "--mhc-streams", "1",
                "--compact-rank", "128",
                "--compact-refresh", "100",
            ],
        ),
    ]


def run_bench_only(variant: BenchVariant, data_dir: Optional[str], warmup: int, steps: int) -> Dict[str, str]:
    cmd = [
        sys.executable, "train.py",
        "--bench-current",
        "--bench-warmup", str(warmup),
        "--bench-steps", str(steps),
        *variant.extra_args,
    ]
    if data_dir:
        cmd.extend(["--data-dir", data_dir])
    print(f"\n[compare] running {variant.name} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"\[bench\]\s+([\d,]+)\s+tokens/s.*peak allocated\s+([\d.]+)\s+GB", out)
    if proc.returncode != 0 or not m:
        err = "OOM" if "OutOfMemoryError" in out else f"exit={proc.returncode}"
        print(out[-500:], flush=True)
        return {"name": variant.name, "tok_s": "-", "peak_gb": "-", "val_loss": "-", "note": err}
    return {
        "name": variant.name,
        "tok_s": m.group(1),
        "peak_gb": m.group(2),
        "val_loss": "n/a (bench)",
        "note": "ok",
    }


def run_wallclock(variant: BenchVariant, data_dir: str, minutes: float, work_root: Path) -> Dict[str, str]:
    slug = re.sub(r"[^a-z0-9]+", "_", variant.name.lower()).strip("_")
    ckpt_dir = work_root / slug
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_every = "50" if "32K" in variant.name else "100"
    cmd = [
        sys.executable, "train.py",
        "--data-dir", data_dir,
        "--ckpt-dir", str(ckpt_dir),
        "--max-steps", "1000000",
        "--eval-every", eval_every,
        "--log-every", "20",
        "--save-minutes", "0",
        "--sample-tokens", "0",
        *variant.extra_args,
    ]
    print(f"\n[compare] running {variant.name} for {minutes:.1f} min -> {ckpt_dir}", flush=True)
    t_end = time.time() + minutes * 60.0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        while proc.poll() is None and time.time() < t_end:
            time.sleep(2.0)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=120)
        raise

    out_tail = ""
    if proc.stdout is not None:
        out_tail = proc.stdout.read()[-800:]

    log_path = ckpt_dir / "train_log.jsonl"
    last_rec: Optional[dict] = None
    best_val: Optional[float] = None
    max_vram = 0.0
    tok_s_vals: List[float] = []
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "tok_s" in rec and rec["tok_s"]:
                tok_s_vals.append(float(rec["tok_s"]))
            if "vram_gb" in rec and rec["vram_gb"]:
                max_vram = max(max_vram, float(rec["vram_gb"]))
            if rec.get("val") is not None:
                v = float(rec["val"])
                best_val = v if best_val is None else min(best_val, v)
            last_rec = rec

    if last_rec is None:
        if out_tail:
            print(out_tail, flush=True)
        err = "OOM" if "OutOfMemoryError" in out_tail else f"exit={proc.returncode}"
        return {"name": variant.name, "tok_s": "-", "peak_gb": "-", "val_loss": "-", "note": err}

    avg_tps = sum(tok_s_vals[-5:]) / max(1, len(tok_s_vals[-5:])) if tok_s_vals else 0.0
    return {
        "name": variant.name,
        "tok_s": f"{avg_tps:,.0f}",
        "peak_gb": f"{max_vram:.2f}",
        "val_loss": f"{best_val:.4f}" if best_val is not None else "—",
        "note": f"step {last_rec.get('step', '?')}",
    }


def print_table(rows: List[Dict[str, str]]) -> None:
    print("\n| Variant | tok/s | Peak VRAM (GB) | Val Loss | Note |")
    print("|---|---:|---:|---:|---|")
    for r in rows:
        print(f"| {r['name']} | {r['tok_s']} | {r['peak_gb']} | {r['val_loss']} | {r['note']} |")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Fair A/B benchmark: baseline vs KromHC vs CompAct.")
    ap.add_argument("--data-dir", default="data/pretrain-12b-plus-python-edu")
    ap.add_argument("--preset", default="350m")
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum-steps", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=15.0, help="wall-clock minutes per variant")
    ap.add_argument("--bench-only", action="store_true", help="only run --bench-current (throughput + VRAM)")
    ap.add_argument("--bench-warmup", type=int, default=3)
    ap.add_argument("--bench-steps", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    variants = default_variants(args.preset, args.batch_size, args.accum_steps, args.block_size, not args.no_compile)

    rows: List[Dict[str, str]] = []
    if args.bench_only:
        data_arg = args.data_dir if Path(args.data_dir, "train_ids.bin").is_file() else None
        for v in variants:
            rows.append(run_bench_only(v, data_arg, args.bench_warmup, args.bench_steps))
    else:
        with tempfile.TemporaryDirectory(prefix="aletheia_ab_") as td:
            work_root = Path(td)
            for v in variants:
                rows.append(run_wallclock(v, args.data_dir, args.minutes, work_root))

    print_table(rows)


if __name__ == "__main__":
    main()
