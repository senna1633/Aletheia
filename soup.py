#!/usr/bin/env python3
"""soup.py - Average the last N Aletheia checkpoints into a single clean .pt file.

Features:
  * Strips `_orig_mod.` prefixes left by torch.compile
  * Validates matching architecture (including `fuse_mlp` and `mhc_streams`)
  * Averages parameters in FP32 and casts back to original tensor dtype (e.g. BF16)
  * Saves atomically via temporary file + os.replace

Examples:
    python soup.py --ckpt-dir checkpoints/aletheia-350m-muon-32k --last 3 \\
        --out checkpoints/aletheia-350m-muon-32k/soup.pt
    python soup.py --inputs step_10000.pt step_15000.pt last.pt --out soup.pt
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch


def strip_orig_mod(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove torch.compile `_orig_mod.` prefixes from state_dict keys."""
    return {
        k.replace("_orig_mod.", ""): v
        for k, v in state_dict.items()
    }


def _arch_signature(ckpt: dict) -> Tuple:
    sc = ckpt.get("cfg", {})
    return (
        sc.get("n_layer"),
        sc.get("n_embd"),
        sc.get("n_head"),
        sc.get("n_kv_head", 0),
        sc.get("mlp_hidden", 0),
        sc.get("vocab_size"),
        bool(sc.get("fuse_mlp", False)),
        int(ckpt.get("mhc_streams", sc.get("mhc_streams", 1))),
    )


def find_last_checkpoints(ckpt_dir: Path, n: int) -> List[Path]:
    """Pick the N newest checkpoints in ckpt_dir (step_*.pt sorted by step, then last/best)."""
    step_files: List[Tuple[int, Path]] = []
    for p in ckpt_dir.glob("step_*.pt"):
        m = re.match(r"step_(\d+)\.pt$", p.name)
        if m:
            step_files.append((int(m.group(1)), p))
    step_files.sort(key=lambda pair: pair[0])
    chosen = [p for _, p in step_files[-n:]]
    if len(chosen) < n:
        for fallback in ("last.pt", "best.pt", "final.pt", "interrupt.pt"):
            fp = ckpt_dir / fallback
            if fp.is_file() and fp not in chosen:
                chosen.append(fp)
            if len(chosen) >= n:
                break
    return chosen


def average_checkpoints(paths: Sequence[Path], out_path: Path) -> Dict[str, object]:
    """Load, validate, FP32-average, and atomically save checkpoints."""
    if not paths:
        raise ValueError("No checkpoint paths provided to average.")

    ref_ckpt = None
    ref_sig = None
    ref_dtypes: Dict[str, torch.dtype] = {}
    accum: Dict[str, torch.Tensor] = {}
    steps: List[int] = []
    best_vals: List[float] = []

    for idx, path in enumerate(paths):
        print(f"[soup] loading ({idx + 1}/{len(paths)}): {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise ValueError(f"Invalid Aletheia checkpoint (missing 'model'): {path}")

        sig = _arch_signature(ckpt)
        sd = strip_orig_mod(ckpt["model"])

        if ref_ckpt is None:
            ref_ckpt = ckpt
            ref_sig = sig
            for k, v in sd.items():
                ref_dtypes[k] = v.dtype
                accum[k] = v.float().clone()
        else:
            if sig != ref_sig:
                raise ValueError(
                    f"Architecture mismatch in {path}: got {sig}, expected {ref_sig} "
                    f"(check fuse_mlp / mhc_streams / preset)."
                )
            if set(sd.keys()) != set(accum.keys()):
                raise ValueError(f"State dict keys differ in {path}.")
            for k, v in sd.items():
                accum[k].add_(v.float())

        if "step" in ckpt:
            steps.append(int(ckpt["step"]))
        if "best_val" in ckpt and ckpt["best_val"] != float("inf"):
            best_vals.append(float(ckpt["best_val"]))

    n = float(len(paths))
    avg_state: Dict[str, torch.Tensor] = {}
    for k, acc in accum.items():
        avg_state[k] = (acc / n).to(dtype=ref_dtypes[k])

    cfg_out = dict(ref_ckpt.get("cfg", {}))
    out_ckpt = {
        "model": avg_state,
        "cfg": cfg_out,
        "mhc_streams": int(ref_ckpt.get("mhc_streams", cfg_out.get("mhc_streams", 1))),
        "step": max(steps) if steps else 0,
        "best_val": min(best_vals) if best_vals else float("inf"),
        "soup_sources": [str(p) for p in paths],
        "soup_count": len(paths),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(out_ckpt, tmp_path)
    os.replace(tmp_path, out_path)
    print(
        f"[soup] saved {out_path} "
        f"(n={len(paths)}, fuse_mlp={bool(cfg_out.get('fuse_mlp', False))}, "
        f"mhc_streams={out_ckpt['mhc_streams']}, max_step={out_ckpt['step']})"
    )
    return out_ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Average the last N Aletheia checkpoints into one .pt file.")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="directory containing step_*.pt / last.pt")
    ap.add_argument("--last", type=int, default=3, help="number of latest checkpoints to average (default: 3)")
    ap.add_argument("--inputs", nargs="+", type=Path, default=None, help="explicit list of .pt checkpoints")
    ap.add_argument("--out", type=Path, required=True, help="output .pt path")
    args = ap.parse_args()

    if args.inputs:
        paths = list(args.inputs)
    elif args.ckpt_dir is not None:
        if not args.ckpt_dir.is_dir():
            ap.error(f"--ckpt-dir does not exist: {args.ckpt_dir}")
        paths = find_last_checkpoints(args.ckpt_dir, args.last)
        if not paths:
            ap.error(f"No checkpoints found in {args.ckpt_dir}")
    else:
        ap.error("Provide either --inputs or --ckpt-dir.")

    average_checkpoints(paths, args.out)


if __name__ == "__main__":
    main()
