#!/usr/bin/env python3
"""sft.py - Lightweight 8 GB-friendly BF16 Supervised Fine-Tuning (full or LoRA) for Aletheia.

Features:
  * Loads native Aletheia .pt checkpoints (including fuse_mlp=True & mhc_streams>1)
  * Strips `_orig_mod.` prefixes automatically
  * Supports Dutch / English / Python instruction JSONL files or prepared bin+mask dirs
  * Strictly masks prompt tokens so cross-entropy loss is computed only on assistant replies + EOS
  * Optional LoRA (--lora-rank R) targeting qkv, proj, and SwiGLU linear layers; merges on save
  * BF16 weights + AdamW/Muon via optim.py + atomic checkpoint save

Examples:
    # Full BF16 SFT on prepared data/sft binaries
    python sft.py --ckpt checkpoints/aletheia-350m-muon-32k/best.pt \\
        --data-dir data/sft --out checkpoints/aletheia-350m-sft/best.pt

    # LoRA BF16 SFT on Dutch + English + Python JSONL
    python sft.py --ckpt checkpoints/aletheia-350m-muon-32k/best.pt \\
        --tok data/pretrain-12b-plus-python-edu/tok.model \\
        --data-jsonl data/sft_nl_en_py.jsonl --lora-rank 16 \\
        --out checkpoints/aletheia-350m-sft-lora/best.pt
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import Tokenizer
from model import GPT, GPTConfig
from optim import create_optimizer
from runtime_utils import atomic_torch_save


def strip_orig_mod(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an existing frozen nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Parameter(
            torch.empty((rank, base.in_features), dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, rank), dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b)
        return out + delta * self.scale

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta = (self.lora_b.float() @ self.lora_a.float()) * self.scale
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def apply_lora(model: GPT, rank: int, alpha: float, dropout: float) -> List[nn.Parameter]:
    """Freeze base model and inject LoRA adapters into Attention + SwiGLU linears."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: List[nn.Parameter] = []
    for block in model.blocks:
        for parent, attr in (
            (block.attn, "qkv"),
            (block.attn, "proj"),
            (block.mlp, "w12"),
            (block.mlp, "w1"),
            (block.mlp, "w2"),
            (block.mlp, "w3"),
        ):
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, attr, wrapped)
                trainable.extend([wrapped.lora_a, wrapped.lora_b])
    return trainable


def merge_lora(model: GPT) -> None:
    """Merge all LoRA adapters back into standard nn.Linear layers for clean saving."""
    for block in model.blocks:
        for parent, attr in (
            (block.attn, "qkv"),
            (block.attn, "proj"),
            (block.mlp, "w12"),
            (block.mlp, "w1"),
            (block.mlp, "w2"),
            (block.mlp, "w3"),
        ):
            mod = getattr(parent, attr, None)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merge_into_base())


def encode_example(
    tok: Tokenizer,
    messages: Sequence[Dict[str, str]],
    max_len: int,
) -> Optional[Tuple[List[int], List[int]]]:
    """Encode chat messages into (token_ids, target_mask) where mask=1 only on assistant tokens + EOS."""
    ids: List[int] = []
    mask: List[int] = []
    for msg in messages:
        role = msg.get("role", "").lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            ids.append(tok.user_token_id)
            seg = tok.encode(content)
            ids.extend(seg)
            mask.extend([0] * (len(seg) + 1))
        elif role == "user":
            ids.append(tok.user_token_id)
            seg = tok.encode(content)
            ids.extend(seg)
            mask.extend([0] * (len(seg) + 1))
        elif role == "assistant":
            ids.append(tok.assistant_token_id)
            mask.append(0)  # do not predict the role marker itself
            seg = tok.encode(content)
            ids.extend(seg)
            mask.extend([1] * len(seg))
            ids.append(tok.eos_token_id)
            mask.append(1)

    if len(ids) < 2 or sum(mask) == 0:
        return None
    if len(ids) > max_len + 1:
        ids = ids[: max_len + 1]
        mask = mask[: max_len + 1]
    if sum(mask[1:]) == 0:
        return None
    return ids, mask


def load_jsonl_examples(
    paths: Sequence[Path],
    tok: Tokenizer,
    max_len: int,
) -> List[Tuple[List[int], List[int]]]:
    """Load chat/instruction examples from JSONL files."""
    examples: List[Tuple[List[int], List[int]]] = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "messages" in row and isinstance(row["messages"], list):
                    messages = row["messages"]
                elif "prompt" in row and "response" in row:
                    messages = [
                        {"role": "user", "content": str(row["prompt"])},
                        {"role": "assistant", "content": str(row["response"])},
                    ]
                elif "instruction" in row and "output" in row:
                    inp = (row.get("input") or "").strip()
                    user = f"{row['instruction']}\n\n{inp}".strip() if inp else str(row["instruction"])
                    messages = [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": str(row["output"])},
                    ]
                else:
                    continue
                enc = encode_example(tok, messages, max_len)
                if enc is not None:
                    examples.append(enc)
    return examples


def make_batch_from_examples(
    examples: Sequence[Tuple[List[int], List[int]]],
    batch_size: int,
    block_size: int,
    pad_id: int,
    device: torch.device,
    rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen = [rng.choice(examples) for _ in range(batch_size)]
    max_l = min(block_size, max(len(ids) - 1 for ids, _ in chosen))
    x = torch.full((batch_size, max_l), pad_id, dtype=torch.long)
    y = torch.full((batch_size, max_l), pad_id, dtype=torch.long)
    m = torch.zeros((batch_size, max_l), dtype=torch.long)
    for i, (ids, msk) in enumerate(chosen):
        length = min(len(ids) - 1, max_l)
        x[i, :length] = torch.tensor(ids[:length], dtype=torch.long)
        y[i, :length] = torch.tensor(ids[1 : length + 1], dtype=torch.long)
        m[i, :length] = torch.tensor(msk[1 : length + 1], dtype=torch.long)
    return x.to(device), y.to(device), m.to(device)


def make_batch_from_bin(
    ids_mm: np.ndarray,
    mask_mm: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(ids_mm)
    starts = np.random.randint(0, n - block_size - 1, size=(batch_size,))
    x = np.stack([ids_mm[s : s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([ids_mm[s + 1 : s + 1 + block_size] for s in starts]).astype(np.int64)
    m = np.stack([mask_mm[s + 1 : s + 1 + block_size] for s in starts]).astype(np.int64)
    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(y).to(device),
        torch.from_numpy(m).to(device),
    )


def resolve_tok_path(ckpt_path: Path, explicit: Optional[Path], data_dir: Optional[Path]) -> Path:
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    if data_dir is not None:
        candidates.append(data_dir / "tok.model")
    candidates.extend([
        ckpt_path.parent / "tok.model",
        Path("data/sft/tok.model"),
        Path("data/pretrain-12b-plus-python-edu/tok.model"),
        Path("data/pretrain/tok.model"),
    ])
    for c in candidates:
        if c.is_file():
            return c
    raise SystemExit(
        "Could not locate tok.model. Pass --tok path/to/tok.model explicitly."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="8 GB-friendly BF16 SFT (full or LoRA) for Aletheia.")
    ap.add_argument("--ckpt", type=Path, required=True, help="base Aletheia .pt checkpoint")
    ap.add_argument("--out", type=Path, required=True, help="output SFT .pt checkpoint")
    ap.add_argument("--tok", type=Path, default=None, help="path to SentencePiece tok.model")
    ap.add_argument("--data-dir", type=Path, default=None, help="prepared binary SFT dir (train_ids.bin + train_mask.bin)")
    ap.add_argument("--data-jsonl", nargs="+", type=Path, default=None, help="JSONL instruction files (NL/EN/Python)")
    ap.add_argument("--block-size", type=int, default=1024, help="max sequence length for SFT")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--accum-steps", type=int, default=8)
    ap.add_argument("--steps", type=int, default=500, help="optimizer steps")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=0, help="0 = full BF16 SFT; >0 = LoRA rank (e.g. 16)")
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--checkpoint", choices=("none", "selective", "full"), default="full")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if not args.data_dir and not args.data_jsonl:
        ap.error("Provide --data-dir and/or --data-jsonl.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tok_path = resolve_tok_path(args.ckpt, args.tok, args.data_dir)
    tok = Tokenizer(str(tok_path))
    print(f"[sft] tokenizer: {tok_path} (vocab={tok.vocab_size})")

    print(f"[sft] loading base checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "cfg" not in ckpt:
        raise SystemExit(f"Invalid Aletheia checkpoint: {args.ckpt}")

    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    cfg_dict = {k: v for k, v in ckpt["cfg"].items() if k in fields}
    cfg_dict["block_size"] = min(int(cfg_dict.get("block_size", args.block_size)), args.block_size)
    cfg = GPTConfig(**cfg_dict)

    model = GPT(cfg)
    model.load_state_dict(strip_orig_mod(ckpt["model"]), strict=True)
    if device.type == "cuda" and amp_dtype == torch.bfloat16:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)

    strides = {"none": 0, "selective": 2, "full": 1}
    model.set_checkpoint_stride(strides[args.checkpoint])

    if args.lora_rank > 0:
        trainable = apply_lora(model, rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
        n_train = sum(p.numel() for p in trainable)
        print(f"[sft] LoRA enabled: rank={args.lora_rank}, trainable={n_train:,} params")
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        decay = [p for p in trainable if p.dim() >= 2]
        no_decay = [p for p in trainable if p.dim() < 2]
        opt = create_optimizer(
            [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.95),
            optimizer_name="adafactor-sr" if (device.type == "cuda" and amp_dtype == torch.bfloat16) else "adamw",
        )
        print(f"[sft] full BF16 SFT: trainable={sum(p.numel() for p in trainable):,} params")

    examples: List[Tuple[List[int], List[int]]] = []
    ids_mm: Optional[np.ndarray] = None
    mask_mm: Optional[np.ndarray] = None
    if args.data_jsonl:
        examples = load_jsonl_examples(args.data_jsonl, tok, cfg.block_size)
        if not examples:
            raise SystemExit("No valid assistant-masked examples found in --data-jsonl.")
        print(f"[sft] loaded {len(examples):,} JSONL instruction examples (prompt-masked)")
    elif args.data_dir is not None:
        ids_path = args.data_dir / "train_ids.bin"
        mask_path = args.data_dir / "train_mask.bin"
        if not ids_path.is_file() or not mask_path.is_file():
            raise SystemExit(f"Missing train_ids.bin or train_mask.bin in {args.data_dir}")
        ids_mm = np.memmap(ids_path, dtype=np.int32, mode="r")
        mask_mm = np.memmap(mask_path, dtype=np.int32, mode="r")
        print(f"[sft] binary mode: {len(ids_mm):,} tokens from {args.data_dir}")

    rng = random.Random(args.seed)
    warmup = max(1, min(50, args.steps // 10))
    model.train()
    opt.zero_grad(set_to_none=True)

    use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16
    for step in range(args.steps):
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr

        total_loss = 0.0
        for _ in range(args.accum_steps):
            if examples:
                x, y, m = make_batch_from_examples(examples, args.batch_size, cfg.block_size, tok.eos_token_id, device, rng)
            else:
                assert ids_mm is not None and mask_mm is not None
                x, y, m = make_batch_from_bin(ids_mm, mask_mm, args.batch_size, cfg.block_size, device)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, m)
            else:
                _, loss = model(x, y, m)
            (loss / args.accum_steps).backward()
            total_loss += float(loss.detach().item()) / args.accum_steps

        torch.nn.utils.clip_grad_norm_(trainable, args.clip_grad)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % args.log_every == 0 or step == 0 or step + 1 == args.steps:
            vram = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            print(
                f"[sft] step {step + 1:>4}/{args.steps}  loss {total_loss:.4f}  "
                f"lr {lr:.2e}  peak_vram {vram:.2f}GB",
                flush=True,
            )

    if args.lora_rank > 0:
        print("[sft] merging LoRA adapters into base weights...")
        merge_lora(model)

    out_cfg = dict(ckpt["cfg"])
    out_ckpt = {
        "model": model.state_dict(),
        "cfg": out_cfg,
        "mhc_streams": int(out_cfg.get("mhc_streams", ckpt.get("mhc_streams", 1))),
        "step": args.steps,
        "phase": "sft",
        "base_ckpt": str(args.ckpt),
        "lora_rank": args.lora_rank,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(out_ckpt, str(args.out))
    print(f"[sft] saved {args.out} (fuse_mlp={bool(out_cfg.get('fuse_mlp', False))})")


if __name__ == "__main__":
    main()
