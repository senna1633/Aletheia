# instruct.py - Aletheia supervised fine-tuning
"""Supervised fine-tuning: turn the pretrained base into an assistant.

The loss mask keeps only the second voice in each exchange. Role markers and
user text carry weight zero; assistant content and its terminating EOS carry
weight one. That EOS target is what stops the base model's habit of answering
and then drifting into more document text.

Batches are length-bucketed with one example per row and padding masked out.
"""
import argparse
import json
import math
import os
import random
import re
import shlex
import shutil
import sys
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel,
    MixedPrecision,
    StateDictType,
)
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

from data import Tokenizer, length_buckets
from model import Block, GPT, GPTConfig
from optim import create_optimizer
from runtime_utils import (
    GracefulStop,
    atomic_torch_save,
    auto_sft_config,
    capture_rng_state,
    detect_hardware,
    pick_resume_checkpoint,
    restore_rng_state,
)

RESET = "\033[0m"; BOLD = "\033[1m"
def fg(n): return f"\033[38;5;{n}m"

VIOLET, INK, DIMINK, FAINT = 99, 252, 244, 240
GREEN, YELLOW, RED, PANEL = 77, 214, 196, 238
STRIDES = {"none": 0, "selective": 2, "full": 1}
ANSI_RE = re.compile(r"\033\[[0-9;]*m")
SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"

PROBES = [
    "Hallo! Wie ben je?",
    "Wat is de hoofdstad van Nederland?",
    "What is the capital of France?",
    "Explain gravity in one sentence.",
]


def vislen(s): return len(ANSI_RE.sub("", s))
def pad(s, w):
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s


def sparkline(vals, width=28):
    vals = list(vals)[-width:]
    if len(vals) < 2:
        return fg(DIMINK) + "·" * width + RESET
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return fg(VIOLET) + "".join(BLOCKS[max(0, min(7, int((v - lo) / rng * 7)))] for v in vals) + RESET


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    s = "█" * full
    if full < width:
        s += parts[int((filled - full) * 8)]
        s += "░" * (width - full - 1)
    return s


def vram_info(frac):
    if frac < 0.85: return GREEN, "NORMAL"
    if frac < 0.95: return YELLOW, "HIGH"
    return RED, "CRITICAL"


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class Dashboard:
    def __init__(self, cfg, params, total_steps, tag, enabled=True, elapsed_offset=0.0):
        self.cfg, self.params, self.total, self.tag = cfg, params, total_steps, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=max(10, self.W - 38))
        self.frame = 0
        self.sample = ""
        self.t0 = time.time() - elapsed_offset
        if enabled:
            sys.stdout.write("\033[?1049h\033[2J\033[?25l"); sys.stdout.flush()

    def panel(self, title, body):
        W = self.W
        rows = [fg(PANEL) + "╭" + fg(VIOLET) + BOLD + f"─{title} " + RESET
                + fg(PANEL) + "─" * max(0, W - 4 - len(title)) + "╮" + RESET]
        for line in body:
            rows.append(fg(PANEL) + "│" + RESET + pad(line, W - 2) + fg(PANEL) + "│" + RESET)
        rows.append(fg(PANEL) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return rows

    def draw(self, st, loss, val, best, lr, eps, vgb, vlive, vresv, vtotal, bucket, bs, start_step=0):
        if not self.enabled:
            return
        self.frame += 1
        W = self.W; bw = W - 38
        spin = fg(VIOLET) + SPIN[self.frame % len(SPIN)] + RESET
        frac = st / self.total if self.total else 0
        rows = self.panel(f" ALETHEIA SFT · {self.cfg.n_layer}L/{self.cfg.n_head}H ", [
            f"{fg(DIMINK)}params{RESET} {fg(INK)}{self.params/1e6:.1f}M{RESET}   "
            f"{fg(DIMINK)}vocab{RESET} {fg(INK)}{self.cfg.vocab_size}{RESET}   "
            f"{fg(DIMINK)}lr{RESET} {fg(INK)}{lr:.2e}{RESET}   {fg(DIMINK)}{self.tag}{RESET}"])
        done_steps = max(1, st - start_step)
        eta_sec = (self.total - st) * max(time.time() - self.t0, 1.0) / max(st, 1)
        rows += self.panel(" PROGRESS ", [
            f"{fg(VIOLET)}{bar(frac, bw)}{RESET} {fg(INK)}{frac*100:5.1f}%{RESET}",
            f"{spin} {fg(INK)}step {st:,}/{self.total:,}{RESET}   "
            f"{fg(DIMINK)}examples{RESET} {fg(INK)}{eps:,}{RESET}   "
            f"{fg(DIMINK)}batch{RESET} {fg(INK)}{bs}@{bucket}{RESET}   "
            f"{fg(DIMINK)}ETA{RESET} {fg(INK)}{fmt_time(eta_sec)}{RESET}"])
        lc = GREEN if loss < 2.0 else (YELLOW if loss < 3.5 else RED)
        vs = f"{fg(INK)}{val:.4f}{RESET}" if val is not None else fg(FAINT) + "  —  " + RESET
        rows += self.panel(" METRICS ", [
            f"{fg(DIMINK)}loss    {RESET} {fg(lc)}{BOLD}{loss:.4f}{RESET}   {sparkline(self.hist, W - 38)}",
            f"{fg(DIMINK)}val     {RESET} {vs}   {fg(DIMINK)}best{RESET} {fg(INK)}{best:.4f}{RESET}"])
        vc, label = vram_info(vgb / vtotal if vtotal else 0)
        rows += self.panel(" VRAM ", [
            f"{fg(vc)}{bar(vgb/vtotal if vtotal else 0, bw)}{RESET} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{fg(DIMINK)}/{vtotal:.2f} GB device{RESET}",
            f"{fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}live {vlive:.2f} · reserved {vresv:.2f} GB{RESET}"])
        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 4) * 3]
            rows += self.panel(" ASSISTANT ", [fg(DIMINK) + s[i:i + W - 4] + RESET
                                               for i in range(0, len(s), W - 4)] or [""])
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()


class SftSet:
    """Memmapped examples with an (offset, length) index, grouped by bucket."""
    def __init__(self, out_dir, split, block_size):
        self.ids = np.memmap(Path(out_dir) / f"{split}_ids.bin", dtype=np.int32, mode="r")
        self.mask = np.memmap(Path(out_dir) / f"{split}_mask.bin", dtype=np.int32, mode="r")
        idx = np.memmap(Path(out_dir) / f"{split}_index.bin", dtype=np.int64, mode="r")
        self.index = idx.reshape(-1, 2)
        self.buckets = defaultdict(list)
        buckets = length_buckets(block_size)
        for i, (_, n) in enumerate(self.index):
            w = next((b for b in buckets if b >= int(n)), None)
            if w is None:
                raise ValueError(f"SFT example length {int(n)} exceeds model block size {block_size}")
            self.buckets[w].append(i)

    def __len__(self):
        return len(self.index)

    def get(self, i):
        off, n = self.index[i]
        return self.ids[off:off + n], self.mask[off:off + n]


class BatchBuilder:
    """One example per row, right-padded. Double-buffered per (rows, width) to avoid H2D DMA races."""
    def __init__(self, dataset, device):
        self.ds = dataset
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.cache = {}

    def _buf(self, b, width):
        key = (b, width)
        if key not in self.cache:
            slots = []
            for _ in range(2):
                if self.is_cuda:
                    h = [torch.zeros((b, width), dtype=torch.long).pin_memory() for _ in range(3)]
                    d = [torch.zeros((b, width), dtype=torch.long, device=self.device) for _ in range(3)]
                    ev = torch.cuda.Event()
                else:
                    h = [torch.zeros((b, width), dtype=torch.long) for _ in range(3)]
                    d = h
                    ev = None
                slots.append((h, d, ev))
            self.cache[key] = [slots, 0]
        entry = self.cache[key]
        slot = entry[1]
        entry[1] ^= 1
        return entry[0][slot]

    def build(self, rows, width):
        b = len(rows)
        (hx, hy, hm), (dx, dy, dm), ev = self._buf(b, width)
        if ev is not None:
            ev.synchronize()
        hx.zero_(); hy.zero_(); hm.zero_()
        hxn, hyn, hmn = hx.numpy(), hy.numpy(), hm.numpy()
        for j, i in enumerate(rows):
            ids, mask = self.ds.get(i)
            n = len(ids)
            # targets shift by one; the final EOS is the last supervised position
            hxn[j, :n - 1] = ids[:-1]
            hyn[j, :n - 1] = ids[1:]
            hmn[j, :n - 1] = mask[1:]
        if self.is_cuda:
            dx.copy_(hx, non_blocking=True)
            dy.copy_(hy, non_blocking=True)
            dm.copy_(hm, non_blocking=True)
            ev.record()
        return dx, dy, dm


def get_lr(step, warmup, total, hi, lo):
    if step < warmup:
        return hi * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(1, total - warmup)
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * min(p, 1.0)))


def epoch_batches(dataset, micro_tokens, rng):
    """Yield (rows, width). Batch size derives from bucket width."""
    order = []
    for width, idxs in dataset.buckets.items():
        rows = list(idxs)
        rng.shuffle(rows)
        bs = max(1, micro_tokens // width)
        for k in range(0, len(rows) - bs + 1, bs):
            order.append((rows[k:k + bs], width))
    rng.shuffle(order)
    return order


@torch.no_grad()
def respond(model, tok, prompt, device, max_new=110, temperature=0.7, top_k=40, penalty=1.15):
    """Fast KV-cached sampler for SFT evaluation probes."""
    ids = tok.encode(f"<|user|>{prompt}<|assistant|>")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    stop = {tok.eos_token_id, tok.user_token_id}
    out = []
    was_training = model.training
    model.eval()
    amp_dtype = (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    amp = torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
    kv_cache = None
    try:
        for _ in range(max_new):
            if kv_cache is None:
                ctx = idx[:, -model.cfg.block_size:]
            elif kv_cache[0][0].size(2) >= model.cfg.block_size:
                ctx = idx[:, -(model.cfg.block_size - 1):]
                kv_cache = None
            else:
                ctx = idx[:, -1:]
            with amp:
                logits, kv_cache = model(ctx, past_kv=kv_cache, use_cache=True)
            s = logits[0, -1, :].float()
            if penalty != 1.0:
                seen = torch.unique(idx[0])
                v = s[seen]
                s[seen] = torch.where(v > 0, v / penalty, v * penalty)
            if temperature <= 0:
                nxt = s.argmax(dim=-1, keepdim=True)
            else:
                s = s / temperature
                if top_k:
                    kth = torch.topk(s, min(top_k, s.size(-1))).values[-1]
                    s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
                nxt = torch.multinomial(F.softmax(s, dim=-1), num_samples=1)
            tid = int(nxt.item())
            if tid in stop:
                break
            out.append(tid)
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    finally:
        model.train(was_training)
    return tok.decode(out).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/sft")
    p.add_argument("--base", default="checkpoints/pretrain/best.pt")
    p.add_argument("--ckpt-dir", default="checkpoints/instruct")
    p.add_argument("--strategy", choices=("single", "fsdp"), default="single")
    p.add_argument("--optimizer", choices=("adamw", "adamw8bit", "paged-adamw8bit",
                                           "adafactor", "adafactor-sr"),
                   default=None)
    p.add_argument("--weight-dtype", choices=("auto", "bf16", "fp32"), default="auto")
    p.add_argument("--micro-tokens", type=int)
    p.add_argument("--accum-steps", type=int)
    p.add_argument("--probe-tokens", type=int)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-minutes", type=float, default=15.0,
                   help="periodic crash-safe save interval to last.pt in minutes (0 to disable)")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--checkpoint", choices=list(STRIDES), default=None)
    p.add_argument("--loss-backend", choices=("chunked", "linear-chunked", "cce"), default=None,
                   help="override the base model's training loss backend")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="enable torch.compile (auto-picked by VRAM and OS)")
    p.add_argument("--resume", action="store_true",
                   help="resume from newest valid SFT checkpoint (interrupt.pt/last.pt/best.pt)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    if args.micro_tokens is not None and args.micro_tokens < 1:
        p.error("--micro-tokens must be positive")
    if args.accum_steps is not None and args.accum_steps < 1:
        p.error("--accum-steps must be positive")
    if args.probe_tokens is not None and args.probe_tokens < 0:
        p.error("--probe-tokens cannot be negative")
    if args.strategy == "fsdp" and args.max_steps <= 0:
        p.error("--strategy fsdp requires an explicit positive --max-steps for a bounded run")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    fsdp_enabled = args.strategy == "fsdp"
    if fsdp_enabled and (world_size < 2 or not torch.cuda.is_available()):
        p.error("--strategy fsdp requires torchrun with at least two CUDA processes")
    if distributed and not fsdp_enabled:
        p.error("torchrun requires --strategy fsdp")
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if fsdp_enabled:
        if not torch.distributed.is_nccl_available():
            p.error("FSDP requires a PyTorch build with NCCL support")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    py_rng = random.Random(args.seed)

    with open(f"{args.data_dir}/meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    if not meta.get("masked"):
        raise SystemExit("meta says unmasked; run sft_data.py, not data.py, for this dir")

    base = (
        torch.load(args.base, map_location="cpu", weights_only=False)
        if not fsdp_enabled or rank == 0 else None
    )
    if fsdp_enabled:
        base_info = [{
            "cfg": base["cfg"],
            "step": base.get("step"),
            "best_val": base.get("best_val"),
        } if rank == 0 else None]
        dist.broadcast_object_list(base_info, src=0, device=device)
        base_info = base_info[0]
    else:
        base_info = base
    cfg = GPTConfig(**base_info["cfg"])
    if args.loss_backend is not None:
        cfg.loss_backend = args.loss_backend
    if fsdp_enabled and cfg.loss_backend != "chunked":
        raise SystemExit("the current FSDP path requires --loss-backend chunked")
    if cfg.vocab_size != meta["vocab_size"]:
        raise SystemExit(f"vocab mismatch: base {cfg.vocab_size} vs data {meta['vocab_size']}. "
                         "SFT must reuse the pretrain tokenizer.")
    if int(meta.get("block_size", 1024)) > cfg.block_size:
        raise SystemExit(f"SFT data context {meta['block_size']} exceeds base model context "
                         f"{cfg.block_size}; pretrain a model with a larger --block-size.")

    model = GPT(cfg)
    if not fsdp_enabled or rank == 0:
        model.load_state_dict(base["model"])
    base_step, base_val = base_info.get("step"), base_info.get("best_val")
    params = model.num_params()

    hw = detect_hardware(device if device.type == "cuda" else None)
    auto_cfg = auto_sft_config(
        params, hw["vram_gb"], hw["bf16"], hw["bnb"], fsdp_enabled=fsdp_enabled,
    )
    if args.optimizer is None:
        args.optimizer = auto_cfg["optimizer"]
    if args.weight_dtype == "auto":
        args.weight_dtype = auto_cfg["weight_dtype"]
    if fsdp_enabled and args.optimizer != "adamw":
        p.error("FSDP CPU-offload currently supports only --optimizer adamw")
    if args.micro_tokens is None:
        args.micro_tokens = auto_cfg["micro_tokens"]
    if args.accum_steps is None:
        args.accum_steps = auto_cfg["accum_steps"]
    if args.checkpoint is None:
        args.checkpoint = auto_cfg["checkpoint"]
    if args.probe_tokens is None:
        args.probe_tokens = auto_cfg["probe_tokens"]
    if args.compile is None:
        args.compile = auto_cfg["compile"]

    compile_enabled = bool(args.compile) and not fsdp_enabled and device.type == "cuda"
    amp_dtype = (
        torch.float16 if fsdp_enabled else
        (torch.bfloat16 if device.type == "cuda" and hw["bf16"] else torch.float16)
    )
    model_dtype = (
        torch.bfloat16
        if (args.weight_dtype == "bf16" and amp_dtype == torch.bfloat16 and not fsdp_enabled and device.type == "cuda")
        else torch.float32
    )

    if rank == 0:
        print(f"[sft] base {args.base} step={base_step} val={base_val}")
        if device.type == "cuda":
            print(f"[hw] {hw['gpu_name']} ({hw['vram_gb']:.1f} GB VRAM) · "
                  f"weights={str(model_dtype).replace('torch.', '')} opt={args.optimizer} "
                  f"ckpt={args.checkpoint} micro_tokens={args.micro_tokens} compile={compile_enabled}")
    del base, base_info
    model.set_checkpoint_stride(STRIDES[args.checkpoint])

    if fsdp_enabled:
        model = FullyShardedDataParallel(
            model,
            auto_wrap_policy=partial(
                transformer_auto_wrap_policy, transformer_layer_cls={Block}
            ),
            cpu_offload=CPUOffload(offload_params=True),
            mixed_precision=MixedPrecision(
                param_dtype=amp_dtype,
                reduce_dtype=amp_dtype,
                buffer_dtype=torch.float32,
            ),
            device_id=device,
            sync_module_states=True,
            use_orig_params=True,
            limit_all_gathers=True,
        )
        model.config = cfg
        model.cfg = cfg
        raw = model
    else:
        model = model.to(device=device, dtype=model_dtype)
        model.configure_gqa(device, amp_dtype)
        raw = model
    if compile_enabled:
        model = torch.compile(model, dynamic=False)

    train = SftSet(args.data_dir, "train", cfg.block_size)
    val = SftSet(args.data_dir, "val", cfg.block_size)
    tb = BatchBuilder(train, device)
    vb = BatchBuilder(val, device)

    per_epoch = sum(len(idxs) // max(1, args.micro_tokens // w)
                    for w, idxs in train.buckets.items())
    if fsdp_enabled:
        per_epoch = per_epoch // (world_size * args.accum_steps) * world_size * args.accum_steps
        if per_epoch == 0:
            raise SystemExit("not enough SFT batches for one FSDP optimizer step; "
                             "lower --micro-tokens or --accum-steps")
    steps_per_epoch = max(1, per_epoch // (world_size * args.accum_steps)
                         if fsdp_enabled else per_epoch // args.accum_steps)
    total = args.max_steps if args.max_steps > 0 else max(1, int(steps_per_epoch * args.epochs))
    warmup = max(1, int(total * args.warmup_frac))

    # Weight decay on 2D matrices only (0.01), 0.0 on 1D norms
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = create_optimizer(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), optimizer_name=args.optimizer,
        fused=(device.type == "cuda" and not fsdp_enabled),
    )
    amp = torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
    scaler = (
        ShardedGradScaler(enabled=True)
        if fsdp_enabled else
        torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_path = f"{args.ckpt_dir}/best.pt"
    last_path = f"{args.ckpt_dir}/last.pt"
    interrupt_path = f"{args.ckpt_dir}/interrupt.pt"
    start, best = 0, float("inf")
    elapsed_offset = 0.0
    seen_examples = 0
    probe_i = 0
    hist_init = []
    resume_ep = 0
    resume_bi = 0
    resume_epoch_rng = None

    if args.resume:
        resume_path, c = pick_resume_checkpoint(args.ckpt_dir)
        if c is None:
            p.error(f"--resume requested but no valid Aletheia SFT checkpoint exists in {args.ckpt_dir}")
        if fsdp_enabled:
            resume_info = [{
                "cfg": c.get("cfg", {}),
                "step": c.get("step", 0),
                "best_val": c.get("best_val", float("inf")),
                "scaler": c.get("scaler"),
                "optimizer_name": c.get("optimizer_name", "adamw"),
                "elapsed_sec": c.get("elapsed_sec", 0.0),
                "seen_examples": c.get("seen_examples", 0),
                "probe_i": c.get("probe_i", 0),
                "loss_hist": c.get("loss_hist", []),
                "epoch": c.get("epoch", 0),
                "batch_idx": c.get("batch_idx", 0),
                "epoch_rng": c.get("epoch_rng"),
                "rng": c.get("rng"),
            } if rank == 0 else None]
            dist.broadcast_object_list(resume_info, src=0, device=device)
            resume_info = resume_info[0]
        else:
            resume_info = c

        if resume_info.get("cfg", {}).get("vocab_size") != cfg.vocab_size:
            if rank == 0:
                print("[sft] checkpoint vocab mismatch, starting fresh")
        else:
            checkpoint_optimizer = resume_info.get("optimizer_name", "adamw")
            if checkpoint_optimizer != args.optimizer:
                raise SystemExit(
                    f"[sft] cannot resume with optimizer {args.optimizer}: "
                    f"checkpoint uses {checkpoint_optimizer}"
                )
            if fsdp_enabled:
                with FullyShardedDataParallel.state_dict_type(
                    raw, StateDictType.FULL_STATE_DICT,
                    FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                ):
                    raw.load_state_dict(c["model"] if rank == 0 else {})
            else:
                raw.load_state_dict(c["model"])
            if not fsdp_enabled and "optimizer" in c:
                try:
                    opt.load_state_dict(c["optimizer"])
                except ValueError:
                    # Legacy SFT checkpoints had 1 param group instead of decay/no-decay split
                    from train import load_optimizer_state
                    load_optimizer_state(opt, raw, c["optimizer"])
            if resume_info.get("scaler"):
                scaler.load_state_dict(resume_info["scaler"])
            restore_rng_state(resume_info.get("rng"), py_rng=py_rng)
            start = int(resume_info.get("step", 0))
            best = float(resume_info.get("best_val", float("inf")))
            elapsed_offset = float(resume_info.get("elapsed_sec", 0.0))
            seen_examples = int(resume_info.get("seen_examples", 0))
            probe_i = int(resume_info.get("probe_i", 0))
            hist_init = list(resume_info.get("loss_hist", []))
            resume_ep = int(resume_info.get("epoch", 0))
            resume_bi = int(resume_info.get("batch_idx", 0))
            resume_epoch_rng = resume_info.get("epoch_rng")
            if rank == 0:
                print(f"[sft] resumed from {resume_path} at step {start:,}/{total:,} "
                      f"(epoch {resume_ep}, batch {resume_bi})")
        del c, resume_info
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tok = Tokenizer(f"{args.data_dir}/tok.model")
    vtotal = hw["vram_gb"] if device.type == "cuda" else 1.0
    mode = "compile" if compile_enabled else "eager"
    tag = f"a{args.accum_steps}·{args.checkpoint}·{args.optimizer}·{mode}"
    dash = Dashboard(cfg, params, total, tag,
                     enabled=rank == 0 and sys.stdout.isatty(),
                     elapsed_offset=elapsed_offset)
    dash.hist.extend(hist_init)
    step = start
    stopper = GracefulStop(args.ckpt_dir).install()

    def save(paths, cur_ep=0, cur_bi=0, cur_epoch_rng=None):
        if isinstance(paths, str):
            paths = [paths]
        if fsdp_enabled:
            with FullyShardedDataParallel.state_dict_type(
                raw, StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            ):
                state = raw.state_dict()
            if rank == 0:
                payload = {
                    "model": state,
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "best_val": best,
                    "elapsed_sec": time.time() - dash.t0,
                    "seen_examples": seen_examples,
                    "probe_i": probe_i,
                    "loss_hist": list(dash.hist),
                    "epoch": cur_ep,
                    "batch_idx": cur_bi,
                    "epoch_rng": cur_epoch_rng,
                    "rng": capture_rng_state(py_rng=py_rng),
                    "cfg": asdict(cfg),
                    "phase": "sft",
                    "optimizer_name": args.optimizer,
                    "optimizer_reset_on_resume": True,
                }
                for path in paths:
                    atomic_torch_save(payload, path)
        elif rank == 0:
            payload = {
                "model": raw.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "best_val": best,
                "elapsed_sec": time.time() - dash.t0,
                "seen_examples": seen_examples,
                "probe_i": probe_i,
                "loss_hist": list(dash.hist),
                "epoch": cur_ep,
                "batch_idx": cur_bi,
                "epoch_rng": cur_epoch_rng,
                "rng": capture_rng_state(py_rng=py_rng),
                "cfg": asdict(cfg),
                "phase": "sft",
                "optimizer_name": args.optimizer,
            }
            for path in paths:
                atomic_torch_save(payload, path)

    @torch.no_grad()
    def evaluate(n=12):
        raw.eval()
        batches = epoch_batches(val, args.micro_tokens, random.Random(99))[:n]
        tot, cnt = 0.0, 0
        for rows, width in batches:
            x, y, m = vb.build(rows, width)
            k = int(m.sum())
            if k:
                with amp:
                    _, loss = raw(x, y, m)
                tot += loss.item() * k
                cnt += k
        raw.train()
        return tot / max(cnt, 1)

    model.train()
    opt.zero_grad(set_to_none=True)
    running = torch.zeros((), device=device)
    nwin, micro = 0, 0
    shown, val_loss = float("nan"), None
    vgb = vlive = vresv = 0.0
    last_v = 0.0
    last_save_t = time.time()
    cur_width, cur_bs = 0, 0
    paused = False
    ep = resume_ep
    cur_bi = 0
    epoch_rng_state = None

    try:
        while step < total and not paused:
            if resume_epoch_rng is not None:
                py_rng.setstate(resume_epoch_rng)
                epoch_rng_state = resume_epoch_rng
                resume_epoch_rng = None
                start_bi = resume_bi
                resume_bi = 0
            else:
                epoch_rng_state = py_rng.getstate()
                start_bi = 0

            batches = epoch_batches(train, args.micro_tokens, py_rng)
            if fsdp_enabled:
                group = world_size * args.accum_steps
                batches = batches[:len(batches) // group * group][rank::world_size]
            if not batches:
                raise SystemExit("no full batches; lower --micro-tokens")

            for bi in range(start_bi, len(batches)):
                cur_bi = bi
                rows, width = batches[bi]
                x, y, m = tb.build(rows, width)
                cur_width, cur_bs = width, len(rows)
                sync_context = (
                    model.no_sync()
                    if fsdp_enabled and micro < args.accum_steps - 1
                    else nullcontext()
                )
                with sync_context:
                    with amp:
                        _, loss = model(x, y, m)
                    loss = loss / args.accum_steps
                    scaler.scale(loss).backward()
                running += loss.detach() * args.accum_steps
                seen_examples += len(rows)
                micro += 1
                if micro < args.accum_steps:
                    continue
                micro = 0

                lr = get_lr(step, warmup, total, args.lr, args.lr / 10)
                for g in opt.param_groups:
                    g["lr"] = lr
                scaler.unscale_(opt)
                if fsdp_enabled:
                    grad_norm = model.clip_grad_norm_(1.0)
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                check_val = running if grad_norm is None else (running + grad_norm)
                step_ok = bool(torch.isfinite(check_val).item())
                if step_ok:
                    scaler.step(opt)
                    scaler.update()
                else:
                    if rank == 0 and not dash.enabled:
                        print(f"[sft] warning: non-finite loss/grad at step {step}; skipping update", flush=True)
                    scaler.update()
                    running.zero_()
                opt.zero_grad(set_to_none=True)
                step += 1
                nwin += 1

                now = time.time()
                need_log = (nwin >= args.log_every) or (step == total)
                need_eval = (args.eval_every > 0 and step % args.eval_every == 0) or (step == total)
                need_periodic_save = (args.save_minutes > 0 and (now - last_save_t) >= args.save_minutes * 60.0)

                if need_log or need_eval:
                    if nwin > 0:
                        window_loss = running.clone()
                        if distributed:
                            dist.all_reduce(window_loss)
                            window_loss /= world_size
                        shown = (window_loss / (nwin * args.accum_steps)).item()
                        running.zero_()
                        nwin = 0
                        if rank == 0:
                            dash.hist.append(shown)

                    shown_examples = seen_examples
                    if distributed:
                        examples_tensor = torch.tensor(seen_examples, device=device)
                        dist.all_reduce(examples_tensor)
                        shown_examples = int(examples_tensor.item())

                    if device.type == "cuda" and now - last_v >= 5.0:
                        free_b, total_b = torch.cuda.mem_get_info(device)
                        vgb = (total_b - free_b) / 1e9
                        vlive = torch.cuda.memory_allocated() / 1e9
                        vresv = torch.cuda.memory_reserved() / 1e9
                        last_v = now

                    if need_eval:
                        val_loss = evaluate()
                        save_paths = [last_path]
                        if val_loss < best:
                            best = val_loss
                            save_paths.append(best_path)
                        save(save_paths, cur_ep=ep, cur_bi=bi + 1, cur_epoch_rng=epoch_rng_state)
                        last_save_t = time.time()
                        probe = PROBES[probe_i % len(PROBES)]
                        probe_i += 1
                        if args.probe_tokens > 0:
                            sample = respond(
                                raw, tok, probe, device, max_new=args.probe_tokens,
                                temperature=0 if fsdp_enabled else 0.7,
                            )
                            if rank == 0:
                                dash.sample = f"{probe}  ->  {sample}"
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                    if rank == 0:
                        dash.draw(step, shown, val_loss, best, lr, shown_examples,
                                  vgb, vlive, vresv, vtotal, cur_width, cur_bs, start_step=start)
                    if rank == 0 and not dash.enabled:
                        vstr = f"{val_loss:.4f}" if val_loss is not None else "nan"
                        print(f"step {step}/{total} loss {shown:.4f} val {vstr} "
                              f"lr {lr:.2e} vram {vgb:.2f}GB", flush=True)
                elif need_periodic_save:
                    save([last_path], cur_ep=ep, cur_bi=bi + 1, cur_epoch_rng=epoch_rng_state)
                    last_save_t = time.time()

                stop_flag = stopper.requested or (rank == 0 and stopper.check_pause_file())
                if distributed:
                    t_stop = torch.tensor(1 if stop_flag else 0, device=device)
                    dist.all_reduce(t_stop, op=dist.ReduceOp.MAX)
                    stop_flag = bool(t_stop.item())
                if stop_flag:
                    paused = True
                    save([last_path, interrupt_path], cur_ep=ep, cur_bi=bi + 1, cur_epoch_rng=epoch_rng_state)
                    break

                if step >= total:
                    break
            if paused:
                break
            ep += 1
            if args.max_steps <= 0 and ep >= math.ceil(args.epochs):
                break
    finally:
        dash.close()

    if paused:
        if rank == 0:
            print(f"\n[sft] paused cleanly at step {step:,}/{total:,} ({stopper.signal_name}).")
            print(f"[sft] saved {last_path} & {interrupt_path} (exact epoch={ep}, batch={cur_bi + 1}).")
            print("[sft] resume any day with:")
            print(f"  python instruct.py --data-dir {shlex.quote(args.data_dir)} "
                  f"--base {shlex.quote(args.base)} --ckpt-dir {shlex.quote(args.ckpt_dir)} "
                  f"--optimizer {args.optimizer} --weight-dtype {args.weight_dtype} --resume")
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
        return

    try:
        save([last_path, f"{args.ckpt_dir}/final.pt"], cur_ep=ep, cur_bi=0, cur_epoch_rng=None)
        if rank == 0:
            print(f"\n[sft] done. steps={step:,} best val={best:.4f} -> {best_path}")
        if args.probe_tokens > 0:
            for probe in PROBES:
                sample = respond(
                    raw, tok, probe, device, max_new=args.probe_tokens,
                    temperature=0 if fsdp_enabled else 0.7,
                )
                if rank == 0:
                    print(f"  {probe}\n    {sample}")
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
