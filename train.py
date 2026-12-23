"""train.py - single-file GPT pretraining: auto-VRAM configs, atomic pause/resume, terminal dashboard.

Example:
    python train.py --data-dir data/pretrain --ckpt-dir checkpoints/run1 --preset 350m \\
        --position-encoding rope --block-size 1024 --batch-size 2 --accum-steps 8 \\
        --compile --save-minutes 15 --ema-decay 0.999

Notes:
  * Ctrl+C (or SIGTERM) finishes the current step, saves atomically and exits; re-run with --resume.
  * While the dashboard is up, stderr goes to train_stderr.log; metrics go to <ckpt-dir>/train_log.jsonl.
  * --no-dashboard (or NO_COLOR / TERM=dumb / non-tty) falls back to plain log lines.
"""
import argparse
import json
import math
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

# must precede torch import: expandable segments avoid fixed-pool fragmentation on Linux
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# opt into Triton's upcoming default (FP fusion off); this also silences its warning
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel,
    MixedPrecision,
    StateDictType,
)
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

# Enable optimized SDPA kernels with the math backend as a fallback. PyTorch
# GQA attention needs that fallback on pre-Ampere cards such as the T4.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cudnn.benchmark = True

# module level, aliased: a function-local `import torch._dynamo` would shadow
# `torch` inside that function and break every earlier torch.* reference
try:
    import torch._dynamo as _dynamo
except Exception:
    _dynamo = None

from data import Tokenizer
from model import Block, GPT, GPTConfig, PRESETS, generate
from optim import create_optimizer
from training_windows import window_starts
from context_curriculum import parse_curriculum, plan_curriculum, context_at_step, microbatch_plan
from runtime_utils import (
    GracefulStop,
    atomic_torch_save,
    auto_pretrain_config,
    capture_rng_state,
    detect_hardware,
    pick_resume_checkpoint,
    print_doctor,
    restore_rng_state,
)

APP_NAME = "ALETHEIA"   # shown in the dashboard header
RESET = "\033[0m"; BOLD = "\033[1m"; DIM = "\033[2m"
def fg(n): return f"\033[38;5;{n}m"
def bg(n): return f"\033[48;5;{n}m"

# green-on-black palette: dark -> bright "matrix" ramp
GRAD = (22, 28, 34, 40, 46, 82, 118)
LIME, MINT, MOSS, FOREST = 118, 156, 34, 22
INK, DIMINK, FAINT, TRACK = 252, 108, 65, 236
GREEN, YELLOW, RED = 46, 214, 196      # YELLOW/RED only used for the VRAM safety readout

ANSI_RE = re.compile(r"\033\[[0-9;]*m")
def vislen(s): return len(ANSI_RE.sub("", s))
def pad(s, w):
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s

SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"
STRIDES = {"none": 0, "selective": 2, "full": 1}


def grad(i, n):
    """colour for cell i of n along the green ramp"""
    return GRAD[min(len(GRAD) - 1, int(i / max(1, n - 1) * (len(GRAD) - 1)))]


def sparkline(vals, width=30):
    vals = list(vals)[-width:]
    if len(vals) < 2:
        return fg(FAINT) + "·" * width + RESET
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    out = []
    for v in vals:
        lvl = max(0, min(7, int((v - lo) / rng * 7)))
        out.append(fg(GRAD[lvl * (len(GRAD) - 1) // 7]) + BLOCKS[lvl])
    return "".join(out) + RESET


def bar(frac, width, color=None):
    """smooth gradient bar; pass color to force a single colour (e.g. VRAM)"""
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    s = ""
    for i in range(full):
        s += fg(color if color is not None else grad(i, width)) + "█"
    if full < width:
        s += fg(color if color is not None else grad(full, width)) + parts[int((filled - full) * 8)]
        s += fg(TRACK) + "░" * (width - full - 1)
    return s + RESET


def trend(hist):
    h = list(hist)
    if len(h) < 8:
        return fg(FAINT) + "·" + RESET
    half = len(h) // 2
    a, b = sum(h[:half]) / half, sum(h[half:]) / (len(h) - half)
    if b < a * 0.995: return fg(GREEN) + BOLD + "▼" + RESET
    if b > a * 1.005: return fg(DIMINK) + "▲" + RESET
    return fg(MOSS) + "▬" + RESET


def vram_info(frac):
    if frac < 0.85: return GREEN, "NORMAL"
    if frac < 0.95: return YELLOW, "HIGH"
    return RED, "CRITICAL"


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class Dashboard:
    def __init__(self, cfg, params, target_tokens, tag, enabled=True, elapsed_offset=0.0):
        self.cfg, self.params, self.target, self.tag = cfg, params, target_tokens, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=60)
        self.frame = 0
        self.sample = ""
        self.t0 = time.time() - elapsed_offset
        self._saved_err = None
        self._tty = None
        self.banner = None
        self._last = None
        self.info = {}   # extra diagnostics shown in METRICS (grad stats, EMA compare, health)
        if enabled:
            # no echo / no line buffering: typing or scrolling can't paint text into the UI
            try:
                import termios
                fd = sys.stdin.fileno()
                old = termios.tcgetattr(fd)
                new = termios.tcgetattr(fd)
                new[3] &= ~(termios.ECHO | termios.ICANON)   # keep ISIG so Ctrl+C still works
                termios.tcsetattr(fd, termios.TCSANOW, new)
                self._tty = (termios, fd, old)
            except Exception:
                self._tty = None
            # stray warnings (torch/triton/compile workers) would scribble over the TUI:
            # send fd 2 to a log file while the dashboard is up
            try:
                sys.stderr.flush()
                self._saved_err = os.dup(2)
                log_fd = os.open("train_stderr.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    os.dup2(log_fd, 2)
                finally:
                    os.close(log_fd)
            except OSError:
                self._saved_err = None
            sys.stdout.write("\033[?1049h\033[?1007l\033[?1000l\033[2J\033[?25l"); sys.stdout.flush()

    def panel(self, title, body):
        W = self.W
        rows = [fg(MOSS) + "╭" + fg(LIME) + BOLD + f"─{title} " + RESET
                + fg(MOSS) + "─" * max(0, W - 4 - vislen(title)) + "╮" + RESET]
        for line in body:
            rows.append(fg(MOSS) + "│" + RESET + pad(line, W - 2) + fg(MOSS) + "│" + RESET)
        rows.append(fg(MOSS) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return rows

    def draw(self, st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done,
             vlive=0.0, vresv=0.0):
        if not self.enabled:
            return
        self._last = (st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done, vlive, vresv)
        try:
            self._draw(*self._last)
        except Exception as e:  # the UI must never kill a training run
            self.close(); self.enabled = False
            print(f"[train] dashboard disabled after error: {e!r}", flush=True)

    def notify(self, text):
        """show a banner right now (used by Ctrl+C / save) and repaint the last frame"""
        self.banner = text
        if self.enabled and self._last is not None:
            try:
                self._draw(*self._last)
            except Exception:
                pass

    def _draw(self, st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done, vlive, vresv):
        self.frame += 1
        W0 = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        if W0 != self.W:  # terminal was resized: redraw cleanly
            self.W = W0; sys.stdout.write("\033[2J")
        W = self.W; bw = W - 40
        spin = fg(GRAD[self.frame % len(GRAD)]) + BOLD + SPIN[self.frame % len(SPIN)] + RESET
        live = fg(GREEN if (self.frame // 2) % 2 == 0 else MOSS) + "●" + RESET
        lab = lambda s: f"{fg(DIMINK)}{s}{RESET}"
        val_ = lambda s: f"{fg(INK)}{s}{RESET}"

        title = "".join(fg(grad(i, max(2, len(APP_NAME)))) + c for i, c in enumerate(APP_NAME)) + RESET
        rows = []
        if self.banner:
            rows += self.panel(" ⏻ STOPPING ", [
                f" {bg(FOREST)}{fg(LIME)}{BOLD} {self.banner} {RESET}"])
        rows += self.panel(f" ◆ {title}{fg(LIME)}{BOLD} · {self.cfg.n_layer}L/{self.cfg.n_head}H/{self.cfg.n_embd}d ", [
            f" {live} {fg(GREEN)}{BOLD}TRAINING{RESET}   "
            f"{lab('params')} {val_(f'{self.params/1e6:.1f}M')}   "
            f"{lab('vocab')} {val_(self.cfg.vocab_size)}   "
            f"{lab('lr')} {val_(f'{lr:.1e}')}",
            f" {fg(FAINT)}{self.tag}{RESET}{fg(FAINT)}  ·  {time.strftime('%H:%M:%S')}{RESET}"])

        frac = st / mx if mx else 0
        rows += self.panel(" PROGRESS ", [
            f" {bar(frac, bw)} {fg(LIME)}{BOLD}{frac*100:5.1f}%{RESET}",
            f" {spin} {lab('step')} {val_(f'{st:,}/{mx:,}')}   "
            f"{lab('tokens')} {val_(f'{done/1e9:.3f}B/{self.target/1e9:.2f}B')}",
            f"   {lab('elapsed')} {val_(fmt_time(time.time()-self.t0))}   "
            f"{lab('ETA')} {fg(LIME)}{fmt_time(eta)}{RESET}"])

        vs = val_(f"{val:.4f}") if val is not None else fg(FAINT) + "  —  " + RESET
        metrics = [
            f" {lab('loss ')} {fg(LIME)}{BOLD}{loss:.4f}{RESET} {trend(self.hist)}  {sparkline(self.hist, W - 40)}",
            f" {lab('val  ')} {vs}   {lab('best')} {fg(LIME)}{BOLD}{best:.4f}{RESET}{fg(GREEN) + ' ★' + RESET if (val is not None and val <= best) else ''}   "
            f"{lab('speed')} {fg(GREEN)}{BOLD}{tps/1000:.1f}k{RESET} {lab('tok/s')}"]
        inf = self.info
        if inf.get("val_raw") is not None and inf.get("val_ema") is not None:
            vr, ve = inf["val_raw"], inf["val_ema"]
            win = ve <= vr
            metrics.append(
                f" {lab('ema  ')} {lab('raw')} {val_(f'{vr:.4f}')}  {lab('ema')} {val_(f'{ve:.4f}')}  "
                f"{fg(GREEN if win else YELLOW)}{BOLD}{'EMA wins' if win else 'raw wins'} "
                f"{abs(ve - vr) / max(vr, 1e-9) * 100:.1f}%{RESET}")
        g = inf.get("grad")
        if g:
            metrics.append(
                f" {lab('grad ')} {lab('pre')} {val_(f'{g[0]:.2f}')} {lab('post')} {val_(f'{g[1]:.2f}')} "
                f"{lab('max')} {val_(f'{g[2]:.1f}')} {lab('clip')} {val_(f'{g[3]:.0f}%')} {lab('skip')} {val_(g[5])}")
        h = inf.get("health")
        if h:
            sc, ni, ow, mp = h
            metrics.append(
                f" {lab('health')} {fg(YELLOW if sc else GREEN)}spikes {sc}{RESET} · "
                f"{fg(YELLOW if ni >= ow else GREEN)}val stall {ni}/{ow}{RESET}"
                + (f" · {lab('mask')} {val_(f'{mp:.0f}%')}" if mp is not None else ""))
        rows += self.panel(" METRICS ", metrics)

        vc, label = vram_info(vfrac)
        rows += self.panel(" VRAM ", [
            f" {bar(vfrac, bw, None if vc == GREEN else vc)} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{lab(f'/{vtotal:.2f} GB')}",
            f" {fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}live {vlive:.2f} · "
            f"reserved {vresv:.2f} · peak {vpeak:.2f} GB{RESET}"])

        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 6) * 3]
            lines = [s[i:i + W - 6] for i in range(0, len(s), W - 6)] or [""]
            cur = fg(GREEN) + ("▌" if self.frame % 2 == 0 else " ") + RESET
            body = [f" {fg(MINT)}{l}{RESET}" for l in lines]
            body[-1] += cur
            rows += self.panel(" SAMPLE ", body)
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()
            if self._tty is not None:
                termios, fd, old = self._tty
                try:
                    termios.tcflush(fd, termios.TCIFLUSH)   # drop anything typed during the run
                    termios.tcsetattr(fd, termios.TCSADRAIN, old)
                except Exception:
                    pass
                self._tty = None
            if self._saved_err is not None:
                os.dup2(self._saved_err, 2); os.close(self._saved_err); self._saved_err = None


class WindowSource:
    """Random windows over a corpus with HDD-friendly async slab pooling + double-buffered H2D DMA.

    For small files (<= 134 MB), loads once sequentially into RAM.
    For large files on HDD/SSD (e.g. 80 GB 20B-token binary), maintains an in-RAM pool of
    shuffled 16 MB sequential slabs and prefetches the next slab asynchronously in a background
    thread, eliminating random HDD seeks while preserving uniform corpus coverage.
    """

    def __init__(self, ids_path, mask_path, block, batch, device,
                 use_slab_pool=False, slab_tokens=4_194_304, pool_slabs=8):
        self.ids_path = str(ids_path)
        self.mask_path = str(mask_path) if mask_path and os.path.exists(mask_path) else None
        self.bs, self.batch = block, batch
        self.slab_tokens = slab_tokens
        self.pool_slabs = pool_slabs
        self._prefetch_thread = None
        self._prefetch_result = None
        self._pool_ids = None
        self._pool_mask = None

        file_bytes = os.path.getsize(self.ids_path)
        self.n = file_bytes // 4
        assert self.n > block + 2, f"{ids_path} too small"

        max_ram_preload_bytes = slab_tokens * pool_slabs * 4  # ~134 MB
        if file_bytes <= max_ram_preload_bytes:
            self.ids = np.fromfile(self.ids_path, dtype=np.int32)
            self.mask = np.fromfile(self.mask_path, dtype=np.int32) if self.mask_path else None
            self.mode = "ram"
        elif use_slab_pool and self.n >= slab_tokens + block + 2:
            self.ids = None
            self.mask = None
            self.mode = "slab"
            self._init_slabs()
        else:
            self.ids = np.memmap(self.ids_path, dtype=np.int32, mode="r")
            self.mask = np.memmap(self.mask_path, dtype=np.int32, mode="r") if self.mask_path else None
            self.mode = "memmap"

        self._hx = [torch.empty((batch, block), dtype=torch.long).pin_memory() for _ in range(2)]
        self._hy = [torch.empty((batch, block), dtype=torch.long).pin_memory() for _ in range(2)]
        self._dx = [torch.empty((batch, block), dtype=torch.long, device=device) for _ in range(2)]
        self._dy = [torch.empty((batch, block), dtype=torch.long, device=device) for _ in range(2)]
        self._ev = [torch.cuda.Event() for _ in range(2)]
        self._slot = 0
        if self.mask_path is not None:
            self._hm = [torch.empty((batch, block), dtype=torch.long).pin_memory() for _ in range(2)]
            self._dm = [torch.empty((batch, block), dtype=torch.long, device=device) for _ in range(2)]

    def _read_slab(self, slab_idx):
        start = int(slab_idx) * self.slab_tokens
        count = min(self.slab_tokens + self.bs + 1, self.n - start)
        with open(self.ids_path, "rb") as f:
            f.seek(start * 4)
            ids_arr = np.fromfile(f, dtype=np.int32, count=count)
        mask_arr = None
        if self.mask_path is not None:
            with open(self.mask_path, "rb") as fm:
                fm.seek(start * 4)
                mask_arr = np.fromfile(fm, dtype=np.int32, count=count)
        return ids_arr, mask_arr

    def _init_slabs(self):
        self._num_slabs = max(1, (self.n - self.bs - 1) // self.slab_tokens)
        self._pool_n = min(self.pool_slabs, self._num_slabs)
        self._slab_order = np.random.permutation(self._num_slabs).tolist()
        self._slab_cursor = 0
        self._replace_idx = 0
        self._batches_in_slab = 0
        self._swap_every = max(1, self.slab_tokens // max(1, self.batch * self.bs))

        self._pool_ids = []
        self._pool_mask = [] if self.mask_path is not None else None
        for _ in range(self._pool_n):
            idx = self._next_slab_id()
            ids_arr, mask_arr = self._read_slab(idx)
            self._pool_ids.append(ids_arr)
            if self._pool_mask is not None:
                self._pool_mask.append(mask_arr)
        if self._num_slabs > self._pool_n:
            self._start_prefetch()

    def _next_slab_id(self):
        if self._slab_cursor >= len(self._slab_order):
            self._slab_order = np.random.permutation(self._num_slabs).tolist()
            self._slab_cursor = 0
        idx = self._slab_order[self._slab_cursor]
        self._slab_cursor += 1
        return idx

    def _start_prefetch(self):
        next_id = self._next_slab_id()

        def _worker():
            self._prefetch_result = self._read_slab(next_id)

        self._prefetch_thread = threading.Thread(target=_worker, daemon=True)
        self._prefetch_thread.start()

    def _maybe_swap_slab(self):
        if self._num_slabs <= self._pool_n:
            return
        self._batches_in_slab += 1
        if self._batches_in_slab < self._swap_every:
            return
        self._batches_in_slab = 0
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            ids_arr, mask_arr = self._prefetch_result
            self._prefetch_result = None
            self._prefetch_thread = None
            self._pool_ids[self._replace_idx] = ids_arr
            if self._pool_mask is not None:
                self._pool_mask[self._replace_idx] = mask_arr
            self._replace_idx = (self._replace_idx + 1) % self._pool_n
        self._start_prefetch()

    def get_slab_state(self):
        if self.mode != "slab":
            return None
        return {
            "slab_order": self._slab_order,
            "slab_cursor": self._slab_cursor,
            "replace_idx": self._replace_idx,
            "batches_in_slab": self._batches_in_slab,
        }

    def set_slab_state(self, state):
        if self.mode != "slab" or not state:
            return
        order = state.get("slab_order")
        if not order or len(order) != self._num_slabs:
            return
        self.close()
        self._slab_order = list(order)
        self._slab_cursor = int(state.get("slab_cursor", 0))
        self._replace_idx = int(state.get("replace_idx", 0)) % self._pool_n
        self._batches_in_slab = int(state.get("batches_in_slab", 0))
        # Refill pool ending right before current cursor so resume continues smoothly
        start_pos = max(0, self._slab_cursor - self._pool_n)
        for slot_i in range(self._pool_n):
            idx = self._slab_order[(start_pos + slot_i) % len(self._slab_order)]
            ids_arr, mask_arr = self._read_slab(idx)
            self._pool_ids[slot_i] = ids_arr
            if self._pool_mask is not None:
                self._pool_mask[slot_i] = mask_arr
        if self._num_slabs > self._pool_n:
            self._start_prefetch()

    def close(self):
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
            self._prefetch_result = None

    def get_batch(self):
        if self.mode != "slab":
            starts = np.random.randint(0, self.n - self.bs - 1, size=(self.batch,), dtype=np.int64)
            return self.batch_at(starts)

        self._maybe_swap_slab()
        s = self._slot
        self._slot ^= 1
        self._ev[s].synchronize()

        hxn = self._hx[s].numpy()
        hyn = self._hy[s].numpy()
        bs = self.bs
        pool_n = len(self._pool_ids)
        slots = np.random.randint(0, pool_n, size=(self.batch,))
        positions = []
        for j, sl in enumerate(slots):
            arr = self._pool_ids[int(sl)]
            pos = int(np.random.randint(0, len(arr) - bs - 1))
            positions.append(pos)
            hxn[j] = arr[pos:pos + bs]
            hyn[j] = arr[pos + 1:pos + 1 + bs]

        self._dx[s].copy_(self._hx[s], non_blocking=True)
        self._dy[s].copy_(self._hy[s], non_blocking=True)
        if self._pool_mask is None:
            self._ev[s].record()
            return self._dx[s], self._dy[s], None

        # mask is aligned to the targets (same offsets as batch_at: [pos+1 : pos+1+bs])
        hmn = self._hm[s].numpy()
        for j, sl in enumerate(slots):
            pos = positions[j]
            hmn[j] = self._pool_mask[int(sl)][pos + 1:pos + 1 + bs]
        self._dm[s].copy_(self._hm[s], non_blocking=True)
        self._ev[s].record()
        return self._dx[s], self._dy[s], self._dm[s]

    def fixed_starts(self, n_batches, seed):
        """Window starts for n_batches batches, drawn once from a private RNG."""
        rng = np.random.RandomState(seed)
        return [rng.randint(0, self.n - self.bs - 1, size=(self.batch,), dtype=np.int64)
                for _ in range(n_batches)]

    def batch_at(self, starts):
        s = self._slot
        self._slot ^= 1
        self._ev[s].synchronize()

        starts_1d = np.asarray(starts, dtype=np.int64).reshape(-1)
        hxn = self._hx[s].numpy()
        hyn = self._hy[s].numpy()
        bs = self.bs
        for j, pos in enumerate(starts_1d):
            p = int(pos)
            hxn[j] = self.ids[p:p + bs]
            hyn[j] = self.ids[p + 1:p + 1 + bs]

        self._dx[s].copy_(self._hx[s], non_blocking=True)
        self._dy[s].copy_(self._hy[s], non_blocking=True)
        if self.mask is None:
            self._ev[s].record()
            return self._dx[s], self._dy[s], None

        hmn = self._hm[s].numpy()
        for j, pos in enumerate(starts_1d):
            p = int(pos)
            hmn[j] = self.mask[p + 1:p + 1 + bs]
        self._dm[s].copy_(self._hm[s], non_blocking=True)
        self._ev[s].record()
        return self._dx[s], self._dy[s], self._dm[s]


class SyntheticSource:
    """In-memory synthetic batch source so --bench works before preparing a dataset."""

    def __init__(self, vocab_size, block, batch, device):
        self.x = torch.randint(0, vocab_size, (batch, block), dtype=torch.long, device=device)
        self.y = torch.randint(0, vocab_size, (batch, block), dtype=torch.long, device=device)

    def get_batch(self):
        return self.x, self.y, None


COMPILE_MODE = "default"  # set from --compile-mode
FP8_TRAIN = False         # set from --fp8
FP8_CACHED = False        # set from --fp8-cached


def _convert_fp8(model):
    """swap eligible nn.Linear -> torchao Float8Linear (FP8 matmuls, bf16 master weights).
    Same parameter names/shapes, so checkpoints stay compatible both ways. Fails soft."""
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        from torchao.float8.config import Float8GemmConfig
    except Exception as e:  # not installed / unsupported python or torch build
        print(f"[train] --fp8: torchao unavailable ({e!r}); continuing in bf16", flush=True)
        return False
    if torch.cuda.get_device_capability() < (8, 9):
        print("[train] --fp8 needs an Ada/Hopper-class GPU (sm_89+); continuing in bf16", flush=True)
        return False

    def eligible(mod, fqn):  # FP8 matmul wants dims divisible by 16
        return isinstance(mod, torch.nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0

    try:
        # Enable fast_accum on all three FP8 GEMMs (measured +7.3ms/micro speedup on RTX 4060 Ti).
        fp8_cfg = Float8LinearConfig(
            gemm_config_output=Float8GemmConfig(use_fast_accum=True),
            gemm_config_grad_input=Float8GemmConfig(use_fast_accum=True),
            gemm_config_grad_weight=Float8GemmConfig(use_fast_accum=True),
        )
        convert_to_float8_training(model, config=fp8_cfg, module_filter_fn=eligible)
    except Exception as e:
        print(f"[train] --fp8 conversion failed ({e!r}); continuing in bf16", flush=True)
        return False
    return True


def build(cfg, device, stride, compile_on, dtype=torch.float32, amp_dtype=None):
    model = GPT(cfg).to(device=device, dtype=dtype)
    model.set_checkpoint_stride(stride)
    if amp_dtype is not None:
        model.configure_gqa(device, amp_dtype)
    if FP8_CACHED and amp_dtype == torch.bfloat16:
        if torch.cuda.get_device_capability() >= (8, 9):
            from fp8_linear import convert_to_cached_fp8, refresh_fp8_weights
            n_fp8 = convert_to_cached_fp8(model, use_fast_accum=True)
            refresh_fp8_weights(model)
            print(f"[train] Cached FP8 linear enabled ({n_fp8} layers, weight cache refreshed once/step)"
                  + ("" if compile_on else " - NOTE: use --compile for best speed"), flush=True)
        else:
            print("[train] --fp8-cached needs an Ada/Hopper-class GPU (sm_89+); continuing in bf16", flush=True)
    elif FP8_TRAIN and amp_dtype == torch.bfloat16:
        if _convert_fp8(model):
            print("[train] FP8 matmuls enabled (torchao)" + ("" if compile_on else
                  " - NOTE: use --compile, FP8 is slow without it"), flush=True)
    if compile_on:
        model = torch.compile(model, mode=COMPILE_MODE)
    return model


def get_lr(step, warmup, mx, hi, lo, schedule="cosine", decay_frac=0.1):
    if warmup > 0 and step < warmup:
        return hi * (step + 1) / warmup
    if schedule == "wsd":  # warmup - stable - linear decay over the last decay_frac of training
        decay_start = max(warmup, int(mx * (1.0 - decay_frac)))
        if step < decay_start:
            return hi
        return hi + (lo - hi) * min(1.0, (step - decay_start) / max(1, mx - decay_start))
    p = min(1.0, (step - warmup) / max(1, mx - warmup))
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * p))


def raw_model(m):
    while True:
        if isinstance(m, DistributedDataParallel):
            m = m.module
        elif hasattr(m, "_orig_mod"):
            m = m._orig_mod
        else:
            return m


def decay_groups(model):
    """Weight decay on matrices only: decaying 1-D RMSNorm gains pulls them toward zero."""
    params = [p for p in model.parameters() if p.requires_grad]
    return ([p for p in params if p.dim() >= 2], [p for p in params if p.dim() < 2])


def make_optimizer(model, lr, weight_decay=0.1, fused=True, groups=None,
                   optimizer_name="adamw"):
    decay, no_decay = groups if groups is not None else decay_groups(model)
    if optimizer_name == "muon":
        # Muon for hidden matrices; the (tied) embedding/lm_head and the norms stay on AdamW
        emb = raw_model(model).wte.weight
        param_groups = [{"params": [q for q in decay if q is not emb], "weight_decay": weight_decay, "muon": True},
                        {"params": [emb], "weight_decay": weight_decay},
                        {"params": no_decay, "weight_decay": 0.0}]
    else:
        param_groups = [{"params": decay, "weight_decay": weight_decay},
                        {"params": no_decay, "weight_decay": 0.0}]
    return create_optimizer(
        param_groups, lr=lr, betas=(0.9, 0.95),
        optimizer_name=optimizer_name, fused=fused,
    )


def load_optimizer_state(opt, model, sd):
    """Load an optimizer state, including legacy single-group states."""
    if len(sd["param_groups"]) == len(opt.param_groups):
        opt.load_state_dict(sd)
        return
    if len(sd["param_groups"]) != 1:
        raise ValueError(f"optimizer state has {len(sd['param_groups'])} groups, expected 1 or "
                         f"{len(opt.param_groups)}")
    print("[train] legacy single-group optimizer state: mapping it to decay/no-decay groups")
    old_order = [p for p in model.parameters() if p.requires_grad]
    new_order = [p for g in opt.param_groups for p in g["params"]]
    new_index = {id(p): i for i, p in enumerate(new_order)}
    old_ids = sd["param_groups"][0]["params"]
    if len(old_ids) != len(new_order):
        raise ValueError("legacy optimizer state does not match the model's parameters")
    state = {new_index[id(old_order[k])]: sd["state"][old_id]
             for k, old_id in enumerate(old_ids) if old_id in sd["state"]}
    legacy = {k: v for k, v in sd["param_groups"][0].items() if k not in ("params", "weight_decay")}
    groups = []
    for g, cur in zip(opt.state_dict()["param_groups"], opt.param_groups):
        groups.append({**g, **legacy, "weight_decay": cur["weight_decay"]})
    opt.load_state_dict({"state": state, "param_groups": groups})


def bench(args, cfg, device, data_dir, masked, amp_dtype, model_dtype, compile_on):
    vram_total = torch.cuda.get_device_properties(device).total_memory / 1e9
    memory_limit = vram_total - 1.2
    has_real_data = os.path.exists(f"{data_dir}/train_ids.bin")
    results = []
    print(f"\nBenchmarking preset={args.preset} block={args.block_size} opt={args.optimizer} "
          f"weights={str(model_dtype).replace('torch.', '')} compile={compile_on} "
          f"({'real' if has_real_data else 'synthetic'} data)")
    print(f"\n{'batch':>6} {'ckpt':>10} {'tok/s':>10} {'peak GB':>9}  note")
    print("-" * 52)
    for mode in ("none", "selective", "full"):
        for batch in (1, 2, 4, 8, 16):
            model = opt = src = None
            try:
                if _dynamo is not None:
                    _dynamo.reset()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                model = build(
                    cfg, device, STRIDES[mode], compile_on, dtype=model_dtype, amp_dtype=amp_dtype
                )
                opt = make_optimizer(
                    model, 1e-4, fused=True, optimizer_name=args.optimizer
                )
                if has_real_data:
                    src = WindowSource(f"{data_dir}/train_ids.bin",
                                       f"{data_dir}/train_mask.bin" if masked else None,
                                       args.block_size, batch, device)
                else:
                    src = SyntheticSource(cfg.vocab_size, args.block_size, batch, device)
                amp = torch.autocast("cuda", dtype=amp_dtype)
                scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
                model.train()
                warm, steps, t0 = (1, 3, None) if args.block_size >= 8192 else (5, 20, None)
                use_cpu_offload = args.offload_activations
                for i in range(warm + steps):
                    if i == warm:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    x, y, m = src.get_batch()
                    offload_ctx = (
                        torch.autograd.graph.save_on_cpu(pin_memory=True)
                        if use_cpu_offload else nullcontext()
                    )
                    with offload_ctx:
                        with amp:
                            _, loss = model(x, y, m)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                dt = time.time() - t0
                tps = steps * batch * args.block_size / dt
                peak = torch.cuda.max_memory_allocated() / 1e9
                spilled = peak > vram_total - 0.25
                note = "spilled (>VRAM)" if spilled else "ok"
                results.append((batch, mode, tps, peak))
                print(f"{batch:>6} {mode:>10} {tps:>10,.0f} {peak:>9.2f}  {note}", flush=True)
                if spilled:
                    break
            except torch.cuda.OutOfMemoryError:
                print(f"{batch:>6} {mode:>10} {'-':>10} {'-':>9}  OOM", flush=True)
                break
            except Exception as exc:
                print(f"{batch:>6} {mode:>10} {'-':>10} {'-':>9}  "
                      f"{type(exc).__name__}: {str(exc)[:40]}", flush=True)
            finally:
                if src is not None and hasattr(src, "close"):
                    src.close()
                del model, opt, src
                torch.cuda.empty_cache()
    print("-" * 52)
    safe = [row for row in results if row[3] <= memory_limit]
    if safe:
        batch, mode, tps, peak = max(safe, key=lambda row: row[2])
        print(f"Fastest tested below {memory_limit:.2f} GB: batch {batch}, "
              f"checkpoint {mode}, {tps:,.0f} tok/s, peak {peak:.2f} GB.")
        print(f"Use: --batch-size {batch} --checkpoint {mode}\n")
    else:
        print(f"No tested setting stayed below the {memory_limit:.2f} GB safety limit. "
              "Try --checkpoint full, --optimizer adafactor, or a smaller preset/block size.\n")


def bench_current(args, cfg, device, masked, amp_dtype, model_dtype, compile_on):
    """Time the configured single-GPU training step without writing checkpoints."""
    real_data = os.path.exists(f"{args.data_dir}/train_ids.bin")
    torch.cuda.reset_peak_memory_stats(device)
    model = build(cfg, device, STRIDES[args.checkpoint], compile_on,
                  dtype=model_dtype, amp_dtype=amp_dtype)
    model.train()
    native_gqa = raw_model(model).blocks[0].attn._use_native_gqa
    print(f"[bench] native GQA={native_gqa}, "
          f"FlashAttention available in PyTorch={torch.backends.cuda.is_flash_attention_available()}",
          flush=True)
    opt = make_optimizer(model, args.lr, fused=True, optimizer_name=args.optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    use_slab_bench = args.slab_pool is not False
    src = (WindowSource(f"{args.data_dir}/train_ids.bin",
                        f"{args.data_dir}/train_mask.bin" if masked else None,
                        args.block_size, args.batch_size, device,
                        use_slab_pool=use_slab_bench)
           if real_data else SyntheticSource(cfg.vocab_size, args.block_size, args.batch_size, device))
    if real_data:
        print(f"[bench] WindowSource mode={src.mode} (slab_pool={use_slab_bench})", flush=True)
    amp = torch.autocast("cuda", dtype=amp_dtype)
    profile_events = []
    previous_event = None

    def mark_stage(name):
        nonlocal previous_event
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        if previous_event is not None:
            profile_events.append((name, previous_event, event))
        previous_event = event

    print(f"[bench] {'real' if real_data else 'synthetic'} data, "
          f"{args.batch_size} × {args.block_size} × {args.accum_steps} tokens/step; "
          f"checkpoint={args.checkpoint}, optimizer={args.optimizer}", flush=True)
    try:
        for i in range(args.bench_warmup + args.bench_steps):
            if i == args.bench_warmup:
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                if args.bench_profile:
                    mark_stage("start")
            for _ in range(args.accum_steps):
                x, y, mask = src.get_batch()
                if args.bench_profile and i >= args.bench_warmup:
                    mark_stage("data")
                offload = (torch.autograd.graph.save_on_cpu(pin_memory=True)
                           if args.offload_activations else nullcontext())
                with offload:
                    with amp:
                        _, loss = model(x, y, mask)
                if args.bench_profile and i >= args.bench_warmup:
                    mark_stage("forward_loss")
                scaler.scale(loss / args.accum_steps).backward()
                if args.bench_profile and i >= args.bench_warmup:
                    mark_stage("backward")
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            if args.nan_check == "step" and not torch.isfinite(norm).item():
                raise RuntimeError("non-finite gradient during benchmark")
            if args.bench_profile and i >= args.bench_warmup:
                mark_stage("gradient_clip_check")
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if FP8_CACHED:
                from fp8_linear import refresh_fp8_weights
                refresh_fp8_weights(raw_model(model))
            if args.bench_profile and i >= args.bench_warmup:
                mark_stage("optimizer")
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        tokens = args.bench_steps * args.batch_size * args.block_size * args.accum_steps
        print(f"[bench] {tokens / elapsed:,.0f} tokens/s, {elapsed / args.bench_steps:.3f} s/step, "
              f"peak allocated {torch.cuda.max_memory_allocated(device) / 1e9:.2f} GB, "
              f"peak reserved {torch.cuda.max_memory_reserved(device) / 1e9:.2f} GB")
        if args.bench_profile:
            stage_ms = {}
            for name, start_event, end_event in profile_events:
                stage_ms[name] = stage_ms.get(name, 0.0) + start_event.elapsed_time(end_event)
            report = {name: round(ms / args.bench_steps, 2) for name, ms in stage_ms.items()}
            print("[bench-profile] CUDA stream milliseconds per optimizer step: "
                  + json.dumps(report, sort_keys=True))
        print("[bench] Excludes validation and checkpoint writes. No model was saved.")
    finally:
        if hasattr(src, "close"):
            src.close()


FINAL_775M_DEFAULTS = {
    "preset": "775m",
    "ckpt_dir": "checkpoints/final-775m",
    "tokens": 20e9,
    "block_size": 32768,
    "batch_size": 1,
    "accum_steps": 1,
    "checkpoint": "full",
    "optimizer": "adafactor-sr",
    "weight_dtype": "bf16",
    "loss_backend": "chunked",
    "compile": False,
    "data_seed": 42,
    "eval_batches": 4,
    "eval_every": 1000,
    "sample_tokens": 0,
    "context_curriculum": "512:90,4096:8,32768:2",
    "curriculum_max_batch": 4,
}

DATA_TAGS = ("fineweb2-dutch", "dutch-wikipedia", "fineweb-edu", "cosmopedia-v2", "python-edu")


def select_data_tags(tags, custom_paths):
    """Choose existing data.py sources using desktop checkboxes."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.title("Lyra data sources")
    initial = set(DATA_TAGS if not tags or "default" in tags else tags)
    if tags:
        initial.update(tags)
    if custom_paths:
        initial.add("custom")
    values = {tag: tk.BooleanVar(root, value=tag in initial) for tag in (*DATA_TAGS, "custom")}
    paths = list(custom_paths)
    result = []
    tk.Label(root, text="Select sources to prepare").pack(anchor="w", padx=12, pady=8)
    for tag, value in values.items():
        tk.Checkbutton(root, text=tag, variable=value).pack(anchor="w", padx=12)

    def accept():
        chosen = [tag for tag, value in values.items() if value.get()]
        if not chosen:
            messagebox.showwarning("Data sources", "Select at least one source.", parent=root)
            return
        if "custom" in chosen and not paths:
            folder = filedialog.askdirectory(title="Choose custom text folder", parent=root, mustexist=True)
            if not folder:
                return
            paths.append(folder)
        result.append((chosen, paths if "custom" in chosen else []))
        root.destroy()

    tk.Button(root, text="Prepare selected sources", command=accept).pack(padx=12, pady=8)
    tk.Button(root, text="Cancel", command=root.destroy).pack(padx=12, pady=(0, 8))
    root.mainloop()
    return result[0] if result else None


def prepare_training_data(output, tags, custom_paths, tokens):
    """Run the existing data.py builder with the selected source tags."""
    import subprocess

    if not math.isfinite(tokens) or tokens <= 0:
        raise ValueError("--prepare-tokens must be positive and finite")
    selected = set(tags or ("default",))
    if "default" in selected:
        selected.remove("default")
        selected.update(DATA_TAGS)
    if custom_paths:
        selected.add("custom")
    if "custom" in selected and not custom_paths:
        raise ValueError("the custom tag requires --custom-data")
    for path in custom_paths:
        if not Path(path).exists():
            raise ValueError(f"custom data path does not exist: {path}")
    if not selected or selected - set((*DATA_TAGS, "custom")):
        raise ValueError("select at least one valid data tag")
    meta = Path(output) / "meta.json"
    if meta.exists():
        with meta.open(encoding="utf-8") as handle:
            existing = set(json.load(handle).get("sources", {}))
        if existing != selected or custom_paths:
            raise ValueError("output already contains prepared data. Choose a new --data-dir "
                             "for this source selection, or use the existing folder without preparation options")
        print(f"[data] Reusing prepared data in {output}", flush=True)
        return 0
    command = [sys.executable, str(Path(__file__).resolve().with_name("data.py")),
               "--out", str(output), "--tokens", str(tokens)]
    if selected == {"custom"}:
        command.append("--custom-only")
    else:
        disabled = [tag for tag in DATA_TAGS if tag not in selected]
        if disabled:
            command += ["--disable", *disabled]
    if custom_paths:
        command += ["--custom", *custom_paths]
    return subprocess.run(command).returncode


def choose_data_directory(initial):
    """Open the optional desktop folder picker and return the selected path."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        from pathlib import Path
        root = tk.Tk()
        root.withdraw()
        try:
            return filedialog.askdirectory(
                title="Select prepared Lyra data folder", mustexist=True,
                initialdir=str(Path(initial).resolve()) if Path(initial).is_dir() else str(Path.cwd()),
                parent=root,
            )
        finally:
            root.destroy()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("The folder picker needs Tk. On Kubuntu install python3-tk, "
                           "or use --data-dir directly.") from exc
    except Exception as exc:
        raise RuntimeError("Could not open the folder picker. Use --data-dir directly.") from exc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=("final-775m",), default=None,
                   help="load the 775m, 20B-token, 32K-capable training defaults")
    p.add_argument("--data-dir", default="data/pretrain")
    p.add_argument("--choose-data", action="store_true", help="select the prepared data folder in a desktop dialog")
    p.add_argument("--data-tags", nargs="+", choices=("default", *DATA_TAGS, "custom"),
                   help="select sources for data.py preparation")
    p.add_argument("--custom-data", nargs="+", default=[], help="custom text files or folders for preparation")
    p.add_argument("--choose-sources", action="store_true", help="choose data sources with desktop checkboxes")
    p.add_argument("--prepare-data", action="store_true", help="prepare data before training")
    p.add_argument("--prepare-only", action="store_true", help="prepare data and exit")
    p.add_argument("--prepare-tokens", type=float, default=3e9, help="token budget for data preparation")
    p.add_argument("--all-32k", action="store_true",
                   help="with --profile final-775m, use 32K for every training step")
    p.add_argument("--print-config", action="store_true",
                   help="print the selected options and exit without training")
    p.add_argument("--ckpt-dir", default="checkpoints/pretrain")
    p.add_argument("--preset", choices=list(PRESETS), default="medium")
    p.add_argument("--optimizer", choices=("adamw", "adamw8bit", "paged-adamw8bit",
                                           "adafactor", "adafactor-sr", "muon"),
                   default=None, help="optimizer choice (auto-picked for GPU VRAM by default)")
    p.add_argument("--weight-dtype", choices=("auto", "bf16", "fp32"), default="auto",
                   help="parameter storage dtype (auto uses fp32 when VRAM allows, bf16 on 8GB 775m)")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--local-window", type=int, default=0,
                   help="experimental sliding window size; 0 uses global attention everywhere")
    p.add_argument("--global-every", type=int, default=6,
                   help="make every nth layer global when local attention is enabled")
    p.add_argument("--loss-backend", choices=("chunked", "linear-chunked", "fused-ce", "cce"), default="chunked",
                   help="fused-ce uses in-place Triton CE; linear-chunked uses eager chunks; CCE requires an optional package")
    p.add_argument("--fused-ce", action="store_true",
                   help="shortcut for --loss-backend fused-ce (in-place Triton linear cross-entropy)")
    p.add_argument("--muon-ns-steps", type=int, default=5,
                   help="Newton-Schulz iterations for Muon (default 5; try 4 or 3 to trade tiny cos_sim for speed)")
    p.add_argument("--loss-chunk-tokens", type=int, default=0,
                   help="tokens per linear-chunked loss chunk, or 0 for automatic sizing")
    p.add_argument("--local-backend", choices=("chunked", "flash-attn", "flex"), default="chunked",
                   help="sliding-window implementation; flex compiles PyTorch FlexAttention on CUDA")
    p.add_argument("--vocab-size", type=int, default=16384,
                   help="used only for --bench without prepared data")
    p.add_argument("--position-encoding", choices=("learned", "rope"), default=None,
                   help="override preset positions; RoPE supports contexts beyond 1024")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="EMA of weights (e.g. 0.999); best.pt/final.pt then hold the EMA weights. "
                        "costs one fp32 copy of the params in VRAM; 0 = off")
    p.add_argument("--clip-grad", type=float, default=1.0, help="gradient clipping max-norm")
    p.add_argument("--snapshot-every", type=int, default=5000,
                   help="every N steps keep a rolling copy step_N.pt of last.pt (0 = off)")
    p.add_argument("--keep-snapshots", type=int, default=3,
                   help="how many step_N.pt snapshots to keep (oldest pruned; 0 = snapshots off)")
    p.add_argument("--spike-sigma", type=float, default=5.0,
                   help="flag a loss spike when loss > rolling mean + max(sigma*std, 15%% of mean)")
    p.add_argument("--on-spike", choices=("warn", "stop"), default="warn",
                   help="warn: log only (default). stop: exit WITHOUT saving so last good snapshot stays usable")
    p.add_argument("--overfit-warn", type=int, default=3,
                   help="warn after this many evals in a row without a new best val loss")
    p.add_argument("--patience", type=int, default=0,
                   help="early stop (graceful save) after this many evals without a new best (0 = off)")
    p.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine",
                   help="cosine (default) or wsd = warmup, constant, then linear decay over the last --decay-frac. "
                        "WSD lets you keep training and branch the decay from a step_N.pt snapshot")
    p.add_argument("--decay-frac", type=float, default=0.1, help="fraction of steps spent decaying in --lr-schedule wsd")
    p.add_argument("--zero-init-proj", action="store_true",
                   help="EXPERIMENTAL fresh-run init: zero attn.proj and mlp.w3 so every block starts as identity. "
                        "A/B it with a short run before trusting it")
    p.add_argument("--min-lr-ratio", type=float, default=0.1,
                   help="cosine decays to lr * ratio (default 0.1; try 0.01 for a fresh run)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--tokens", type=float, default=0, help="token budget; overrides --epochs")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=None,
                   help="validation batches per eval; the same fixed windows every time")
    p.add_argument("--fp8", action="store_true",
                   help="EXPERIMENTAL: FP8 matmuls via torchao (Ada/Hopper+, bf16 autocast, use with --compile). "
                        "Needs `pip install torchao`; falls back to bf16 if unavailable. Check speed with --bench")
    p.add_argument("--fp8-cached", action="store_true",
                   help="EXPERIMENTAL: cached-weight FP8 linear (Ada/Hopper+, refreshes FP8 weights once per "
                        "optimizer step; same state_dict keys as BF16, measured fastest with b6x21 + --compile)")
    p.add_argument("--compile-mode", choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead"), default="default",
                   help="torch.compile mode; benchmark it with --bench-current or profile_step.py first")
    p.add_argument("--fuse-mlp", action="store_true",
                   help="EXPERIMENTAL: fuse SwiGLU gate+up into one matmul (faster, new parameter layout). "
                        "Fresh runs only: unfused checkpoints cannot be resumed with it, and vice versa")
    p.add_argument("--mhc-streams", type=int, default=1,
                   help="residual stream count: 1 = standard residual (default), 4 = KromHC hyper-connections")
    p.add_argument("--mhc-checkpoint", action="store_true",
                   help="recompute KromHC / mHC interaction layers during backward to save VRAM")
    p.add_argument("--compact-rank", type=int, default=0,
                   help="CompAct linear activation compression rank (0 = off; e.g. 64/128 for 16K-32K Stage 2)")
    p.add_argument("--compact-refresh", type=int, default=100,
                   help="refresh CompAct random projection matrix P every N optimizer steps (0 = fixed)")
    p.add_argument("--nan-check", choices=("step", "window", "log", "off"), default="step",
                   help="step (default): skip non-finite steps, one host sync per optimizer step. "
                        "window/log: no per-step sync; a device-side counter is checked every log interval. "
                        "off: no check at all. A/B tok/s before trusting window/log/off")
    p.add_argument("--no-dashboard", action="store_true", help="plain log lines instead of the TUI")
    p.add_argument("--save-minutes", type=float, default=15.0,
                   help="periodic crash-safe save interval to last.pt in minutes (0 to disable)")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--checkpoint", choices=list(STRIDES), default=None)
    p.add_argument("--offload-activations", action=argparse.BooleanOptionalAction, default=None,
                   help="offload saved checkpoint activations to pinned CPU RAM (auto-enabled for block_size >= 8192)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="enable torch.compile (auto: on for Linux+Triton, off on Windows/32k)")
    p.add_argument("--sample-prompt", default="The capital of France is")
    p.add_argument("--sample-tokens", type=int, default=None,
                   help="tokens generated at evaluation; set 0 to disable sampling")
    p.add_argument("--resume", action="store_true",
                   help="resume from the newest valid checkpoint (interrupt.pt/last.pt/best.pt)")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-current", action="store_true",
                   help="benchmark only the selected single-GPU configuration without saving")
    p.add_argument("--bench-warmup", type=int, default=3, help="warmup steps for --bench-current")
    p.add_argument("--bench-steps", type=int, default=10, help="timed steps for --bench-current")
    p.add_argument("--bench-profile", action="store_true",
                   help="with --bench-current, report CUDA stream time by training stage")
    p.add_argument("--doctor", action="store_true", help="print hardware & environment diagnostics and exit")
    p.add_argument("--strategy", choices=("ddp", "fsdp"), default="ddp",
                   help="ddp replicates the model; fsdp shards it and offloads params to CPU")
    p.add_argument("--data-seed", type=int, default=None,
                   help="use reproducible step- and rank-based training windows (non-negative seed)")
    p.add_argument("--slab-pool", action=argparse.BooleanOptionalAction, default=None,
                   help="use async sequential slab pooling for HDD/large-file speed (auto: on when --data-seed is unset and in --bench-current)")
    p.add_argument("--context-curriculum", default=None,
                   help="increasing context:weight pairs, e.g. 512:90,4096:8,32768:2")
    p.add_argument("--curriculum-max-batch", type=int, default=None,
                   help="cap sequences per microbatch during a context curriculum")
    # Apply profile defaults before parsing so explicit command-line options win.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--profile", choices=("final-775m",))
    selected, _ = selector.parse_known_args()
    if selected.profile == "final-775m":
        p.set_defaults(**FINAL_775M_DEFAULTS)
    args = p.parse_args()
    if args.all_32k:
        if args.profile != "final-775m":
            p.error("--all-32k requires --profile final-775m")
        args.context_curriculum = None
        args.curriculum_max_batch = None
    if args.choose_data:
        try:
            selected_dir = choose_data_directory(args.data_dir)
        except RuntimeError as exc:
            p.error(str(exc))
        if not selected_dir:
            print("[train] Folder selection cancelled.")
            return
        args.data_dir = selected_dir
    if args.choose_sources:
        try:
            choice = select_data_tags(args.data_tags, args.custom_data)
        except Exception as exc:
            p.error(f"Could not open source selection. Use --data-tags directly. ({exc})")
        if choice is None:
            print("[data] Source selection cancelled.")
            return
        args.data_tags, args.custom_data = choice
    if args.print_config:
        print(json.dumps(vars(args), indent=2))
        return
    if not (args.resume or args.bench or args.bench_current or args.doctor or args.prepare_only):
        if os.path.isdir(args.ckpt_dir) and os.listdir(args.ckpt_dir):
            p.error(
                f"checkpoint directory '{args.ckpt_dir}' is not empty; "
                "refusing to overwrite existing files without --resume. "
                "Add --resume to continue, or choose a new --ckpt-dir."
            )
    if args.prepare_data or args.prepare_only or args.choose_sources or args.data_tags or args.custom_data:
        try:
            code = prepare_training_data(args.data_dir, args.data_tags, args.custom_data, args.prepare_tokens)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        if code:
            raise SystemExit(code)
        if args.prepare_only:
            print(f"[data] Preparation complete: {args.data_dir}")
            return
    if not (args.bench or args.bench_current or args.doctor):
        required = ("meta.json", "train_ids.bin", "val_ids.bin")
        missing = [name for name in required if not os.path.isfile(os.path.join(args.data_dir, name))]
        if missing:
            p.error(f"prepared data missing in {args.data_dir}: {', '.join(missing)}. "
                    "Prepare it with data.py or select its output using --data-dir.")
    try:
        curriculum = parse_curriculum(args.context_curriculum)
    except ValueError as exc:
        p.error(str(exc))
    auto_offload = args.offload_activations is None
    if curriculum:
        if args.bench or args.bench_current or args.tokens <= 0 or args.max_steps > 0:
            p.error("context curriculum requires --tokens and cannot be combined with --bench or --max-steps")
        if args.block_size is not None and args.block_size != curriculum[-1][0]:
            p.error("--block-size must equal the final curriculum context")
        args.block_size = curriculum[-1][0]
        if args.data_seed is None and args.slab_pool is not True:
            args.data_seed = 42
    if args.curriculum_max_batch is not None and (not curriculum or args.curriculum_max_batch < 1):
        p.error("--curriculum-max-batch requires a curriculum and a positive value")
    if args.local_window < 0 or args.global_every < 2:
        p.error("--local-window must be non-negative and --global-every at least 2")
    if args.local_backend != "chunked" and not args.local_window:
        p.error("--local-backend flash-attn or flex requires --local-window")
    if args.local_backend == "flex":
        import importlib.util
        if importlib.util.find_spec("triton") is None:
            p.error("--local-backend flex requires a PyTorch build with Triton")
    if args.loss_backend == "cce" or args.local_backend == "flash-attn":
        import importlib.util
        for enabled, package in ((args.loss_backend == "cce", "cut_cross_entropy"),
                                 (args.local_backend == "flash-attn", "flash_attn")):
            if enabled and importlib.util.find_spec(package) is None:
                p.error(f"{package} is missing; see doctor.py --help for optional setup")
    if args.strategy == "fsdp" and args.loss_backend != "chunked":
        p.error("the current FSDP path requires --loss-backend chunked")
    if args.loss_chunk_tokens < 0:
        p.error("--loss-chunk-tokens must be non-negative")
    if args.bench and args.bench_current:
        p.error("choose either --bench or --bench-current")
    if args.bench_profile and not args.bench_current:
        p.error("--bench-profile requires --bench-current")
    if args.bench_warmup < 1 or args.bench_steps < 1:
        p.error("--bench-warmup and --bench-steps must be positive")
    if args.data_seed is not None and args.data_seed < 0:
        p.error("--data-seed must be non-negative")
    global COMPILE_MODE
    COMPILE_MODE = args.compile_mode
    global FP8_TRAIN, FP8_CACHED
    FP8_TRAIN = args.fp8
    FP8_CACHED = args.fp8_cached

    if args.doctor:
        print_doctor(args.ckpt_dir)
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    fsdp_requested = args.strategy == "fsdp"
    fsdp_enabled = distributed and fsdp_requested
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        p.error("scratch training requires CUDA")
    if distributed:
        if args.bench or args.bench_current:
            p.error("run --bench without torchrun, once per GPU")
        if not torch.distributed.is_nccl_available():
            p.error("multi-GPU training requires a PyTorch build with NCCL support")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    elif fsdp_requested:
        p.error("--strategy fsdp requires torchrun with at least two CUDA processes")
    device = torch.device("cuda", local_rank)

    hw = detect_hardware(device)
    auto_cfg = auto_pretrain_config(
        args.preset, hw["vram_gb"], hw["bf16"], hw["bnb"],
        block_size=args.block_size, fsdp_requested=fsdp_requested,
    )
    if args.optimizer is None:
        args.optimizer = auto_cfg["optimizer"]
    if args.weight_dtype == "auto":
        args.weight_dtype = auto_cfg["weight_dtype"]
    if args.block_size is None:
        args.block_size = auto_cfg["block_size"]
    if args.batch_size is None:
        args.batch_size = auto_cfg["batch_size"]
    if args.accum_steps is None:
        args.accum_steps = auto_cfg["accum_steps"]
    if args.eval_batches is None:
        args.eval_batches = auto_cfg["eval_batches"]
    if args.checkpoint is None:
        args.checkpoint = auto_cfg["checkpoint"]
    if args.offload_activations is None:
        args.offload_activations = auto_cfg["offload_activations"]
    if args.compile is None:
        args.compile = auto_cfg["compile"] and args.local_backend != "flex"
    if args.lr is None:
        args.lr = 3e-4 if args.preset in ("2b", "large", "775m") else 6e-4
    if args.sample_tokens is None:
        args.sample_tokens = auto_cfg["sample_tokens"]

    if fsdp_requested and args.max_steps <= 0 and args.tokens <= 0:
        p.error("--strategy fsdp requires an explicit positive --max-steps or --tokens budget")
    if args.eval_batches < 1:
        p.error("--eval-batches must be at least 1")
    if args.block_size < 1:
        p.error("--block-size must be positive")
    if args.sample_tokens < 0:
        p.error("--sample-tokens cannot be negative")
    if fsdp_requested and args.optimizer != "adamw":
        p.error("FSDP CPU-offload currently supports only --optimizer adamw")

    torch.manual_seed(1337)
    np.random.seed(1337 + rank)
    torch.set_float32_matmul_precision("high")

    amp_dtype = (
        torch.float16 if fsdp_enabled else
        (torch.bfloat16 if hw["bf16"] else torch.float16)
    )
    model_dtype = (
        torch.bfloat16
        if (args.weight_dtype == "bf16" and amp_dtype == torch.bfloat16 and not fsdp_enabled)
        else torch.float32
    )
    compile_enabled = bool(args.compile) and not fsdp_enabled

    meta_path = f"{args.data_dir}/meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        masked = meta.get("masked", True)
        if masked and not os.path.exists(f"{args.data_dir}/train_mask.bin"):
            raise SystemExit("meta says masked but train_mask.bin is missing")
    elif args.bench or args.bench_current:
        meta = {"vocab_size": args.vocab_size, "masked": False, "train_tokens": 1}
        masked = False
    else:
        raise SystemExit(f"missing {meta_path}; run data.py first (or pass --bench to benchmark GPU)")

    preset = dict(PRESETS[args.preset])
    if args.position_encoding is not None:
        preset["position_encoding"] = args.position_encoding
    if args.fused_ce:
        args.loss_backend = "fused-ce"
    if args.muon_ns_steps < 1:
        p.error("--muon-ns-steps must be at least 1")
    if args.nan_check == "window":
        args.nan_check = "log"
    if args.mhc_streams < 1 or (args.mhc_streams & (args.mhc_streams - 1)) != 0:
        p.error("--mhc-streams must be a positive power of 2 (e.g. 1, 2, 4)")
    if args.compact_rank < 0 or args.compact_refresh < 0:
        p.error("--compact-rank and --compact-refresh must be non-negative")
    cfg = GPTConfig(**preset, vocab_size=meta["vocab_size"], block_size=args.block_size,
                    fuse_mlp=args.fuse_mlp, zero_init_proj=args.zero_init_proj,
                    local_window=args.local_window, global_every=args.global_every,
                    loss_backend=args.loss_backend, loss_chunk_tokens=args.loss_chunk_tokens,
                    local_backend=args.local_backend,
                    mhc_streams=args.mhc_streams, mhc_checkpoint=args.mhc_checkpoint,
                    compact_rank=args.compact_rank)
    if args.fuse_mlp:
        print("[train] WARNING: --fuse-mlp is experimental. It changes the parameter layout (w1+w2 -> w12): "
              "checkpoints are NOT interchangeable with unfused ones, and exports/loaders must use the same flag.",
              flush=True)

    if args.bench:
        bench(args, cfg, device, args.data_dir, masked, amp_dtype, model_dtype, compile_enabled)
        return
    if args.bench_current:
        bench_current(args, cfg, device, masked, amp_dtype, model_dtype, compile_enabled)
        return

    if rank == 0:
        print(f"[hw] {hw['gpu_name']} ({hw['vram_gb']:.1f} GB VRAM, {hw['sys_ram_gb']:.0f} GB RAM) · "
              f"weights={str(model_dtype).replace('torch.', '')} amp={str(amp_dtype).replace('torch.', '')} "
              f"opt={args.optimizer} ckpt={args.checkpoint} compile={compile_enabled}")

    fsdp_groups = None
    if fsdp_enabled:
        model = GPT(cfg)
        model.set_checkpoint_stride(STRIDES[args.checkpoint])
        params = model.num_params()
        fsdp_groups = decay_groups(model)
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
    else:
        model = build(
            cfg, device, STRIDES[args.checkpoint], compile_enabled, dtype=model_dtype, amp_dtype=amp_dtype
        )
        params = raw_model(model).num_params()
    if distributed and not fsdp_enabled:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            broadcast_buffers=False,
        )
    tps_step = world_size * args.batch_size * args.accum_steps * args.block_size
    if args.max_steps > 0:
        max_steps = args.max_steps
    elif args.tokens > 0:
        max_steps = max(1, int(args.tokens / tps_step))
    else:
        max_steps = max(1, int(args.epochs * meta["train_tokens"] / tps_step))
    try:
        curriculum_plan = plan_curriculum(curriculum, max_steps)
    except ValueError as exc:
        p.error(str(exc))

    use_slab = (args.slab_pool is True) or (args.slab_pool is None and args.data_seed is None)

    def make_train_source(context):
        batch, accum = microbatch_plan(context, args.block_size, args.batch_size,
                                       args.accum_steps, args.curriculum_max_batch)
        return WindowSource(f"{args.data_dir}/train_ids.bin",
                            f"{args.data_dir}/train_mask.bin" if masked else None,
                            context, batch, device,
                            use_slab_pool=use_slab), batch, accum

    active_context = curriculum_plan[0][0] if curriculum_plan else args.block_size
    train_src, active_batch, active_accum = make_train_source(active_context)
    val_src = WindowSource(f"{args.data_dir}/val_ids.bin",
                           f"{args.data_dir}/val_mask.bin" if masked else None,
                           args.block_size, args.batch_size, device)
    val_starts = val_src.fixed_starts(args.eval_batches, seed=1234)
    if rank == 0:
        print(f"[data] train WindowSource mode={train_src.mode} (slab_pool={use_slab})", flush=True)
    sampling_config = None if (args.data_seed is None or use_slab) else {
        "version": 1, "seed": args.data_seed, "world_size": world_size,
        "batch_size": args.batch_size, "accum_steps": args.accum_steps,
        "block_size": args.block_size, "train_tokens": train_src.n,
    }
    if sampling_config is not None and args.curriculum_max_batch is not None:
        sampling_config["curriculum_max_batch"] = args.curriculum_max_batch

    warmup = min(2000, max_steps // 50)

    if args.weight_dtype == "bf16" and args.optimizer not in ("muon", "adafactor-sr") and args.min_lr_ratio < 0.1 and rank == 0:
        print("[train] WARNING: bf16 weights + this optimizer round updates to nearest: with an LR floor below "
              "10% of peak, late-training updates can vanish. Try --optimizer adafactor-sr or muon (stochastic rounding), "
              "--weight-dtype fp32, or keep --min-lr-ratio >= 0.1.", flush=True)
    opt = make_optimizer(
        model, args.lr, fused=not fsdp_enabled, groups=fsdp_groups,
        optimizer_name=args.optimizer,
    )
    if args.optimizer == "muon":
        for g in opt.param_groups:
            if g.get("muon"):
                g["ns_steps"] = args.muon_ns_steps
    amp = torch.autocast("cuda", dtype=amp_dtype)
    use_cpu_offload = args.offload_activations and not fsdp_enabled
    scaler = (
        ShardedGradScaler(enabled=True)
        if fsdp_enabled else
        torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = f"{args.ckpt_dir}/best.pt"
    last_path = f"{args.ckpt_dir}/last.pt"
    interrupt_path = f"{args.ckpt_dir}/interrupt.pt"
    start, best = 0, float("inf")
    elapsed_offset = 0.0
    ema_init = 0.0
    wema_sd = None
    hist_init = []

    if args.resume:
        resume_path, c = pick_resume_checkpoint(args.ckpt_dir)
        if c is None:
            p.error(f"--resume requested but no valid Aletheia checkpoint exists in {args.ckpt_dir}")
        print(f"[train] resuming from {resume_path}")
        if c.get("sampling_config") != sampling_config:
            raise SystemExit("[train] sampling settings differ from the checkpoint; "
                             "restore the original --data-seed, worker count and batch settings, "
                             "or start a new run")
        if c.get("context_curriculum") != curriculum_plan:
            raise SystemExit("[train] context curriculum or token budget differs from checkpoint")
        sc = c.get("cfg", {})
        if bool(sc.get("fuse_mlp", False)) != bool(cfg.fuse_mlp):
            raise SystemExit(
                f"[train] BLOCKED: cannot resume {resume_path}: it was saved "
                f"{'with' if sc.get('fuse_mlp', False) else 'without'} --fuse-mlp but this run is "
                f"{'with' if cfg.fuse_mlp else 'without'} it (different parameter layout). "
                f"{'Drop --fuse-mlp' if not sc.get('fuse_mlp', False) else 'Add --fuse-mlp'} "
                "to continue this run, or use a new --ckpt-dir to start fresh."
            )
        ckpt_mhc = int(c.get("mhc_streams", sc.get("mhc_streams", 1)))
        if ckpt_mhc != int(cfg.mhc_streams):
            raise SystemExit(
                f"[train] BLOCKED: cannot resume {resume_path}: checkpoint uses "
                f"--mhc-streams {ckpt_mhc} but this run uses --mhc-streams {cfg.mhc_streams}. "
                f"Pass --mhc-streams {ckpt_mhc} to resume safely, or choose a new --ckpt-dir."
            )
        # (fuse_mlp is checked above; the tuple below covers the rest of the architecture)
        old_arch = (sc.get("n_layer"), sc.get("n_embd"), sc.get("n_head"),
                    sc.get("n_kv_head", 0), sc.get("mlp_hidden", 0),
                    sc.get("position_encoding", "learned"),
                    sc.get("rope_theta", 500000.0), sc.get("vocab_size"),
                    sc.get("local_window", 0), sc.get("global_every", 6))
        current_arch = (cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_kv_head,
                        cfg.mlp_hidden, cfg.position_encoding,
                        cfg.rope_theta, cfg.vocab_size, cfg.local_window, cfg.global_every)
        if old_arch != current_arch:
            raise SystemExit(
                f"[train] cannot resume {resume_path}: checkpoint architecture "
                "does not match; use a new --ckpt-dir to start fresh"
            )
        checkpoint_optimizer = c.get("optimizer_name", "adamw")
        if checkpoint_optimizer != args.optimizer:
            raise SystemExit(
                f"[train] cannot resume with optimizer {args.optimizer}: "
                f"checkpoint uses {checkpoint_optimizer}"
            )
        if fsdp_enabled:
            with FullyShardedDataParallel.state_dict_type(
                model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
            ):
                model.load_state_dict(c["model"])
            print("[train] FSDP resume restores weights; AdamW state starts fresh")
        else:
            raw_model(model).load_state_dict(c["model"])
            if "optimizer" in c:
                load_optimizer_state(opt, model, c["optimizer"])
        if "scaler" in c:
            scaler.load_state_dict(c["scaler"])
        restore_rng_state(c.get("rng"))
        train_src.set_slab_state(c.get("slab_state"))
        start, best = int(c["step"]), float(c["best_val"])
        elapsed_offset = float(c.get("elapsed_sec", 0.0))
        ema_init = float(c.get("ema_tps", 0.0))
        wema_sd = c.get("wema")
        hist_init = list(c.get("loss_hist", []))
        print(f"[train] resumed at step {start:,}/{max_steps:,} (best val {best:.4f}, "
              f"prior elapsed {fmt_time(elapsed_offset)})")
        del c
        torch.cuda.empty_cache()
    else:
        print("[train] initializing model from random weights (from scratch)")

    tok = Tokenizer(f"{args.data_dir}/tok.model")
    vtotal = hw["vram_gb"]
    tag = (f"b{args.batch_size}×{args.accum_steps} · ckpt:{args.checkpoint} · "
           f"{args.optimizer} · compile:{compile_enabled}"
           + (f" · wema:{args.ema_decay}" if args.ema_decay > 0 and not fsdp_enabled else "")
           + (" · fused-mlp" if args.fuse_mlp else "")
           + (f" · mhc:{args.mhc_streams}" if args.mhc_streams > 1 else "")
           + (f" · compact:{args.compact_rank}" if args.compact_rank > 0 else ""))
    dash = Dashboard(
        cfg, params, max_steps * tps_step, tag,
        enabled=(rank == 0 and sys.stdout.isatty() and not args.no_dashboard
                 and not os.environ.get("NO_COLOR") and os.environ.get("TERM", "") != "dumb"),
        elapsed_offset=elapsed_offset,
    )
    dash.hist.extend(hist_init)
    step = start
    ema = ema_init

    # --- EMA of weights (tokens/s EMA above is `ema`; this one is `wema`) ---
    wema, ema_params = None, []
    best_use_ema = [True]   # set by each eval: did the EMA weights beat the raw weights?
    snap_bucket = [step // args.snapshot_every if args.snapshot_every > 0 else 0]
    if args.ema_decay > 0 and fsdp_enabled:
        print("[train] --ema-decay is not supported with FSDP; ignoring")
    elif args.ema_decay > 0:
        ema_params = list(raw_model(model).parameters())
        wema = [q.detach().clone().float() for q in ema_params]
        if wema_sd is not None and len(wema_sd) == len(wema) and all(
                a.shape == b.shape for a, b in zip(wema_sd, wema)):
            with torch.no_grad():
                for dst, srcw in zip(wema, wema_sd):
                    dst.copy_(srcw.to(dst.device))
        del wema_sd

    def ema_update():
        d = min(args.ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(
                wema, [q.detach() if q.dtype == torch.float32 else q.detach().float() for q in ema_params],
                1.0 - d)

    @contextmanager
    def use_ema():
        """temporarily swap the EMA weights into the live model (CPU backup, no extra VRAM)"""
        if wema is None:
            yield
            return
        backup = [q.detach().to("cpu", copy=True) for q in ema_params]
        with torch.no_grad():
            for q, e in zip(ema_params, wema):
                q.copy_(e)
        try:
            yield
        finally:
            with torch.no_grad():
                for q, b in zip(ema_params, backup):
                    q.copy_(b)

    stopper = GracefulStop(args.ckpt_dir).install()
    resume_hint_args = ["python", *sys.argv]
    if "--resume" not in resume_hint_args:
        resume_hint_args.append("--resume")
    resume_tip = shlex.join(resume_hint_args)

    def _on_stop_signal(sig):
        prev = signal.getsignal(sig)
        sig_label = "SIGINT" if sig == signal.SIGINT else "SIGTERM"
        def handler(sn, fr):
            msg = f"{sig_label} received — saving after current step. Resume: {resume_tip}"
            if dash.enabled:
                dash.notify(msg)
            elif rank == 0:
                print(f"\n[train] {msg}", flush=True)
            if callable(prev):
                prev(sn, fr)
        signal.signal(sig, handler)
    for _sig in (signal.SIGINT, signal.SIGTERM):
        try:
            _on_stop_signal(_sig)
        except (ValueError, OSError):
            pass

    def maybe_snapshot():
        """rolling history: copy last.pt -> step_N.pt every --snapshot-every steps, prune to --keep-snapshots"""
        if rank != 0 or args.snapshot_every <= 0 or args.keep_snapshots <= 0:
            return
        bucket = step // args.snapshot_every
        if bucket <= snap_bucket[0]:
            return
        import glob
        snap = f"{args.ckpt_dir}/step_{step}.pt"
        try:
            need = os.path.getsize(last_path) * 1.2
            if shutil.disk_usage(args.ckpt_dir).free < need:
                print("[train] WARNING: not enough free disk for a snapshot; skipping", file=sys.stderr, flush=True)
                return
            shutil.copy2(last_path, snap + ".tmp")
            os.replace(snap + ".tmp", snap)
            snap_bucket[0] = bucket
            snaps = sorted(glob.glob(f"{args.ckpt_dir}/step_*.pt"),
                           key=lambda q: int(re.search(r"step_(\d+)\.pt$", q).group(1)))
            for old in snaps[:-args.keep_snapshots]:
                os.remove(old)
        except (OSError, AttributeError) as e:
            print(f"[train] WARNING: snapshot failed ({e!r})", file=sys.stderr, flush=True)

    def save_safe(paths):
        """for periodic/eval saves: log and keep training if the disk hiccups (stop/final saves still raise)"""
        try:
            save(paths)
            if last_path in paths:
                maybe_snapshot()
            return True
        except (OSError, RuntimeError) as e:
            msg = f"[train] WARNING: checkpoint save failed ({e!r}); continuing, will retry next interval"
            print(msg, file=sys.stderr, flush=True)
            if rank == 0 and not dash.enabled:
                print(msg, flush=True)
            return False

    def save(paths):
        if isinstance(paths, str):
            paths = [paths]
        if fsdp_enabled:
            with FullyShardedDataParallel.state_dict_type(
                model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            ):
                model_state = model.state_dict()
        else:
            model_state = raw_model(model).state_dict() if rank == 0 else None
        if rank == 0:
            checkpoint = {
                "model": model_state,
                "scaler": scaler.state_dict(),
                "step": step,
                "best_val": best,
                "elapsed_sec": time.time() - dash.t0,
                "ema_tps": ema,
                "loss_hist": list(dash.hist),
                "rng": capture_rng_state(),
                "cfg": asdict(cfg),
                "mhc_streams": int(cfg.mhc_streams),
                "optimizer_name": args.optimizer,
                "sampling_config": sampling_config,
                "slab_state": train_src.get_slab_state(),
                "context_curriculum": curriculum_plan,
            }
            if not fsdp_enabled:
                checkpoint["optimizer"] = opt.state_dict()
            if wema is not None:
                checkpoint["wema"] = wema
            resume_files = {str(last_path), str(interrupt_path)}
            for path in sorted(paths, key=lambda q: str(q) not in resume_files):  # raw-weight files first
                if wema is not None and best_use_ema[0] and str(path) not in resume_files:
                    with use_ema():  # best.pt / final.pt carry the EMA weights when EMA won the last eval
                        checkpoint["model"] = raw_model(model).state_dict()
                        atomic_torch_save(checkpoint, path)
                    checkpoint["model"] = model_state
                else:
                    atomic_torch_save(checkpoint, path)

    @torch.no_grad()
    def evaluate():
        with use_ema():
            return _evaluate()

    @torch.no_grad()
    def _evaluate():
        inference_model = model if fsdp_enabled else raw_model(model)
        inference_model.eval()
        tot = torch.zeros((), dtype=torch.float64, device=device)
        cnt = torch.zeros((), dtype=torch.float64, device=device)
        for starts in val_starts:
            x, y, m = val_src.batch_at(starts)
            with amp:
                _, loss = inference_model(x, y, m)
            k = m.sum().double() if m is not None else float(y.numel())
            tot += loss.double() * k
            cnt += k
        inference_model.train()
        return (tot / cnt.clamp(min=1)).item()  # single host sync

    @torch.no_grad()
    def sample():
        if args.sample_tokens <= 0:
            return ""
        inference_model = model if fsdp_enabled else raw_model(model)
        inference_model.eval()
        ids = tok.encode(args.sample_prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = []
        with amp:
            for t in generate(
                inference_model, idx, max_new=args.sample_tokens,
                temperature=0.7, top_k=40, repetition_penalty=1.15,
            ):
                if t == tok.eos_token_id:
                    break
                out.append(t)
        inference_model.train()
        return tok.decode(out)

    model.train()
    opt.zero_grad(set_to_none=True)
    running = torch.zeros((), device=device)
    loss_n = 0
    nwin = 0
    vlive = vresv = 0.0
    last_t = time.time()
    last_v = 0.0
    last_save_t = time.time()
    vgb = vpeak = 0.0
    val, shown = None, float("nan")
    skipped_nan = nan_streak = 0
    paused = False
    # --- diagnostics state ---
    gn_sum, gn_post, gn_max, gn_clipped = (torch.zeros((), device=device) for _ in range(4))
    skip_win = 0
    bad_dev = torch.zeros((), device=device)   # --nan-check log: non-finite steps since the last check
    mask_sum, mask_n, mask_pct = torch.zeros((), device=device), 0, None
    loss_win = deque(maxlen=50)
    spike_count = spike_streak = no_improve = 0
    spike_stop = patience_stop = False
    stop_reason = None

    def jlog(rec):
        if rank != 0:
            return
        try:
            with open(f"{args.ckpt_dir}/train_log.jsonl", "a") as lf:
                lf.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    try:
        while step < max_steps:
            if curriculum_plan:
                next_context = context_at_step(curriculum_plan, step)
                if next_context != active_context:
                    train_src.close()
                    del train_src
                    torch.cuda.empty_cache()
                    active_context = next_context
                    train_src, active_batch, active_accum = make_train_source(active_context)
                    if rank == 0:
                        print(f"[train] curriculum context={active_context}, batch={active_batch}, "
                              f"accum={active_accum}", flush=True)
            if rank == 0:
                stopper.check_pause_file()

            step_loss = torch.zeros((), device=device)
            for micro_step in range(active_accum):
                if sampling_config is None:
                    x, y, m = train_src.get_batch()
                else:
                    starts = window_starts(
                        seed=args.data_seed, rank=rank, step=step, micro_step=micro_step,
                        token_count=train_src.n, block_size=active_context,
                        batch_size=active_batch,
                    )
                    x, y, m = train_src.batch_at(starts)
                if m is not None:
                    mask_sum += m.float().mean()
                    mask_n += 1
                sync_context = (
                    model.no_sync()
                    if distributed and micro_step < active_accum - 1
                    else nullcontext()
                )
                with sync_context:
                    offload_ctx = (
                        torch.autograd.graph.save_on_cpu(pin_memory=True)
                        if use_cpu_offload and (not curriculum_plan or not auto_offload
                                                or active_context >= 8192) else nullcontext()
                    )
                    with offload_ctx:
                        with amp:
                            _, loss = model(x, y, m)
                    loss = loss / active_accum
                    scaler.scale(loss).backward()
                step_loss += loss.detach()

            lr = get_lr(step, warmup, max_steps, args.lr, args.lr * args.min_lr_ratio,
                        args.lr_schedule, args.decay_frac)
            for g in opt.param_groups:
                g["lr"] = lr
            scaler.unscale_(opt)
            if fsdp_enabled:
                grad_norm = model.clip_grad_norm_(args.clip_grad)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            if grad_norm is not None:  # device-side only: no extra host sync
                gnv = grad_norm.detach().float()
                gnv = torch.where(torch.isfinite(gnv), gnv, torch.zeros_like(gnv))
                gn_sum += gnv
                gn_post += gnv.clamp(max=args.clip_grad)
                gn_max = torch.maximum(gn_max, gnv)
                gn_clipped += (gnv > args.clip_grad).float()

            check_val = step_loss if grad_norm is None else (step_loss + grad_norm)
            if args.nan_check == "step":
                step_ok = bool(torch.isfinite(check_val).item())   # host sync, but guards every update
            else:
                step_ok = True
                if args.nan_check == "log":
                    bad_dev += (~torch.isfinite(check_val)).float()   # stays on the GPU
            if step_ok:
                nan_streak = 0
                running += step_loss
                loss_n += 1
                scaler.step(opt)
                scaler.update()
                if wema is not None:
                    ema_update()
            else:
                skipped_nan += 1
                skip_win += 1
                nan_streak += 1
                if nan_streak >= 50:
                    raise RuntimeError(f"{nan_streak} consecutive non-finite steps at step {step}: "
                                       "training diverged, aborting (last checkpoint is intact)")
                if rank == 0 and not dash.enabled:
                    print(f"[train] warning: non-finite loss/grad at step {step}; skipping optimizer update (#{skipped_nan})",
                          flush=True)
                scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            nwin += 1
            if FP8_CACHED and not fsdp_enabled:
                from fp8_linear import refresh_fp8_weights
                refresh_fp8_weights(raw_model(model))
            if (
                args.compact_rank > 0
                and args.compact_refresh > 0
                and step % args.compact_refresh == 0
                and not fsdp_enabled
            ):
                raw_model(model).refresh_compact_projections(seed=1337 + step)

            now = time.time()
            need_log = (nwin >= args.log_every) or (step == max_steps)
            need_eval = (args.eval_every > 0 and step % args.eval_every == 0) or (step == max_steps)
            need_periodic_save = (args.save_minutes > 0 and (now - last_save_t) >= args.save_minutes * 60.0)

            if need_log or need_eval:
                if args.nan_check == "log":
                    if distributed:
                        dist.all_reduce(bad_dev, op=dist.ReduceOp.SUM)
                    if bad_dev.item() > 0:
                        raise RuntimeError(
                            f"non-finite loss/grad detected since the previous check (step {step}); with "
                            "--nan-check log the update was applied, so the weights may be corrupted. "
                            "Nothing was saved by this abort: restore from the newest good step_N.pt snapshot "
                            "(or use --nan-check step).")
                dt = now - last_t
                if nwin > 0:
                    ema_inst = nwin * tps_step / max(dt, 1e-6)
                    ema = ema_inst if ema == 0 else 0.9 * ema + 0.1 * ema_inst
                    last_t = now
                    if distributed:
                        dist.all_reduce(running, op=dist.ReduceOp.SUM)
                    if loss_n > 0:
                        shown = (running / (world_size * loss_n)).item()
                    running.zero_()
                    loss_n = 0
                    n_ok = max(1, nwin - skip_win)
                    gstat = None
                    if grad_norm is not None:
                        sg, pg, mg, cg = torch.stack([gn_sum, gn_post, gn_max, gn_clipped]).tolist()
                        gstat = (sg / n_ok, pg / n_ok, mg, 100.0 * cg / n_ok, skip_win, skipped_nan)
                        for t_ in (gn_sum, gn_post, gn_max, gn_clipped):
                            t_.zero_()
                        dash.info["grad"] = gstat
                    if mask_n:
                        mask_pct = 100.0 * float(mask_sum) / mask_n
                        mask_sum.zero_(); mask_n = 0
                    skip_win = 0
                    nwin = 0
                    dash.hist.append(shown)

                    # loss spike detection (finite spikes; non-finite steps are handled above)
                    if math.isfinite(shown):
                        if len(loss_win) >= 20 and step > warmup:
                            mu = sum(loss_win) / len(loss_win)
                            sd = (sum((v_ - mu) ** 2 for v_ in loss_win) / len(loss_win)) ** 0.5
                            thr = mu + max(args.spike_sigma * sd, 0.15 * mu)
                            if shown > thr:
                                spike_count += 1
                                spike_streak += 1
                                jlog({"event": "loss_spike", "step": step, "loss": round(shown, 5),
                                      "mean": round(mu, 5), "threshold": round(thr, 5)})
                                if rank == 0 and not dash.enabled:
                                    print(f"[train] loss spike at step {step}: {shown:.4f} "
                                          f"(rolling mean {mu:.4f}, threshold {thr:.4f})", flush=True)
                                if args.on_spike == "stop":
                                    spike_stop = True
                                    stop_reason = f"loss spike at step {step}"
                                if spike_streak >= 5:   # sustained: treat as a new regime, not a spike
                                    loss_win.append(shown)
                            else:
                                spike_streak = 0
                                loss_win.append(shown)
                        else:
                            loss_win.append(shown)
                    dash.info["health"] = (spike_count, no_improve, args.overfit_warn, mask_pct)

                if now - last_v >= 5.0:
                    free_b, total_b = torch.cuda.mem_get_info(device)
                    vgb = (total_b - free_b) / 1e9
                    vlive = torch.cuda.memory_allocated() / 1e9
                    vresv = torch.cuda.memory_reserved() / 1e9
                    vpeak = torch.cuda.max_memory_allocated() / 1e9
                    last_v = now

                if spike_stop:
                    # Exit immediately without running eval saves so last.pt stays pre-spike
                    break

                if need_eval:
                    val_raw = _evaluate()
                    val_ema = evaluate() if wema is not None else None   # evaluate() = EMA weights swapped in
                    if val_ema is not None:
                        best_use_ema[0] = val_ema <= val_raw
                        val = min(val_raw, val_ema)
                        dash.info["val_raw"], dash.info["val_ema"] = val_raw, val_ema
                    else:
                        val = val_raw
                    save_paths = [last_path]
                    if val < best:
                        best = val
                        no_improve = 0
                        save_paths.append(ckpt_path)
                    else:
                        no_improve += 1
                        if no_improve >= args.overfit_warn:
                            jlog({"event": "val_stalled", "step": step, "val": round(val, 5),
                                  "best": round(best, 5), "evals_without_improvement": no_improve})
                            if rank == 0 and not dash.enabled:
                                print(f"[train] WARNING: no new best val loss for {no_improve} evals "
                                      f"(val {val:.4f}, best {best:.4f}) - possible overfitting/plateau", flush=True)
                        if args.patience > 0 and no_improve >= args.patience:
                            patience_stop = True
                            stop_reason = f"early stop: {no_improve} evals without improvement"
                    dash.info["health"] = (spike_count, no_improve, args.overfit_warn, mask_pct)
                    save_safe(save_paths)
                    last_save_t = time.time()
                    if args.sample_tokens > 0:
                        dash.sample = sample()
                    torch.cuda.empty_cache()

                eta = (max_steps - step) * tps_step / max(ema, 1)
                g_ = dash.info.get("grad")
                jlog({"t": round(time.time(), 1), "step": step, "loss": round(shown, 5),
                      "val": None if val is None else round(val, 5), "best": round(best, 5),
                      "val_raw": dash.info.get("val_raw") if need_eval else None,
                      "val_ema": dash.info.get("val_ema") if need_eval else None,
                      "lr": lr, "tok_s": round(ema), "vram_gb": round(vgb, 2),
                      "grad_pre": g_ and round(g_[0], 4), "grad_post": g_ and round(g_[1], 4),
                      "grad_max": g_ and round(g_[2], 3), "clip_pct": g_ and round(g_[3], 1),
                      "skipped_nonfinite": skipped_nan, "spikes": spike_count,
                      "mask_pct": mask_pct and round(mask_pct, 1)})
                dash.draw(step, max_steps, shown, lr, ema, eta, vgb / max(vtotal, 1e-6), vgb, vpeak,
                          vtotal, val, best, step * tps_step, vlive=vlive, vresv=vresv)
                if rank == 0 and not dash.enabled:
                    val_str = f" val {val:.4f}" if need_eval and val is not None else ""
                    print(f"step {step}/{max_steps} loss {shown:.4f}{val_str} {ema/1000:.1f}k tok/s "
                          f"vram {vgb:.2f}GB", flush=True)
            elif need_periodic_save:
                save_safe([last_path])
                last_save_t = time.time()

            if spike_stop:   # exit WITHOUT saving: keep last.pt / snapshots as the recovery point
                break

            # Check graceful stop AFTER a clean completed optimizer step
            stop_flag = (stopper.requested or patience_stop
                         or (rank == 0 and stopper.check_pause_file()))
            if distributed:
                t_stop = torch.tensor(1 if stop_flag else 0, device=device)
                dist.all_reduce(t_stop, op=dist.ReduceOp.MAX)
                stop_flag = bool(t_stop.item())
            if stop_flag:
                paused = True
                dash.notify("Saving checkpoint (atomic) — don't close the terminal…")
                save([last_path, interrupt_path])
                dash.notify("Saved ✓ — exiting")
                break
    finally:
        dash.close()
        if "train_src" in locals() and train_src is not None:
            train_src.close()
        if "val_src" in locals() and val_src is not None:
            val_src.close()

    if spike_stop:
        if rank == 0:
            import glob
            snaps = sorted(glob.glob(f"{args.ckpt_dir}/step_*.pt"))
            print(f"\n[train] STOPPED on {stop_reason} (--on-spike stop). Nothing was saved after the spike.")
            print("[train] last.pt may already contain post-spike weights if a periodic save ran in between.")
            if snaps:
                print(f"[train] newest snapshot: {snaps[-1]}")
                print(f"[train] to recover: mv {args.ckpt_dir}/last.pt {args.ckpt_dir}/last.bad.pt; "
                      f"cp {snaps[-1]} {args.ckpt_dir}/last.pt; move interrupt.pt aside if present; then --resume")
            else:
                print("[train] no snapshots exist yet (see --snapshot-every / --keep-snapshots).")
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
        return

    if paused:
        if rank == 0:
            print(f"\n[train] paused cleanly at step {step:,}/{max_steps:,} ({stop_reason or stopper.signal_name}).")
            print(f"[train] saved {last_path} & {interrupt_path} (atomic + RNG + optimizer).")
            print("[train] Resume with the original command and launcher, adding --resume:")
            if not distributed:
                resume_args = ["python", *sys.argv]
                if "--resume" not in resume_args:
                    resume_args.append("--resume")
                print("  " + shlex.join(resume_args))
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
        return

    save([last_path, f"{args.ckpt_dir}/final.pt"])
    final_sample = sample() if (args.sample_tokens > 0 and (fsdp_enabled or rank == 0)) else None
    if rank == 0:
        print(f"\n[train] done. steps={step:,} best val={best:.4f} -> {ckpt_path}")
        if final_sample:
            print(f"[sample] {args.sample_prompt}{final_sample}")
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
