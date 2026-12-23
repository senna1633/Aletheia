"""Shared hardware detection, 8GB+ VRAM auto-tuning, atomic checkpointing, and graceful pause/resume."""
import importlib.util
import os
import random
import shutil
import signal
import sys
from pathlib import Path

import numpy as np
import torch


def get_system_ram_gb():
    """Return total host RAM in GB without requiring third-party packages."""
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb / (1024 * 1024)
        elif sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / 1e9
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (pages * page_size) / 1e9
    except Exception:
        pass
    return 0.0


def has_bitsandbytes():
    return importlib.util.find_spec("bitsandbytes") is not None


def detect_hardware(device=None):
    """Inspect CUDA GPU, VRAM, precision capabilities, host RAM, and optional acceleration."""
    has_cuda = torch.cuda.is_available()
    vram_gb = 0.0
    gpu_name = "CPU"
    bf16 = False
    cc = (0, 0)
    if has_cuda:
        idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / 1e9
        gpu_name = props.name
        bf16 = bool(torch.cuda.is_bf16_supported())
        cc = (props.major, props.minor)
    return {
        "cuda": has_cuda,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16": bf16,
        "cc": cc,
        "bnb": has_bitsandbytes(),
        "sys_ram_gb": get_system_ram_gb(),
        "triton": importlib.util.find_spec("triton") is not None,
    }


def auto_pretrain_config(preset, vram_gb, bf16_supported, bnb_available,
                         block_size=None, fsdp_requested=False):
    """Choose fast, VRAM-safe defaults for any 8GB+ GPU (and larger cards)."""
    large_requested = preset in ("large", "775m")
    huge_requested = preset == "2b"

    if fsdp_requested:
        bs_ctx = block_size if block_size is not None else 256
        return {
            "optimizer": "adamw",
            "weight_dtype": "fp32",
            "block_size": bs_ctx,
            "batch_size": 1,
            "accum_steps": 1,
            "checkpoint": "full",
            "offload_activations": False,
            "eval_batches": 1,
            "sample_tokens": 0,
            "compile": False,
        }

    # Pick default context window by VRAM and preset
    if block_size is None:
        if large_requested:
            block_size = 512 if vram_gb < 11.5 else 1024
        elif huge_requested:
            block_size = 512
        else:
            block_size = 1024

    long_ctx = block_size >= 8192
    med_ctx = block_size >= 4096

    # Weight storage dtype: FP32 master weights avoid BF16 ULP underflow late in decay
    # whenever VRAM comfortably allows it; 8GB cards need pure BF16 weights for 775m+.
    if not bf16_supported:
        weight_dtype = "fp32"  # FP16 AMP always keeps FP32 master weights
    elif huge_requested:
        weight_dtype = "bf16"
    elif large_requested:
        weight_dtype = "bf16" if (vram_gb < 15.0 or long_ctx) else "fp32"
    else:
        # <= 350M models: FP32 master weights fit in 8GB alongside 8-bit/Adafactor/AdamW
        weight_dtype = "bf16" if long_ctx else "fp32"

    # Optimizer choice: prefer AdamW / 8-bit AdamW whenever it fits comfortably
    if huge_requested:
        optimizer = "adafactor"
    elif large_requested:
        if vram_gb >= 20.0 and not long_ctx:
            optimizer = "adamw"
        elif vram_gb >= 11.5 and bnb_available and not long_ctx:
            optimizer = "adamw8bit"
        else:
            optimizer = "adafactor"
    elif preset in ("medium", "350m", "287m"):
        if vram_gb >= 11.5 or not bnb_available:
            optimizer = "adamw" if vram_gb >= 11.5 else "adafactor"
        else:
            optimizer = "adamw8bit"
    else:
        optimizer = "adamw"

    # Checkpointing stride
    if long_ctx or huge_requested:
        checkpoint = "full"
    elif med_ctx:
        checkpoint = "full" if vram_gb < 20.0 else "selective"
    elif large_requested:
        if vram_gb >= 20.0:
            checkpoint = "none"
        elif vram_gb >= 11.5:
            checkpoint = "selective"
        else:
            checkpoint = "full"
    elif preset in ("medium", "350m", "287m"):
        checkpoint = "none" if vram_gb >= 15.0 else "selective"
    else:
        checkpoint = "none"

    # Micro-batch and gradient accumulation targeting ~8k-32k tokens/step
    if long_ctx or med_ctx:
        batch_size = 1
        accum_steps = 1 if long_ctx else 4
    elif large_requested:
        if vram_gb >= 20.0:
            batch_size, accum_steps = 8, 2
        elif vram_gb >= 11.5:
            batch_size, accum_steps = 4, 4
        else:
            batch_size, accum_steps = 8, 2  # validated 4,572 tok/s @ 3.61 GB on 4060 Ti 8GB
    elif preset in ("medium", "350m", "287m"):
        if vram_gb >= 15.0:
            batch_size, accum_steps = 8, 4
        else:
            batch_size, accum_steps = 4, 8
    else:
        batch_size, accum_steps = 8, 4

    offload_activations = long_ctx and (vram_gb < 22.0 or block_size >= 16384)
    eval_batches = 1 if long_ctx else (6 if large_requested else 8)
    sample_tokens = 0 if (large_requested or huge_requested) and vram_gb < 11.5 else 120
    compile_on = (sys.platform != "win32") and not long_ctx

    return {
        "optimizer": optimizer,
        "weight_dtype": weight_dtype,
        "block_size": block_size,
        "batch_size": batch_size,
        "accum_steps": accum_steps,
        "checkpoint": checkpoint,
        "offload_activations": offload_activations,
        "eval_batches": eval_batches,
        "sample_tokens": sample_tokens,
        "compile": compile_on,
    }


def auto_sft_config(params, vram_gb, bf16_supported, bnb_available, fsdp_enabled=False):
    """Choose fast, VRAM-safe SFT defaults for any 8GB+ GPU."""
    large_model = params >= 700_000_000
    if fsdp_enabled:
        return {
            "optimizer": "adamw",
            "weight_dtype": "fp32",
            "micro_tokens": 256,
            "accum_steps": 1,
            "checkpoint": "full",
            "probe_tokens": 0,
            "compile": False,
        }

    if not bf16_supported:
        weight_dtype = "fp32"
    elif large_model and vram_gb < 15.0:
        weight_dtype = "bf16"
    else:
        weight_dtype = "fp32"

    if large_model:
        if vram_gb >= 20.0:
            optimizer, micro_tokens, accum_steps, checkpoint = "adamw", 4096, 2, "selective"
        elif vram_gb >= 11.5:
            optimizer = "adamw8bit" if bnb_available else "adafactor"
            micro_tokens, accum_steps, checkpoint = 2048, 4, "selective"
        else:
            optimizer = "adamw8bit" if bnb_available else "adafactor"
            micro_tokens, accum_steps, checkpoint = 1024, 8, "full"
    else:
        if vram_gb >= 15.0:
            optimizer, micro_tokens, accum_steps, checkpoint = "adamw", 4096, 2, "none"
        elif vram_gb >= 11.5:
            optimizer, micro_tokens, accum_steps, checkpoint = "adamw", 2048, 4, "selective"
        else:
            optimizer = "adamw8bit" if bnb_available else "adamw"
            micro_tokens, accum_steps, checkpoint = 2048, 4, "selective"

    probe_tokens = 0 if (large_model and vram_gb < 10.0) else 110
    compile_on = (sys.platform != "win32") and not (large_model and vram_gb < 10.0)
    return {
        "optimizer": optimizer,
        "weight_dtype": weight_dtype,
        "micro_tokens": micro_tokens,
        "accum_steps": accum_steps,
        "checkpoint": checkpoint,
        "probe_tokens": probe_tokens,
        "compile": compile_on,
    }


def atomic_torch_save(obj, path):
    """Write checkpoint atomically via a temporary file + os.replace to prevent corruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def pick_resume_checkpoint(ckpt_dir):
    """Return (path, payload) for the newest valid checkpoint in ckpt_dir, or (None, None)."""
    d = Path(ckpt_dir)
    candidates = []
    # Check interrupt.pt, last.pt, best.pt and pick highest step; break ties in favor of interrupt/last
    order = {"interrupt.pt": 2, "last.pt": 1, "best.pt": 0}
    for name, priority in order.items():
        p = d / name
        if not p.exists():
            continue
        try:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "model" not in payload or "step" not in payload:
                continue
            candidates.append((int(payload["step"]), priority, str(p), payload))
        except Exception as exc:
            print(f"[resume] ignoring unreadable checkpoint {p}: {exc}")
    if not candidates:
        return None, None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, best_path, best_payload = candidates[0]
    return best_path, best_payload


def capture_rng_state(py_rng=None):
    """Snapshot Python, NumPy, PyTorch CPU, and CUDA RNG states for exact resume."""
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": py_rng.getstate() if py_rng is not None else random.getstate(),
    }
    if torch.cuda.is_available():
        try:
            state["cuda"] = torch.cuda.get_rng_state()
        except Exception:
            pass
    return state


def restore_rng_state(state, py_rng=None):
    """Restore RNG states saved by capture_rng_state."""
    if not state:
        return
    try:
        if "torch" in state:
            t_state = state["torch"]
            if not isinstance(t_state, torch.ByteTensor):
                t_state = t_state.to(dtype=torch.uint8, device="cpu")
            torch.set_rng_state(t_state)
    except Exception as exc:
        print(f"[resume] warning: could not restore torch RNG state: {exc}")
    try:
        if "cuda" in state and torch.cuda.is_available():
            c_state = state["cuda"]
            if not isinstance(c_state, torch.ByteTensor):
                c_state = c_state.to(dtype=torch.uint8, device="cpu")
            torch.cuda.set_rng_state(c_state)
    except Exception as exc:
        print(f"[resume] warning: could not restore CUDA RNG state: {exc}")
    try:
        if "numpy" in state:
            np.random.set_state(state["numpy"])
    except Exception as exc:
        print(f"[resume] warning: could not restore NumPy RNG state: {exc}")
    try:
        if "python" in state:
            if py_rng is not None:
                py_rng.setstate(state["python"])
            else:
                random.setstate(state["python"])
    except Exception as exc:
        print(f"[resume] warning: could not restore Python RNG state: {exc}")


class GracefulStop:
    """Deferred SIGINT/SIGTERM + PAUSE-file handler so checkpoints never save mid-step."""

    def __init__(self, ckpt_dir=None):
        self.requested = False
        self.signal_name = None
        self._hits = 0
        self.pause_files = (
            [Path(ckpt_dir) / "PAUSE", Path(ckpt_dir) / "STOP"]
            if ckpt_dir is not None else []
        )

    def install(self):
        signal.signal(signal.SIGINT, self._handle)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, self._handle)
        return self

    def _handle(self, sig, _frm):
        self._hits += 1
        self.requested = True
        try:
            self.signal_name = signal.Signals(sig).name
        except Exception:
            self.signal_name = str(sig)
        if self._hits >= 2:
            raise KeyboardInterrupt("Force abort on second interrupt signal")

    def check_pause_file(self):
        for p in self.pause_files:
            if p.exists():
                self.requested = True
                self.signal_name = f"file:{p.name}"
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
                return True
        return False


def print_doctor(ckpt_dir="."):
    """Print environment & hardware readiness diagnostics."""
    hw = detect_hardware()
    disk_path = Path(ckpt_dir).resolve()
    while not disk_path.exists() and disk_path != disk_path.parent:
        disk_path = disk_path.parent
    disk = shutil.disk_usage(disk_path)
    hf_tok = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    hf_cache_tok = (Path.home() / ".cache" / "huggingface" / "token").exists()
    print("=" * 68)
    print("ALETHEIA ENVIRONMENT DOCTOR")
    print("=" * 68)
    print(f"  Python       {sys.version.split()[0]} ({sys.platform})")
    print(f"  PyTorch      {torch.__version__}")
    print(f"  CUDA         {hw['cuda']}  ({hw['gpu_name']}, {hw['vram_gb']:.2f} GB VRAM, cc {hw['cc'][0]}.{hw['cc'][1]})")
    print(f"  BF16         {hw['bf16']}")
    print(f"  System RAM   {hw['sys_ram_gb']:.1f} GB")
    print(f"  Free Disk    {disk.free / 1e9:.1f} GB")
    print(f"  bitsandbytes {hw['bnb']}")
    print(f"  Triton       {hw['triton']} (torch.compile)")
    print(f"  HF Auth      {hf_tok or hf_cache_tok} (needed only for gated datasets like Vyber07/cyber-security)")
    if hw["cuda"] and hw["vram_gb"] >= 7.5:
        rec = auto_pretrain_config("775m", hw["vram_gb"], hw["bf16"], hw["bnb"])
        print("-" * 68)
        print(f"  Recommended 775m pretrain config for this GPU:")
        print(f"    --block-size {rec['block_size']} --batch-size {rec['batch_size']} "
              f"--accum-steps {rec['accum_steps']} --checkpoint {rec['checkpoint']} "
              f"--optimizer {rec['optimizer']} --weight-dtype {rec['weight_dtype']}"
              + ("" if rec["compile"] else " --no-compile"))
    print("=" * 68)
