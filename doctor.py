"""Check the training environment or prepare a project virtual environment."""

import argparse
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import venv


def setup_environment(path, cuda_index, with_cce, with_flash_attn):
    if (with_cce or with_flash_attn) and platform.system() != "Linux":
        raise SystemExit("Optional CCE and flash-attn setup is supported on Linux only.")
    path = path.resolve()
    python = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        if path.exists() and any(path.iterdir()):
            raise SystemExit(f"Refusing to overwrite a non-venv directory: {path}")
        venv.EnvBuilder(with_pip=True).create(path)
    commands = [
        [str(python), "-m", "pip", "install", "--upgrade", "pip"],
        [str(python), "-m", "pip", "install", "--force-reinstall", "torch", "--index-url",
         f"https://download.pytorch.org/whl/{cuda_index}"],
        [str(python), "-m", "pip", "install", "numpy>=1.26", "sentencepiece>=0.2",
         "datasets>=3", "huggingface_hub>=0.24", "safetensors>=0.4.3", "tqdm>=4.66"],
    ]
    if with_cce:
        commands.append([str(python), "-m", "pip", "install",
                         "cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git"])
    if with_flash_attn:
        commands.append([str(python), "-m", "pip", "install", "packaging", "ninja", "psutil"])
        commands.append([str(python), "-m", "pip", "install", "flash-attn", "--no-build-isolation"])
    for command in commands:
        subprocess.run(command, check=True)
    checks = []
    if with_cce:
        checks += ["--check-extra", "cce"]
    if with_flash_attn:
        checks += ["--check-extra", "flash-attn"]
    return subprocess.run([str(python), str(Path(__file__).resolve()), *checks], check=False).returncode


def attention_probe(torch, device, dtype):
    """Test a real causal forward and backward with only FlashAttention enabled."""
    import torch.nn.functional as F
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        q = torch.randn(1, 4, 128, 64, device=device, dtype=dtype, requires_grad=True)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            F.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
        torch.cuda.synchronize(device)
        return True, "causal forward/backward passed"
    except (ImportError, RuntimeError, NotImplementedError) as exc:
        return False, str(exc).splitlines()[0]


def optional_probe(torch, name):
    """Exercise the optional GPU kernels with a small backward pass."""
    try:
        if name == "cce":
            from cut_cross_entropy import linear_cross_entropy
            h = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            y = torch.randint(0, 256, (128,), device="cuda")
            loss = linear_cross_entropy(h, w, y, filter_eps=None,
                                        filter_e_grad=False, filter_c_grad=False)
            loss.backward()
        else:
            from flash_attn import flash_attn_func
            q = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn_like(k, requires_grad=True)
            flash_attn_func(q, k, v, causal=True, window_size=(31, 0)).sum().backward()
        torch.cuda.synchronize()
        return True, "forward/backward passed"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def diagnose(check_extras=()):
    print(f"System: {platform.platform()}")
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Virtual environment: {sys.prefix != sys.base_prefix}")
    for name in ("numpy", "sentencepiece", "datasets", "huggingface_hub", "safetensors",
                 "tqdm", "bitsandbytes", "cut_cross_entropy", "flash_attn"):
        print(f"{name}: {'installed' if importlib.util.find_spec(name) else 'missing'}")
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                 "--format=csv,noheader"], capture_output=True, text=True)
        print("NVIDIA:", result.stdout.strip() or result.stderr.strip())
    else:
        print("NVIDIA: nvidia-smi not found")
    try:
        import torch
    except ImportError:
        print("PyTorch missing. Use --setup with a CUDA wheel index on a supported system.")
        return 1
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("CUDA unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch build.")
        return 1
    flash_ok = True
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        props = torch.cuda.get_device_properties(device)
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported()
            available = torch.backends.cuda.is_flash_attention_available()
            ok, detail = attention_probe(torch, device, torch.bfloat16 if bf16 else torch.float16)
        print(f"GPU {index}: {props.name}, {props.total_memory / 2**30:.1f} GiB, "
              f"compute {props.major}.{props.minor}, BF16={bf16}")
        print(f"  FlashAttention built={available}, actual probe={ok} ({detail})")
        flash_ok &= ok
    if not flash_ok:
        print("For FlashAttention, prefer Kubuntu/Linux with a compatible CUDA PyTorch wheel.")
        print("Windows builds may lack FlashAttention. See https://pytorch.org/get-started/locally/")
    extras_ok = True
    for name in check_extras:
        ok, detail = optional_probe(torch, name)
        print(f"Optional {name}: {ok} ({detail})")
        extras_ok &= ok
    return 0 if flash_ok and extras_ok else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="create or update a virtual environment")
    parser.add_argument("--venv", type=Path, default=Path(__file__).resolve().parent / ".venv")
    parser.add_argument("--torch-index", choices=("cu126", "cu128", "cu130"), default="cu128",
                        help="CUDA wheel index; choose one compatible with your driver")
    parser.add_argument("--with-cce", action="store_true", help="also install optional Linux CCE")
    parser.add_argument("--with-flash-attn", action="store_true",
                        help="also build optional Linux flash-attn; requires CUDA toolkit and compiler")
    parser.add_argument("--check-extra", action="append", choices=("cce", "flash-attn"), default=[],
                        help="run a small GPU test for an optional package; repeat to check both")
    args = parser.parse_args()
    if args.setup:
        return setup_environment(args.venv, args.torch_index, args.with_cce, args.with_flash_attn)
    if args.with_cce or args.with_flash_attn:
        parser.error("optional installation flags require --setup")
    return diagnose(args.check_extra)


if __name__ == "__main__":
    sys.exit(main())
