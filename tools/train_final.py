"""Print or launch a quality-first Lyra 775m training run."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def training_command(args):
    command = [
        sys.executable, str(ROOT / "train.py"), "--preset", "775m",
        "--data-dir", str(args.data_dir), "--ckpt-dir", str(args.ckpt_dir),
        "--tokens", str(args.tokens), "--block-size", "32768",
        "--batch-size", "1", "--accum-steps", "1",
        "--checkpoint", "full", "--optimizer", "adafactor-sr",
        "--weight-dtype", "bf16", "--loss-backend", "chunked",
        "--no-compile", "--data-seed", "42", "--eval-batches", "4",
        "--eval-every", "1000", "--sample-tokens", "0", "--no-dashboard",
    ]
    if not args.all_32k:
        command += ["--context-curriculum", "512:90,4096:8,32768:2",
                    "--curriculum-max-batch", "4"]
    if args.resume:
        command.append("--resume")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/pretrain"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/final-775m"))
    parser.add_argument("--tokens", type=float, default=20e9)
    parser.add_argument("--all-32k", action="store_true", help="train every step at 32K")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run", action="store_true", help="start training after the environment check")
    args = parser.parse_args()
    import math
    if not math.isfinite(args.tokens) or args.tokens < 32768:
        parser.error("--tokens must be finite and at least 32768")
    args.data_dir = args.data_dir.resolve()
    args.ckpt_dir = args.ckpt_dir.resolve()
    command = training_command(args)
    print(shlex.join(command), flush=True)
    if not args.run:
        print("Dry run. Add --run to start training.")
        return 0
    if not all((args.data_dir / name).is_file()
               for name in ("meta.json", "train_ids.bin", "val_ids.bin")):
        parser.error("prepared pretraining data is missing")
    if args.ckpt_dir.exists() and any(args.ckpt_dir.iterdir()) and not args.resume:
        parser.error("checkpoint directory is not empty; choose a new directory or use --resume")
    check = subprocess.run([sys.executable, str(ROOT / "doctor.py")], cwd=ROOT)
    if check.returncode:
        print("Environment check failed. Fix the reported issue before training.", file=sys.stderr)
        return check.returncode
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
