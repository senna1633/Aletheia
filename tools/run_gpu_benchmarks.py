"""Run bounded, sequential single-GPU Aletheia benchmarks on Linux."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import subprocess
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
METRICS = re.compile(
    r"\[bench\] ([\d,]+) tokens/s, ([\d.]+) s/step, "
    r"peak allocated ([\d.]+) GB, peak reserved ([\d.]+) GB"
)


def benchmark_cases(include_long=False, include_compile=False, optional=False):
    cases = [
        ("512-full", 512, 8, 2, "full", []),
        ("512-selective", 512, 4, 4, "selective", []),
        ("512-none", 512, 2, 8, "none", []),
        ("2048-full", 2048, 1, 4, "full", []),
        ("4096-full", 4096, 1, 2, "full", []),
        ("4096-hybrid", 4096, 1, 2, "full", ["--local-window", "1024", "--global-every", "6"]),
    ]
    if include_long:
        for context in (8192, 16384, 32768):
            for label, extra in (("global", []), ("hybrid", ["--local-window", "1024", "--global-every", "6"])):
                cases.append((f"{context}-{label}", context, 1, 1, "full", extra))
    if include_compile:
        cases.append(("512-selective-compile", 512, 4, 4, "selective", ["--compile"]))
    if optional:
        cases.append(("4096-hybrid-fused", 4096, 1, 2, "full",
                      ["--local-window", "1024", "--global-every", "6",
                       "--local-backend", "flash-attn", "--loss-backend", "cce"]))
        if include_long:
            cases.append(("32768-hybrid-fused", 32768, 1, 1, "full",
                          ["--local-window", "1024", "--global-every", "6",
                           "--local-backend", "flash-attn", "--loss-backend", "cce"]))
    return cases


def tuning_cases(context, tokens_per_step):
    """Compare microbatch and checkpoint choices at a fixed token batch."""
    if context < 1 or tokens_per_step < context or tokens_per_step % context:
        raise ValueError("tokens per step must be a positive multiple of context")
    total_batch = tokens_per_step // context
    return [
        (f"ctx{context}-b{batch}-{checkpoint}", context, batch, total_batch // batch, checkpoint, [])
        for batch in (1, 2, 4, 8, 16) if total_batch % batch == 0
        for checkpoint in ("none", "selective", "full")
    ]


def recommend_case(groups, rounds, max_reserved_gb=None):
    eligible = [
        (name, group) for name, group in groups.items()
        if group["successful_runs"] == rounds
        and (max_reserved_gb is None or group["max_reserved_gb"] <= max_reserved_gb)
    ]
    return max(eligible, key=lambda item: item[1]["median_tokens_per_second"])[0] if eligible else None


def training_flags(case_name, cases, preset, optimizer, loss_backend, loss_chunk_tokens):
    for name, context, batch, accum, checkpoint, extra in cases:
        if name == case_name:
            return ["--preset", preset, "--block-size", str(context), "--batch-size", str(batch),
                    "--accum-steps", str(accum), "--checkpoint", checkpoint, "--optimizer", optimizer,
                    "--weight-dtype", "bf16", "--no-compile", "--loss-backend", loss_backend,
                    "--loss-chunk-tokens", str(loss_chunk_tokens), *extra]
    return None


def parse_metrics(log):
    match = METRICS.search(log)
    if not match:
        return None
    rate, seconds, allocated, reserved = match.groups()
    return {"tokens_per_second": int(rate.replace(",", "")), "seconds_per_step": float(seconds),
            "peak_allocated_gb": float(allocated), "peak_reserved_gb": float(reserved)}


def parse_profile(log):
    match = re.search(r"^\[bench-profile\] CUDA stream milliseconds per optimizer step: (.+)$",
                      log, re.MULTILINE)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def summarize(results):
    groups = {}
    for row in results:
        group = groups.setdefault(row["case"], {"rates": [], "reserved": [], "statuses": {}})
        status = row["status"]
        group["statuses"][status] = group["statuses"].get(status, 0) + 1
        if status == "ok" and row["metrics"]:
            group["rates"].append(row["metrics"]["tokens_per_second"])
            group["reserved"].append(row["metrics"]["peak_reserved_gb"])
    return {name: {"successful_runs": len(group["rates"]), "statuses": group["statuses"],
                   "median_tokens_per_second": statistics.median(group["rates"]) if group["rates"] else None,
                   "max_reserved_gb": max(group["reserved"]) if group["reserved"] else None}
            for name, group in groups.items()}


def run_bounded(command, log_path, deadline, max_seconds):
    """Terminate the entire Linux process group at the per-run or suite deadline."""
    remaining = min(max_seconds, deadline - time.monotonic() - 6)
    if remaining <= 0:
        return "budget_exhausted", None
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        def stop_group():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            # Also stop compiler children if the parent exited first.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        try:
            code = process.wait(timeout=remaining)
            return ("ok" if code == 0 else "error"), code
        except subprocess.TimeoutExpired:
            stop_group()
            return "timeout", process.returncode
        except KeyboardInterrupt:
            stop_group()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/pretrain")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "benchmark-results" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--hours", type=float, default=9.5, help="maximum suite wall time")
    parser.add_argument("--per-run-minutes", type=float, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--quick", action="store_true",
                        help="compare three short configurations at 2048 tokens per optimizer step")
    parser.add_argument("--tune-context", type=int,
                        help="search microbatches and checkpoint modes at this fixed context")
    parser.add_argument("--tokens-per-step", type=int, default=8192,
                        help="effective tokens per optimizer step for --tune-context")
    parser.add_argument("--max-reserved-gb", type=float,
                        help="exclude tuning candidates above this reserved GPU memory in GB")
    parser.add_argument("--preset", default="775m",
                        choices=("baby", "small", "medium", "350m", "large", "775m", "2b"))
    parser.add_argument("--optimizer", default="adafactor",
                        choices=("adafactor", "adafactor-sr", "adamw", "adamw8bit",
                                 "paged-adamw8bit", "muon"))
    parser.add_argument("--loss-backend", choices=("chunked", "linear-chunked", "cce"), default="chunked")
    parser.add_argument("--loss-chunk-tokens", type=int, default=0)
    parser.add_argument("--local-window", type=int, default=0,
                        help="local attention window for tuning, or 0 for global attention")
    parser.add_argument("--global-every", type=int, default=6)
    parser.add_argument("--local-backend", choices=("chunked", "flash-attn", "flex"), default="chunked")
    parser.add_argument("--profile", action="store_true", help="record CUDA stage timings per case")
    parser.add_argument("--include-long", action="store_true", help="also test 8k, 16k and 32k")
    parser.add_argument("--include-compile", action="store_true")
    parser.add_argument("--with-optional-kernels", action="store_true", help="also test flash-attn and CCE")
    parser.add_argument("--allow-math-attention", action="store_true",
                        help="allow long tests even when the PyTorch FlashAttention probe fails")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic data instead of a prepared corpus")
    args = parser.parse_args()
    if (args.quick or args.tune_context is not None) and (
        args.include_long or args.include_compile or args.with_optional_kernels
        or (args.quick and args.tune_context is not None)
    ):
        parser.error("quick, tuning and extended case options must be used separately")
    if args.max_reserved_gb is not None and (
        args.tune_context is None or not math.isfinite(args.max_reserved_gb) or args.max_reserved_gb <= 0
    ):
        parser.error("--max-reserved-gb requires tuning and a positive limit")
    if args.loss_chunk_tokens < 0:
        parser.error("--loss-chunk-tokens must be non-negative")
    if args.local_window < 0 or args.global_every < 2:
        parser.error("--local-window must be non-negative and --global-every at least 2")
    if args.local_backend != "chunked" and not args.local_window:
        parser.error("a local attention backend requires --local-window")
    if args.local_window and args.tune_context is None:
        parser.error("custom local attention options require --tune-context")
    if args.local_backend == "flex" and args.tune_context % 128:
        parser.error("flex tuning requires a context divisible by 128")
    if args.tune_context is not None:
        try:
            tune_cases = tuning_cases(args.tune_context, args.tokens_per_step)
        except ValueError as exc:
            parser.error(str(exc))
    if os.name != "posix" or platform.system() != "Linux":
        parser.error("this bounded runner requires Linux; use train.py --bench-current on other systems")
    if not all(math.isfinite(x) and x > 0 for x in
               (args.hours, args.per_run_minutes, args.rounds, args.warmup, args.steps)):
        parser.error("time limits, rounds, warmup and steps must be positive")
    data = args.data_dir.resolve()
    if not args.synthetic and not all((data / name).is_file() for name in ("meta.json", "train_ids.bin")):
        parser.error("prepared data is missing; provide --data-dir or explicitly use --synthetic")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be empty or new")
    output.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        data = output / "synthetic-data-not-present"
    deadline = time.monotonic() + args.hours * 3600
    doctor = [sys.executable, "doctor.py"]
    if args.loss_backend == "cce":
        doctor += ["--check-extra", "cce"]
    if args.local_backend == "flash-attn":
        doctor += ["--check-extra", "flash-attn"]
    if args.with_optional_kernels:
        doctor += ["--check-extra", "cce", "--check-extra", "flash-attn"]
    status, code = run_bounded(doctor, output / "doctor.log", deadline,
                               900 if args.with_optional_kernels else 180)
    if status != "ok" and not (status == "error" and code == 2 and args.allow_math_attention
                               and not args.with_optional_kernels and args.loss_backend != "cce"
                               and args.local_backend != "flash-attn"):
        print(f"Doctor failed ({status}, exit {code}); inspect {output / 'doctor.log'}", flush=True)
        return 2
    if status != "ok" and args.include_long and not args.allow_math_attention:
        return 2
    if args.tune_context is not None:
        cases = tune_cases
        if args.local_window:
            extra = ["--local-window", str(args.local_window), "--global-every", str(args.global_every),
                     "--local-backend", args.local_backend]
            cases = [(*case[:5], extra) for case in cases]
    elif args.quick:
        cases = [("512-b2", 512, 2, 2, "none", []),
                 ("512-b4", 512, 4, 1, "none", []),
                 ("2048-b1", 2048, 1, 1, "full", [])]
    else:
        cases = benchmark_cases(args.include_long, args.include_compile, args.with_optional_kernels)
    results = []
    summary = output / "summary.json"
    try:
        for round_number in range(1, args.rounds + 1):
            for name, context, batch, accum, checkpoint, extra in cases:
                command = [sys.executable, "train.py", "--preset", args.preset, "--data-dir", str(data),
                           "--block-size", str(context), "--batch-size", str(batch),
                           "--accum-steps", str(accum), "--checkpoint", checkpoint,
                           "--optimizer", args.optimizer, "--weight-dtype", "bf16", "--no-compile",
                           "--loss-backend", args.loss_backend, "--loss-chunk-tokens", str(args.loss_chunk_tokens),
                           "--bench-current", "--bench-warmup", str(args.warmup),
                           "--bench-steps", str(args.steps),
                           *(["--bench-profile"] if args.profile else []), *extra]
                log = output / f"r{round_number}-{name}.log"
                print(f"Running {log.name}", flush=True)
                status, code = run_bounded(command, log, deadline, args.per_run_minutes * 60)
                contents = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
                metrics = parse_metrics(contents)
                if status == "ok" and metrics is None:
                    status = "missing_metrics"
                results.append({"case": name, "round": round_number, "status": status,
                                "exit_code": code, "command": command, "metrics": metrics,
                                "profile_ms": parse_profile(contents) if args.profile else None})
                temp = output / "summary.json.tmp"
                groups = summarize(results)
                recommendation = (recommend_case(groups, args.rounds, args.max_reserved_gb)
                                  if args.tune_context is not None else None)
                flags = training_flags(recommendation, cases, args.preset, args.optimizer,
                                       args.loss_backend, args.loss_chunk_tokens)
                temp.write_text(json.dumps({"platform": platform.platform(), "hours_limit": args.hours,
                                            "by_case": groups, "recommended_case": recommendation,
                                            "recommended_training_flags": flags,
                                            "results": results}, indent=2),
                                encoding="utf-8")
                temp.replace(summary)
                print(f"  {status}: {metrics or 'see log'}", flush=True)
                if status == "budget_exhausted" or time.monotonic() >= deadline - 6:
                    print(f"Time budget reached. Results: {summary}")
                    return 0
    except KeyboardInterrupt:
        print(f"Stopped. Completed results: {summary}", flush=True)
        return 130
    print(f"Finished. Results: {summary}")
    if args.tune_context is not None:
        print(f"Recommended case: {recommendation or 'none completed all rounds within the memory limit'}")
        if flags:
            print("Training options: " + shlex.join(flags))
    return 0


if __name__ == "__main__":
    sys.exit(main())
