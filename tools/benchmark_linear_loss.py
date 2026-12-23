"""Compare linear cross-entropy implementations on one CUDA GPU."""

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linear_loss import linear_chunked_cross_entropy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--vocab", type=int, default=16384)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--chunks", type=int, nargs="+", default=[1024, 2048, 4096])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if min(args.tokens, args.width, args.vocab, args.warmup, args.steps, *args.chunks) < 1:
        parser.error("all sizes and step counts must be positive")
    if not torch.cuda.is_bf16_supported():
        parser.error("BF16 support is required")
    torch.manual_seed(42)
    hidden = torch.randn(args.tokens, args.width, device="cuda", dtype=torch.bfloat16,
                         requires_grad=True)
    weight = torch.randn(args.vocab, args.width, device="cuda", dtype=torch.bfloat16,
                         requires_grad=True)
    targets = torch.randint(args.vocab, (args.tokens,), device="cuda")
    size = max(2048, (1 << 26) // args.vocab)

    def dense_chunk(h, t):
        return F.cross_entropy(F.linear(h, weight), t, reduction="sum")

    def baseline():
        if args.tokens <= size:
            return dense_chunk(hidden, targets) / args.tokens
        parts = [checkpoint(dense_chunk, hidden[i:i + size], targets[i:i + size],
                            use_reentrant=False) for i in range(0, args.tokens, size)]
        return sum(parts) / args.tokens

    cases = [("chunked", baseline)]
    for chunk in args.chunks:
        cases.append((f"linear-chunked-{chunk}",
                      lambda chunk=chunk: linear_chunked_cross_entropy(
                          hidden, weight, targets, chunk_size=chunk)))
    for name, fn in cases:
        hidden.grad = weight.grad = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for i in range(args.warmup + args.steps):
            if i == args.warmup:
                torch.cuda.synchronize()
                started = time.perf_counter()
            hidden.grad = weight.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn()
            loss.backward()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) / args.steps
        print(f"{name}: {elapsed * 1000:.2f} ms/step, "
              f"peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
              f"loss {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    main()
