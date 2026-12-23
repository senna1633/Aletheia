#!/usr/bin/env python3
"""data_check.py - quick diagnostics for the pretraining corpus (int32 train_ids.bin / val_ids.bin).

    python data_check.py --data-dir data/pretrain --eos-id 2 --block-size 1024

Reports: token counts, loss-mask coverage, document-length distribution (needs --eos-id),
repeated-text estimate inside train, and train/val overlap.

Repeats are estimated with content-defined sampling of 32-token grams (about 1 in 32 grams is kept,
chosen by its hash, so the same text is sampled wherever it appears). For big corpora it scans evenly
spaced segments (--max-tokens), so duplicates that live outside the scanned part are not seen:
treat the numbers as estimates (a lower bound for repeats, and for train/val overlap).
"""
import argparse
import os
import time

import numpy as np

NGRAM = 32
SAMPLE_MASK = np.uint64(31)  # keep ~1/32 of grams
_rng = np.random.RandomState(12345)
KEYS = (_rng.randint(1, 2**62, size=NGRAM, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1))


def segments(n, max_tokens, nseg=10):
    if n <= max_tokens:
        return [(0, n)]
    seg = int(max_tokens // nseg)
    return [(int(i * (n - seg) / max(1, nseg - 1)), int(i * (n - seg) / max(1, nseg - 1)) + seg) for i in range(nseg)]


def sampled_hashes(arr, segs, chunk=1 << 22):
    out = []
    for a, b in segs:
        pos = a
        while pos < b:
            end = min(b, pos + chunk + NGRAM - 1)
            x = np.asarray(arr[pos:end]).astype(np.uint64)
            L = len(x) - NGRAM + 1
            if L <= 0:
                break
            h = np.zeros(L, dtype=np.uint64)
            for j in range(NGRAM):
                h += x[j:j + L] * KEYS[j]
            h ^= h >> np.uint64(29)
            h *= np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(32)
            out.append(h[((h >> np.uint64(7)) & SAMPLE_MASK) == 0])
            pos += chunk
    return np.concatenate(out) if out else np.zeros(0, dtype=np.uint64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--max-tokens", type=float, default=5e8, help="tokens to scan for repeat estimates")
    ap.add_argument("--eos-id", type=int, default=None, help="end-of-document token id (enables length stats)")
    ap.add_argument("--block-size", type=int, default=1024)
    a = ap.parse_args()
    d = a.data_dir
    t0 = time.time()

    paths = {k: f"{d}/{k}_ids.bin" for k in ("train", "val")}
    for k, p in paths.items():
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    tr = np.memmap(paths["train"], dtype=np.int32, mode="r")
    va = np.memmap(paths["val"], dtype=np.int32, mode="r")
    print(f"train: {len(tr):,} tokens ({len(tr) * 4 / 1e9:.2f} GB)   val: {len(va):,} tokens")
    print(f"val share: {100 * len(va) / max(1, len(tr) + len(va)):.2f}%")

    tsegs, vsegs = segments(len(tr), int(a.max_tokens)), segments(len(va), int(a.max_tokens))
    scanned = sum(b - x for x, b in tsegs)
    print(f"scanning {scanned:,} train tokens ({100 * scanned / max(1, len(tr)):.0f}% of train)")

    # loss-mask coverage
    mp = f"{d}/train_mask.bin"
    if os.path.exists(mp):
        mk = np.memmap(mp, dtype=np.int32, mode="r")
        n = c = 0
        for x, b in tsegs:
            seg = np.asarray(mk[x:b])
            n += len(seg); c += int((seg != 0).sum())
        print(f"loss-mask coverage: {100 * c / max(1, n):.1f}% of tokens are trained on "
              f"({100 - 100 * c / max(1, n):.1f}% masked/padding)")
    else:
        print("loss-mask: none (all tokens trained on)")

    # document lengths
    if a.eos_id is not None:
        lens = []
        for x, b in tsegs[:3]:
            seg = np.asarray(tr[x:b])
            e = np.flatnonzero(seg == a.eos_id)
            if len(e) > 1:
                lens.append(np.diff(e))
        if lens:
            L = np.concatenate(lens)
            q = np.percentile(L, [1, 10, 50, 90, 99])
            print(f"documents (sampled {len(L):,}): len min {L.min()} | p1 {q[0]:.0f} | p10 {q[1]:.0f} | "
                  f"median {q[2]:.0f} | p90 {q[3]:.0f} | p99 {q[4]:.0f} | max {L.max()}")
            print(f"  shorter than block ({a.block_size}): {100 * (L < a.block_size).mean():.1f}% of docs, "
                  f"{100 * L[L < a.block_size].sum() / L.sum():.1f}% of tokens")
        else:
            print("documents: no eos tokens found with that --eos-id")
    else:
        print("documents: pass --eos-id for length stats")

    # repeats + overlap
    print("hashing grams ...")
    th = sampled_hashes(tr, tsegs)
    vh = sampled_hashes(va, vsegs)
    u, cnt = np.unique(th, return_counts=True)
    rep = 1 - len(u) / max(1, len(th))
    print(f"repeated text inside train (sampled {len(th):,} grams): {100 * rep:.2f}% of {NGRAM}-grams are repeats; "
          f"max copies of one gram: {int(cnt.max()) if len(cnt) else 0}")
    if len(vh):
        ov = np.isin(vh, u).mean()
        print(f"train/val overlap (sampled {len(vh):,} val grams): {100 * ov:.2f}% also appear in the scanned train data")
        if ov > 0.01:
            print("  !! val is contaminated by train text: val loss will look better than it should")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()