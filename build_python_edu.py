import json
import shutil
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

from data import Tokenizer, BinWriter

SOURCE = "Avelina/python-edu-cleaned"
TARGET_TOKENS = 150_000_000
BATCH_SIZE = 256
VAL_EVERY = 200

BASE = Path("data/pretrain-12b")
OUT = Path("data/python-edu-150m")
TMP = Path("data/.python-edu-150m.tmp")

if not BASE.joinpath("tok.model").is_file():
    sys.exit("ERROR: bestaande tokenizer niet gevonden.")

if OUT.exists() or TMP.exists():
    sys.exit(
        f"ERROR: {OUT} of {TMP} bestaat al. "
        "Niets overschreven."
    )

TMP.mkdir(parents=True)

print("Loading existing Lyra tokenizer...")
tok = Tokenizer(BASE / "tok.model")

if tok.vocab_size != 16384:
    sys.exit(f"ERROR: onverwachte vocab_size: {tok.vocab_size}")

print(f"Tokenizer vocabulary: {tok.vocab_size:,}")
print(f"Target: {TARGET_TOKENS:,} tokens")
print(f"Dataset: {SOURCE}")

print("Opening Hugging Face dataset...")
ds = load_dataset(SOURCE, split="train", streaming=True)

train_writer = BinWriter(
    TMP / "train_ids.bin",
    None,
    write_mask=False,
)
val_writer = BinWriter(
    TMP / "val_ids.bin",
    None,
    write_mask=False,
)

writers = {
    "train": train_writer,
    "val": val_writer,
}

docs = 0
train_tokens = 0
val_tokens = 0
valid_files = 0
characters = 0
total_tokens = 0
exhausted = False
pending = []

def process_batch(rows):
    global docs, train_tokens, val_tokens
    global valid_files, characters, total_tokens

    texts = [text for text in rows]
    encoded = tok.encode_batch(texts)

    for arr in encoded:
        if total_tokens >= TARGET_TOKENS:
            break

        arr = np.asarray(arr, dtype=np.int32)

        remaining = TARGET_TOKENS - total_tokens

        if arr.size > remaining:
            arr = arr[:remaining].copy()
            if arr.size:
                arr[-1] = 2  # EOS

        if arr.size == 0:
            continue

        # Zelfde verdeling als data.py:
        # elk 200e document gaat naar validatie.
        split = "val" if (docs + 1) % VAL_EVERY == 0 else "train"

        writers[split].add(arr)

        n = int(arr.size)
        if split == "train":
            train_tokens += n
        else:
            val_tokens += n

        total_tokens += n
        docs += 1

    if docs and docs % 10000 < len(encoded):
        print(
            f"Documents: {docs:,} | "
            f"Tokens: {total_tokens:,}/{TARGET_TOKENS:,} "
            f"({100 * total_tokens / TARGET_TOKENS:.1f}%)",
            flush=True,
        )

try:
    for row in ds:
        if total_tokens >= TARGET_TOKENS:
            break

        code = (row.get("text") or "").strip()

        if len(code) < 200:
            continue

        pending.append(code)
        valid_files += 1
        characters += len(code)

        if len(pending) >= BATCH_SIZE:
            process_batch(pending)
            pending.clear()

    if pending and total_tokens < TARGET_TOKENS:
        process_batch(pending)

    exhausted = total_tokens < TARGET_TOKENS

finally:
    for writer in writers.values():
        writer.close()

if total_tokens == 0:
    sys.exit("ERROR: geen bruikbare tokens gegenereerd.")

# Kopieer exact dezelfde tokenizerbestanden.
shutil.copy2(BASE / "tok.model", TMP / "tok.model")
shutil.copy2(BASE / "tok.vocab", TMP / "tok.vocab")

meta = {
    "vocab_size": tok.vocab_size,
    "train_tokens": train_tokens,
    "val_tokens": val_tokens,
    "phase": "pretrain",
    "masked": False,
    "block_size_hint": 1024,
    "sources": {
        "python-edu": {
            "dataset": SOURCE,
            "docs": docs,
            "valid_files_seen": valid_files,
            "characters": characters,
            "train": train_tokens,
            "val": val_tokens,
            "exhausted": exhausted,
        }
    },
}

with open(TMP / "meta.json", "w") as f:
    json.dump(meta, f, indent=2)

# Controleer geschreven bestanden.
for name, expected in (
    ("train_ids.bin", train_tokens),
    ("val_ids.bin", val_tokens),
):
    path = TMP / name
    actual = path.stat().st_size // 4

    if path.stat().st_size % 4 != 0 or actual != expected:
        sys.exit(f"ERROR: bestandsgrootte klopt niet: {name}")

# Alleen bij succesvolle generatie publiceren.
TMP.rename(OUT)

print("\n===== PYTHON-EDU COMPLETE =====")
print(f"Documents:     {docs:,}")
print(f"Train tokens:  {train_tokens:,}")
print(f"Val tokens:    {val_tokens:,}")
print(f"Total tokens:  {total_tokens:,}")
print(f"Output:        {OUT}")
print(f"Dataset ended: {exhausted}")
