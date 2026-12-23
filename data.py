# data.py - stream raw pretraining text into flat token binaries (no chat format, no masking)
"""Phase 1: raw-text pretraining corpus.

Streams Dutch FineWeb-2, Dutch Wikipedia, FineWeb-Edu, Cosmopedia v2,
Python-Edu, optional Vyber07/cyber-security, and optional local custom datasets,
trains a fresh SentencePiece tokenizer, and appends token ids to flat .bin files.
Documents are joined with EOS; every position is a target.

Chat markers and assistant-only masking belong to phase 2 (SFT), not here.
"""
import argparse
import json
import os
import re
import shlex
import signal
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
from datasets import load_dataset
from tqdm import tqdm

from custom_sources import (
    CYBERSECURITY_REPO,
    is_gated_or_auth_error,
    iter_cybersecurity_rows,
    iter_local_pretrain_texts,
)

SPECIAL_TOKENS = {
    "<unk>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<|user|>": 3,
    "<|assistant|>": 4,
}
N_SPECIAL = len(SPECIAL_TOKENS)
SPECIAL_PATTERN = re.compile(r"(<\|user\|>|<\|assistant\|>)")
LENGTH_BUCKETS = (128, 256, 384, 512, 768, 1024)


def length_buckets(block_size):
    """Return bounded, power-of-two-ish batch shapes through the model context."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    buckets = [size for size in LENGTH_BUCKETS if size < block_size]
    width = LENGTH_BUCKETS[-1]
    while width < block_size:
        width = min(width * 2, block_size)
        buckets.append(width)
    if not buckets or buckets[-1] != block_size:
        buckets.append(block_size)
    return tuple(buckets)


# Budgets are in OUR tokenizer's tokens, not the gpt2 counts HF quotes, so the
# final total lands near the target rather than exactly on it.
SOURCES = [
    {"name": "fineweb2-dutch", "repo": "HuggingFaceFW/fineweb-2",
     "config": "nld_Latn", "field": "text", "min_language_score": 0.8,
     "license": "ODC-BY", "budget": 1_350_000_000, "enabled": True},
    {"name": "dutch-wikipedia", "repo": "wikimedia/wikipedia",
     "config": "20231101.nl", "field": "text",
     "license": "CC-BY-SA; review upstream terms", "budget": 600_000_000, "enabled": True},
    {"name": "fineweb-edu", "repo": "HuggingFaceFW/fineweb-edu",
     "config": "sample-10BT", "field": "text", "budget": 600_000_000, "enabled": True},
    {"name": "cosmopedia-v2", "repo": "HuggingFaceTB/smollm-corpus",
     "config": "cosmopedia-v2", "field": "text", "budget": 300_000_000, "enabled": True},
    {"name": "python-edu", "repo": "HuggingFaceTB/smollm-corpus",
     "config": "python-edu", "field": "text", "budget": 150_000_000, "enabled": True},
    {"name": "cybersecurity", "repo": CYBERSECURITY_REPO,
     "config": None, "field": "text", "license": "Apache-2.0 (gated; review upstream)",
     "budget": 150_000_000, "enabled": False},
]

# Stage-2 WSD cooldown mix: higher signal density with much more Python-Edu (20% vs ~1.25% in 12B)
COOLDOWN_SOURCES = [
    {"name": "fineweb2-dutch", "repo": "HuggingFaceFW/fineweb-2",
     "config": "nld_Latn", "field": "text", "min_language_score": 0.85,
     "license": "ODC-BY", "budget": 100_000_000, "enabled": True},
    {"name": "dutch-wikipedia", "repo": "wikimedia/wikipedia",
     "config": "20231101.nl", "field": "text",
     "license": "CC-BY-SA; review upstream terms", "budget": 150_000_000, "enabled": True},
    {"name": "fineweb-edu", "repo": "HuggingFaceFW/fineweb-edu",
     "config": "sample-10BT", "field": "text", "budget": 300_000_000, "enabled": True},
    {"name": "cosmopedia-v2", "repo": "HuggingFaceTB/smollm-corpus",
     "config": "cosmopedia-v2", "field": "text", "budget": 250_000_000, "enabled": True},
    {"name": "python-edu", "repo": "HuggingFaceTB/smollm-corpus",
     "config": "python-edu", "field": "text", "budget": 200_000_000, "enabled": True},
    {"name": "cybersecurity", "repo": CYBERSECURITY_REPO,
     "config": None, "field": "text", "license": "Apache-2.0 (gated; review upstream)",
     "budget": 50_000_000, "enabled": False},
]

MIX_PRESETS = {
    "default": SOURCES,
    "cooldown": COOLDOWN_SOURCES,
}

CHUNK_TOKENS = 4_000_000           # flush every ~4M tokens: 16MB ids buffer, bounded RAM
INTERLEAVE_SLICE_TOKENS = 500_000  # per-source slice before rotating in interleaved mode
TOK_SAMPLE_DOCS = 50_000           # documents held back to train the tokenizer on
TOK_SAMPLE_CHARS = 4_000           # per-doc cap keeps the SP corpus near 200MB
MIN_DOC_CHARS = 200                # web scrapings shorter than this are navigation noise
VAL_EVERY = 200                    # every 200th document goes to validation
MAX_RETRIES = 8


class Tokenizer:
    """Same interface train.py and generate.py expect; ids 0-4 stay reserved."""

    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(model_path))
        self.vocab_size = len(self.sp) + N_SPECIAL

    def encode(self, text):
        ids = []
        for piece in SPECIAL_PATTERN.split(text):
            if not piece:
                continue
            if piece in SPECIAL_TOKENS:
                ids.append(SPECIAL_TOKENS[piece])
            else:
                ids.extend(i + N_SPECIAL for i in self.sp.Encode(piece, out_type=int))
        return ids

    def encode_batch(self, texts, parse_special=False):
        """Multi-threaded batch SentencePiece encoding returning int32 numpy arrays (+ EOS).

        parse_special defaults to False so raw Phase 1 pretraining web text containing
        literal <|user|> or <|assistant|> strings cannot pollute reserved SFT role tokens.
        """
        if not texts:
            return []
        plain_indices = []
        plain_texts = []
        results = [None] * len(texts)
        for idx, t in enumerate(texts):
            if parse_special and ("<|user|>" in t or "<|assistant|>" in t):
                arr = np.asarray(self.encode(t) + [self.eos_token_id], dtype=np.int32)
                results[idx] = arr
            else:
                plain_indices.append(idx)
                plain_texts.append(t)
        if plain_texts:
            try:
                encoded = self.sp.Encode(
                    plain_texts, out_type=int, num_threads=os.cpu_count() or 4
                )
            except TypeError:
                encoded = self.sp.Encode(plain_texts, out_type=int)
            eos = self.eos_token_id
            for idx, piece in zip(plain_indices, encoded):
                arr = np.empty(len(piece) + 1, dtype=np.int32)
                if piece:
                    arr[:-1] = np.asarray(piece, dtype=np.int32) + N_SPECIAL
                arr[-1] = eos
                results[idx] = arr
        return results

    def decode(self, ids):
        return self.sp.Decode([i - N_SPECIAL for i in ids if i >= N_SPECIAL])

    @property
    def eos_token_id(self):
        return SPECIAL_TOKENS["<eos>"]

    @property
    def user_token_id(self):
        return SPECIAL_TOKENS["<|user|>"]

    @property
    def assistant_token_id(self):
        return SPECIAL_TOKENS["<|assistant|>"]


class BinWriter:
    """Append-only int32 writer with bounded buffers and crash-consistent resume."""

    def __init__(self, ids_path, mask_path, start_tokens=0, write_mask=True):
        self.ids_path = Path(ids_path)
        self.mask_path = Path(mask_path) if mask_path else None
        self.write_mask = write_mask and mask_path is not None
        self.n = start_tokens
        # A crash between the two flush writes can leave extra bytes; the state
        # file's token count is the truth, so cut back to it before appending.
        for p in filter(None, (self.ids_path, self.mask_path if self.write_mask else None)):
            if p.exists():
                with open(p, "r+b") as f:
                    f.truncate(start_tokens * 4)
        self.f_ids = open(self.ids_path, "ab")
        self.f_mask = open(self.mask_path, "ab") if self.write_mask else None
        self.buf = []
        self.buf_len = 0
        self._ones = np.ones(CHUNK_TOKENS + 8192, dtype=np.int32) if self.write_mask else None

    def add(self, ids):
        arr = ids if isinstance(ids, np.ndarray) else np.asarray(ids, dtype=np.int32)
        if arr.size == 0:
            return
        self.buf.append(arr)
        self.buf_len += int(arr.size)
        if self.buf_len >= CHUNK_TOKENS:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        arr = self.buf[0] if len(self.buf) == 1 else np.concatenate(self.buf)
        arr.tofile(self.f_ids)
        if self.f_mask is not None:
            # Pretraining trains on every position, so the mask is all ones.
            if arr.size > self._ones.size:
                self._ones = np.ones(arr.size + 8192, dtype=np.int32)
            self._ones[:arr.size].tofile(self.f_mask)
        self.f_ids.flush()
        if self.f_mask is not None:
            self.f_mask.flush()
        self.n += int(arr.size)
        self.buf.clear()
        self.buf_len = 0

    def close(self):
        self.flush()
        self.f_ids.close()
        if self.f_mask is not None:
            self.f_mask.close()


def open_stream(src, skip, custom_paths=None):
    if src["name"] == "custom":
        def _custom_iter():
            idx = 0
            while True:
                yielded = False
                for text in iter_local_pretrain_texts(custom_paths or []):
                    yielded = True
                    if idx >= skip:
                        yield {"text": text}
                    idx += 1
                if not yielded or not src.get("repeat", False):
                    break
        return _custom_iter()

    if src["name"] == "cybersecurity":
        def _cyber_iter():
            for idx, row in enumerate(iter_cybersecurity_rows(mode="pretrain")):
                if idx >= skip:
                    yield row
        return _cyber_iter()

    ds = load_dataset(src["repo"], name=src["config"], split="train", streaming=True)
    if skip:
        ds = ds.skip(skip)
    return iter(ds)


def source_text(row, src):
    text = (row.get(src["field"]) or "").strip()
    if len(text) < MIN_DOC_CHARS:
        return ""
    # Skip boilerplate / whitespace-padded scrapings with very low alpha-num density
    if len("".join(text.split())) < MIN_DOC_CHARS // 2:
        return ""
    min_score = src.get("min_language_score")
    if min_score is not None:
        try:
            score = float(row.get("language_score", 0.0))
        except (TypeError, ValueError):
            return ""
        if score < min_score:
            return ""
    return text


def train_tokenizer(corpus_path, out_dir, vocab_size):
    prefix = str(Path(out_dir) / "tok")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=prefix,
        vocab_size=vocab_size - N_SPECIAL,
        model_type="bpe",
        character_coverage=0.9995,
        byte_fallback=True,          # never emit unk for stray bytes in web text
        split_digits=True,           # keep numbers/ports/versions crisp across NL/EN/code
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4,
        max_sentencepiece_length=16,
    )
    return prefix + ".model"


def load_state(path):
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def save_state(path, state):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def resolve_sources(args):
    """Build active pretraining source list with scaled token budgets."""
    mix_name = getattr(args, "mix", "default")
    base_sources = MIX_PRESETS.get(mix_name, SOURCES)
    active = []
    if not args.custom_only:
        for s in base_sources:
            on = s.get("enabled", True)
            if s["name"] in args.enable:
                on = True
            if s["name"] in args.disable:
                on = False
            if on:
                active.append(dict(s))

    hf_budget = sum(s["budget"] for s in active)
    custom_budget = 0
    if args.custom:
        custom_budget = int(args.custom_tokens) if args.custom_tokens > 0 else int(args.tokens)
        if not args.custom_only and args.custom_tokens <= 0:
            # Default 20% slice for custom data when mixed with HF sources unless overridden
            custom_budget = max(1, int(args.tokens * 0.20))

    remaining_for_hf = max(0, int(args.tokens) - custom_budget) if (args.custom and not args.custom_only) else int(args.tokens)
    sources = []
    if hf_budget > 0 and remaining_for_hf > 0:
        scale = remaining_for_hf / hf_budget
        for s in active:
            s["budget"] = max(1, int(s["budget"] * scale))
            sources.append(s)

    if args.custom:
        sources.append({
            "name": "custom",
            "repo": ", ".join(args.custom),
            "config": "local",
            "field": "text",
            "license": "local/custom",
            "budget": max(1, custom_budget),
            "repeat": args.custom_repeat,
        })

    if not sources:
        raise SystemExit("no pretraining sources active; enable at least one source or pass --custom")
    return sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--tokens", type=float, default=3e9, help="total token budget")
    ap.add_argument("--mix", choices=tuple(MIX_PRESETS), default="default",
                    help="source weight preset: 'default' (Stage 1) or 'cooldown' (Stage 2 WSD high-quality + 20%% Python-Edu)")
    ap.add_argument("--custom", nargs="*", default=[],
                    help="local custom dataset file(s) or dir(s) (.txt/.md/.jsonl/.json/.parquet)")
    ap.add_argument("--custom-tokens", type=float, default=0,
                    help="token budget for --custom data (0 = auto 20%% when mixed, 100%% with --custom-only)")
    ap.add_argument("--custom-repeat", action="store_true",
                    help="loop --custom data if smaller than its token budget")
    ap.add_argument("--custom-only", action="store_true",
                    help="use only --custom local dataset(s) and skip HF sources")
    ap.add_argument("--enable", nargs="*", default=[],
                    help="enable optional sources (e.g. cybersecurity)")
    ap.add_argument("--disable", nargs="*", default=[],
                    help="disable default sources by name")
    ap.add_argument("--interleave", action=argparse.BooleanOptionalAction, default=True,
                    help="interleave active sources in balanced slices (default: on)")
    ap.add_argument("--write-mask", action="store_true",
                    help="write all-ones mask files (off by default; saves 50%% disk space)")
    ap.add_argument("--no-mask", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress")
    ap.add_argument("--force", action="store_true", help="allow overwriting existing binaries")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "pretrain_state.json"
    tok_path = out / "tok.model"
    corpus_path = out / "tok_corpus.txt"

    sources = resolve_sources(args)

    state = None if args.fresh else load_state(state_path)
    if state is None:
        if not args.force and (out / "train_ids.bin").exists():
            raise SystemExit(
                f"{out}/train_ids.bin already exists. "
                "Back it up, then rerun with --force, or pick a different --out.")
        state = {
            "vocab_size": args.vocab_size,
            "tokenizer_ready": False,
            "write_mask": bool(args.write_mask and not args.no_mask),
            "sources": {s["name"]: {"docs": 0, "train": 0, "val": 0, "exhausted": False} for s in sources},
            "budgets": {s["name"]: int(s["budget"]) for s in sources},
        }
    elif state["vocab_size"] != args.vocab_size:
        raise SystemExit("saved progress used a different --vocab-size; use --fresh to restart")
    elif set(state["sources"]) != {s["name"] for s in sources}:
        raise SystemExit(
            "saved progress uses a different data-source mix; choose a new --out "
            "directory or back up the old files before using --fresh"
        )
    for st in state["sources"].values():
        st.setdefault("exhausted", False)
    saved_budgets = state.get("budgets")
    if saved_budgets:
        for s in sources:
            if s["name"] in saved_budgets:
                s["budget"] = max(1, int(saved_budgets[s["name"]]))
    else:
        state["budgets"] = {s["name"]: int(s["budget"]) for s in sources}

    stop_requested = False

    def _on_signal(sig, frm):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    print("=" * 72)
    print("ALETHEIA PRETRAIN DATA")
    print("=" * 72)
    for s in sources:
        print(f"  {s['name']:<16} {s['budget']/1e9:>5.2f}B  {s['repo']} [{s.get('config') or 'default'}]")
    print(f"  target total     {args.tokens/1e9:>5.2f}B tokens   vocab {args.vocab_size}   mix {args.mix}")
    print(f"  interleave       {args.interleave}")
    print(f"  output           {out.resolve()}")
    print("=" * 72)

    writers = {
        "train": BinWriter(out / "train_ids.bin", out / "train_mask.bin",
                           sum(v["train"] for v in state["sources"].values()),
                           state["write_mask"]),
        "val": BinWriter(out / "val_ids.bin", out / "val_mask.bin",
                         sum(v["val"] for v in state["sources"].values()),
                         state["write_mask"]),
    }

    tok = None
    buffered = []
    if state["tokenizer_ready"]:
        tok = Tokenizer(tok_path)
        print(f"[tok] reusing {tok_path} (vocab {tok.vocab_size})")
    else:
        print(f"[tok] buffering up to {TOK_SAMPLE_DOCS:,} documents to train the tokenizer...")
        total_budget = sum(s["budget"] for s in sources)
        with open(corpus_path, "w", encoding="utf-8") as cf:
            for src in sources:
                want = max(500, int(TOK_SAMPLE_DOCS * (src["budget"] / max(total_budget, 1))))
                got = 0
                scanned = 0
                try:
                    for row in open_stream(src, 0, custom_paths=args.custom):
                        if stop_requested:
                            break
                        scanned += 1
                        text = source_text(row, src)
                        if not text:
                            continue
                        cf.write(text[:TOK_SAMPLE_CHARS].replace("\n", " ") + "\n")
                        buffered.append((src["name"], text))
                        got += 1
                        if got >= want:
                            break
                except Exception as exc:
                    if src["name"] == "cybersecurity" and is_gated_or_auth_error(exc):
                        print(f"[cybersecurity] gated dataset requires HF login & terms acceptance: "
                              f"https://huggingface.co/datasets/{CYBERSECURITY_REPO}")
                        state["sources"][src["name"]]["exhausted"] = True
                    else:
                        raise
                state["sources"][src["name"]]["docs"] += scanned - got
        if stop_requested:
            for w in writers.values():
                w.close()
            raise SystemExit("\n[data] stopped during tokenizer sampling before training tokenizer.")
        if not buffered:
            raise SystemExit("[tok] no documents found across active sources to train tokenizer")
        print(f"[tok] training SentencePiece on {len(buffered):,} documents...")
        model_file = train_tokenizer(corpus_path, out, args.vocab_size)
        tok = Tokenizer(model_file)
        corpus_path.unlink(missing_ok=True)
        print(f"[tok] done: vocab {tok.vocab_size}")

    def consume_batch(name, items):
        """Encode and write a batch of (skipped_before, text) items while keeping exact doc counts."""
        if not items:
            return 0
        st = state["sources"][name]
        arrays = tok.encode_batch([t for _, t in items])
        added = 0
        for (skipped_before, _), arr in zip(items, arrays):
            st["docs"] += skipped_before
            split = "val" if st["docs"] % VAL_EVERY == 0 else "train"
            writers[split].add(arr)
            n_tok = int(arr.size)
            st["docs"] += 1
            st[split] += n_tok
            added += n_tok
        return added

    # Documents buffered for tokenizer training are real data: tokenize them
    # first so they are not downloaded twice or silently dropped.
    for i in range(0, len(buffered), 256):
        chunk = buffered[i:i + 256]
        by_name = {}
        for name, text in chunk:
            by_name.setdefault(name, []).append((0, text))
        for name, items in by_name.items():
            consume_batch(name, items)
    buffered.clear()
    for w in writers.values():
        w.flush()
    state["tokenizer_ready"] = True
    save_state(state_path, state)

    t0 = time.time()
    base_total = sum(w.n for w in writers.values())

    def written():
        return sum(w.n + w.buf_len for w in writers.values())

    saved_at = written()
    pbar = tqdm(total=int(args.tokens), initial=base_total, unit="tok", unit_scale=True,
                desc="tokenizing", smoothing=0.05)

    ENCODE_BATCH = 256
    streams = {}
    try:
        while not stop_requested:
            progressed_any = False
            for src in sources:
                if stop_requested:
                    break
                name = src["name"]
                st = state["sources"][name]
                target = src["budget"]
                done_src = st["train"] + st["val"]
                if st.get("exhausted") or done_src >= target:
                    continue

                slice_limit = (done_src + INTERLEAVE_SLICE_TOKENS) if args.interleave else target
                slice_limit = min(slice_limit, target)
                retries = 0

                while (st["train"] + st["val"]) < slice_limit and not stop_requested:
                    pending = []
                    skipped_acc = 0
                    try:
                        if name not in streams:
                            streams[name] = open_stream(src, st["docs"], custom_paths=args.custom)
                        it = streams[name]
                        exhausted = True

                        def flush_pending():
                            nonlocal skipped_acc, progressed_any, saved_at
                            if pending:
                                delta = consume_batch(name, pending)
                                pending.clear()
                                if delta:
                                    pbar.update(delta)
                                    progressed_any = True
                            if skipped_acc:
                                st["docs"] += skipped_acc
                                skipped_acc = 0
                            if written() - saved_at >= CHUNK_TOKENS:
                                for w in writers.values():
                                    w.flush()
                                save_state(state_path, state)
                                saved_at = written()

                        for row in it:
                            if stop_requested:
                                exhausted = False
                                break
                            text = source_text(row, src)
                            if text:
                                pending.append((skipped_acc, text))
                                skipped_acc = 0
                                if len(pending) >= ENCODE_BATCH:
                                    flush_pending()
                                    if (st["train"] + st["val"]) >= slice_limit:
                                        exhausted = False
                                        break
                            else:
                                skipped_acc += 1
                        flush_pending()
                        if exhausted:
                            st["exhausted"] = True
                            streams.pop(name, None)
                            done_now = st["train"] + st["val"]
                            shortfall = max(0, target - done_now)
                            pbar.write(f"[{name}] {done_now/1e9:.3f}B tokens "
                                       f"from {st['docs']:,} documents (stream complete)")
                            if shortfall > 0 and not args.custom_only:
                                eligible = [
                                    other for other in sources
                                    if not state["sources"][other["name"]].get("exhausted")
                                    and other["name"] != "custom"
                                ]
                                total_elig = sum(other["budget"] for other in eligible)
                                if total_elig > 0:
                                    for other in eligible:
                                        other["budget"] += int(shortfall * (other["budget"] / total_elig))
                                    state["budgets"] = {s["name"]: int(s["budget"]) for s in sources}
                                    save_state(state_path, state)
                        elif (st["train"] + st["val"]) >= target:
                            streams.pop(name, None)
                            pbar.write(f"[{name}] {(st['train']+st['val'])/1e9:.3f}B tokens "
                                       f"from {st['docs']:,} documents")
                        break
                    except KeyboardInterrupt:
                        stop_requested = True
                        break
                    except Exception as exc:
                        streams.pop(name, None)
                        if name == "cybersecurity" and is_gated_or_auth_error(exc):
                            pbar.write(
                                f"[{name}] gated dataset skipped (accept terms at "
                                f"https://huggingface.co/datasets/{CYBERSECURITY_REPO} "
                                "and run 'huggingface-cli login' or set HF_TOKEN)"
                            )
                            st["exhausted"] = True
                            break
                        retries += 1
                        if retries > MAX_RETRIES:
                            raise SystemExit(
                                f"[{name}] giving up after {retries} retries: {exc}\n"
                                "Progress is saved; rerun to continue."
                            )
                        for w in writers.values():
                            w.flush()
                        save_state(state_path, state)
                        saved_at = written()
                        wait = min(60, 2 ** retries)
                        pbar.write(f"[{name}] stream error ({type(exc).__name__}), "
                                   f"retry {retries}/{MAX_RETRIES} in {wait}s")
                        time.sleep(wait)

            if not progressed_any:
                break
    except KeyboardInterrupt:
        stop_requested = True
    finally:
        pbar.close()
        for w in writers.values():
            w.close()
        save_state(state_path, state)

    train_tokens = writers["train"].n
    val_tokens = writers["val"].n
    meta = {
        "vocab_size": tok.vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "phase": "pretrain",
        "masked": False,
        "block_size_hint": 1024,
        "sources": {
            s["name"]: {
                **state["sources"][s["name"]],
                **({"license": s["license"]} if s.get("license") else {}),
                **({"min_language_score": s["min_language_score"]}
                   if "min_language_score" in s else {}),
            } for s in sources
        },
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    print("PRETRAIN DATA PAUSED (rerun same command to continue)" if stop_requested else "PRETRAIN DATA READY")
    print("=" * 72)
    print(f"  train tokens   {train_tokens:,}")
    print(f"  val tokens     {val_tokens:,}")
    print(f"  vocab          {tok.vocab_size}")
    print(f"  elapsed        {elapsed/3600:.2f} h")
    ids_gb = (train_tokens + val_tokens) * 4 / 1e9
    print(f"  disk           {ids_gb:.1f} GB ids" +
          (f" + {ids_gb:.1f} GB mask" if state["write_mask"] else " (no mask files)"))
    if not stop_requested:
        print("\nNext: pretrain from scratch (or --resume to continue an existing run):")
        print(f"  python train.py --preset 775m --data-dir {shlex.quote(str(out))}")
    print("=" * 72)


if __name__ == "__main__":
    main()
