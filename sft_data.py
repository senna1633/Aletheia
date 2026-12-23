# sft_data.py - build the Aletheia SFT corpus: normalize, filter, mask, index
"""SFT-1 - SECOND VOICE corpus builder.

Reads the custom Aletheia persona set, optional local custom datasets, public
instruction sources, and optional Vyber07/cyber-security, normalizes every schema
into role turns, formats them with Aletheia's reserved chat markers, and writes
assistant-only loss masks.

Sequence layout per example:
    [3] user_tokens [4] assistant_tokens [2] ...repeat for multi-turn
Role markers carry mask 0 (the harness supplies them at inference). Assistant
content and its terminating EOS carry mask 1, which is what teaches the model
to answer and then stop instead of drifting into more document text.

The tokenizer is COPIED from pretraining, never retrained: new piece ids would
invalidate every pretrained embedding row.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from custom_sources import (
    CYBERSECURITY_REPO,
    is_gated_or_auth_error,
    iter_cybersecurity_rows,
    iter_local_sft_rows,
)
from data import Tokenizer, SPECIAL_TOKENS, length_buckets

USER_ID = SPECIAL_TOKENS["<|user|>"]
ASST_ID = SPECIAL_TOKENS["<|assistant|>"]
EOS_ID = SPECIAL_TOKENS["<eos>"]

# Every source Aletheia can pull from. `cap` bounds examples taken, `weight` repeats
# them in the mix. enabled=False means schema or quality is unverified, or the
# source needs a deliberate task-specific evaluation; pass --enable to override.
SOURCES = [
    dict(name="aletheia", local=True, schema="messages", cap=100_000, weight=4,
         enabled=True, system="drop",
         note="Custom persona/identity set. Heavily identity-weighted, so it anchors "
              "self-knowledge but teaches few general tasks. Upweighted for that reason."),
    dict(name="dutch-alpaca", repo="BramVanroy/alpaca-cleaned-dutch",
         config=None, split="train_sft", schema="messages", cap=46_163, weight=3,
         enabled=True, system="drop", license="CC-BY-NC-4.0",
         note="Dutch translations of Alpaca instructions; useful Dutch SFT coverage, "
              "but translated/synthetic and non-commercial."),
    dict(name="hermes-tool-calls", repo="NousResearch/hermes-function-calling-v1",
         config="func_calling_singleturn", split="train", schema="messages",
         cap=3_000, weight=1, enabled=True, system="fold", system_chars=4096,
         license="Apache-2.0",
         note="English synthetic function-call examples. Teaches call formatting, "
              "not which Aletheia tools are actually available."),
    dict(name="tulu3", repo="allenai/tulu-3-sft-mixture", config=None, split="train",
         schema="messages", cap=30_000, weight=1, enabled=True, system="fold",
         note="Best general instruction source here. Multi-turn messages. Long entries "
              "are dropped by the token filter, which biases toward short tasks."),
    dict(name="dailydialog", repo="ConvLab/dailydialog", config=None, split="train",
         schema="dailydialog", cap=9_000, weight=1, enabled=True, system="drop",
         note="Human-written everyday dialogue. This is what teaches natural greeting "
              "and small-talk register, which web text does not contain."),
    dict(name="sciq", repo="allenai/sciq", config=None, split="train",
         schema="sciq", cap=9_000, weight=1, enabled=True, system="drop",
         note="Science QA with support paragraphs. Converted from multiple-choice to "
              "open answer; distractors are discarded."),
    dict(name="gsm8k", repo="openai/gsm8k", config="main", split="train",
         schema="gsm8k", cap=7_473, weight=2, enabled=True, system="drop",
         license="MIT",
         note="Human-written multi-step grade-school math problems with worked solutions. "
              "Train split only; the official test split remains untouched for evaluation."),
    dict(name="openorca", repo="Open-Orca/OpenOrca", config=None, split="train",
         schema="openorca", cap=18_000, weight=1, enabled=True, system="fold",
         note="FLAN plus GPT-4 augmentations. Responses run long and markdown-heavy, "
              "so the length filter removes most of it. Cap keeps it from dominating."),
    dict(name="python18k", repo="iamtarun/python_code_instructions_18k_alpaca",
         config=None, split="train", schema="instruction", cap=4_000, weight=1,
         enabled=True, system="drop",
         note="Python instruction/output pairs. Small slice for syntax exposure; "
              "strong coding needs broader code data and executable evaluation."),
    dict(name="cybersecurity", repo=CYBERSECURITY_REPO,
         config=None, split="train", schema="auto", cap=6_000, weight=1,
         enabled=True, system="fold", license="Apache-2.0 (gated; review upstream)",
         note="Capped ShareGPT/Instruction slice from Vyber07/cyber-security. Requires "
              "accepting terms on HF & logging in; skipped automatically if unauthenticated."),
    dict(name="codealpaca", repo="HuggingFaceH4/CodeAlpaca_20K", config=None,
         split="train", schema="instruction", cap=4_000, weight=1, enabled=False,
         system="drop",
         note="Off by default: overlaps python18k in task and style. Enable only if "
              "you drop python18k, otherwise you double-count code instruction data."),
    dict(name="python18k_repack", repo="Na0s/sft-ready-iamtarun-python-code-instructions-18k-alpaca",
         config=None, split="train", schema="auto", cap=4_000, weight=1, enabled=False,
         system="drop",
         note="Off: this is a repackaging of python18k. Including both duplicates the "
              "same examples, the same failure as the old combined_training.jsonl."),
    dict(name="metamath", repo="meta-math/MetaMathQA", config=None, split="train",
         schema="qa", cap=3_000, weight=1, enabled=False, system="drop",
         note="Off: 395K long chain-of-thought math rephrasings. Validate quality "
              "and fit against the target model's context before enabling."),
    dict(name="simplechat10k", repo="shubhamprakash108/simple-human-chat-10k",
         config=None, split="train", schema="auto", cap=6_000, weight=1, enabled=False,
         system="drop", note="Off: community upload, schema and quality unverified."),
    dict(name="everyday", repo="AIMadeSimpleResearch/simple-everyday-conversations",
         config=None, split="train", schema="auto", cap=6_000, weight=1, enabled=False,
         system="drop", note="Off: community upload, schema and quality unverified."),
    dict(name="hqchat2k", repo="ThinkNet/HQ-Chat-2k", config=None, split="train",
         schema="auto", cap=2_000, weight=1, enabled=False,
         system="drop", note="Off: community upload, schema and quality unverified."),
]

# flag as an argument, not inline: a global (?m) inside a group is a hard error
# from Python 3.11 onward. No capture group needed, sub() replaces whole matches.
EMPHASIS = re.compile(r"\*\*|__|^#{1,6}\s*", re.MULTILINE)
GSM8K_FINAL_ANSWER = re.compile(r"####\s*-?\d[\d,]*(?:\.\d+)?\s*$")


def clean(s):
    return re.sub(r"[ \t]+", " ", str(s or "")).strip()


def turns_from(row, schema):
    """Return [(role, text)] or None. Role is 'user', 'assistant', or 'system'."""
    g = lambda *keys: next((row[k] for k in keys if k in row and row[k]), None)

    if schema in ("messages", "auto"):
        msgs = g("messages", "conversations", "conversation")
        if isinstance(msgs, list) and msgs:
            out = []
            top_sys = clean(g("system", "system_prompt"))
            if top_sys:
                out.append(("system", top_sys))
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = clean(m.get("role") or m.get("from")).lower()
                text = m.get("content") or m.get("value") or m.get("text")
                if role in ("human", "user"):
                    role = "user"
                elif role in ("gpt", "assistant", "bot", "model"):
                    role = "assistant"
                if role == "assistant" and (m.get("tool_calls") or m.get("function_call")):
                    calls = m.get("tool_calls") or [m["function_call"]]
                    if isinstance(calls, dict):
                        calls = [calls]
                    text = "<tool_call>" + json.dumps(
                        calls, ensure_ascii=False, sort_keys=True
                    ) + "</tool_call>"
                elif role in ("tool", "function"):
                    name = clean(m.get("name") or m.get("tool_name") or "tool")
                    body = (text if isinstance(text, str) else
                            json.dumps(text, ensure_ascii=False, sort_keys=True))
                    text = "<tool_result>" + json.dumps(
                        {"name": name, "content": body},
                        ensure_ascii=False, sort_keys=True
                    ) + "</tool_result>"
                    role = "user"
                if role in ("system", "user", "assistant") and clean(text):
                    out.append((role, clean(text)))
            if out:
                return out
        if schema == "messages":
            return None

    if schema in ("openorca", "auto"):
        q, a = g("question"), g("response")
        if q and a:
            sysmsg = clean(g("system_prompt", "system"))
            return [("system", sysmsg), ("user", clean(q)), ("assistant", clean(a))] if sysmsg \
                else [("user", clean(q)), ("assistant", clean(a))]

    if schema in ("instruction", "auto"):
        ins, out = g("instruction"), g("output", "response", "answer")
        if ins and out:
            extra = clean(g("input", "context"))
            q = clean(ins) + ("\n\n" + extra if extra and extra != clean(ins) else "")
            sysmsg = clean(g("system", "system_prompt"))
            res = [("system", sysmsg)] if sysmsg else []
            res.extend([("user", q), ("assistant", clean(out))])
            return res

    if schema in ("qa", "auto"):
        q, a = g("question", "query", "problem", "q"), g("answer", "response", "a", "solution")
        if q and a:
            return [("user", clean(q)), ("assistant", clean(a))]

    if schema == "gsm8k":
        q, a = g("question"), g("answer")
        if q and a and GSM8K_FINAL_ANSWER.search(str(a).strip()):
            solution = clean(a)
            solution = re.sub(
                r"<<([^<>]+)>>\s*\S+",
                lambda match: match.group(1).rsplit("=", 1)[-1].strip(),
                solution,
            )
            solution = re.sub(r"(?m)^\s*####\s*(.*?)\s*$", r"Answer: \1", solution)
            prompt = f"Solve this math problem. Show concise calculations and give a final answer.\n\n{clean(q)}"
            return [("user", prompt), ("assistant", solution)]

    if schema in ("prompt_completion", "auto"):
        p, c = g("prompt"), g("completion", "chosen", "response", "output")
        if p and c:
            if isinstance(c, list):
                c = c[-1]
            if isinstance(c, dict):
                c = c.get("content")
            if c:
                return [("user", clean(p)), ("assistant", clean(c))]

    if schema == "sciq":
        q, a = g("question"), g("correct_answer")
        if q and a:
            sup = clean(g("support"))
            body = clean(a)
            if sup:
                body = f"{body}\n\n{sup}"
            return [("user", clean(q)), ("assistant", body)]
        return None

    if schema == "dailydialog":
        d = g("dialog", "dialogue", "utterances", "turns")
        utt = []
        if isinstance(d, dict):
            # HF Sequence features often materialize as dict-of-lists rather than
            # list-of-dicts; handling only one shape silently dropped the whole set
            texts = d.get("text") or d.get("utterance") or d.get("content")
            if isinstance(texts, (list, tuple)):
                utt = [clean(t) for t in texts]
        elif isinstance(d, (list, tuple)):
            for u in d:
                if isinstance(u, dict):
                    utt.append(clean(u.get("text") or u.get("utterance") or u.get("content")))
                else:
                    utt.append(clean(u))
        utt = [u for u in utt if u]
        if len(utt) >= 2:
            return [("user" if i % 2 == 0 else "assistant", t)
                    for i, t in enumerate(utt)]
        return None

    return None


def apply_system(turns, mode, cap_chars):
    sys_texts = [t for r, t in turns if r == "system"]
    body = [(r, t) for r, t in turns if r != "system"]
    if not sys_texts or mode == "drop" or not body:
        return body
    head = " ".join(sys_texts)[:cap_chars].strip()
    if not head:
        return body
    for i, (r, t) in enumerate(body):
        if r == "user":
            body[i] = ("user", f"{head}\n\n{t}")
            break
    return body


def collapse(turns):
    """Alternate roles strictly, merging consecutive same-role text."""
    out = []
    for r, t in turns:
        if out and out[-1][0] == r:
            out[-1] = (r, out[-1][1] + "\n" + t)
        else:
            out.append((r, t))
    while out and out[0][0] != "user":
        out.pop(0)
    while out and out[-1][0] != "assistant":
        out.pop()
    return out


def format_example(turns, tok):
    ids, mask = [], []
    for role, text in turns:
        ids.append(USER_ID if role == "user" else ASST_ID)
        mask.append(0)
        piece = tok.encode(text)
        ids.extend(piece)
        mask.extend([1 if role == "assistant" else 0] * len(piece))
        if role == "assistant":
            ids.append(EOS_ID)
            mask.append(1)
    return ids, mask


def dedup_key(turns):
    """Hash all normalized turns so distinct multi-turn conversations aren't conflated."""
    joined = "\0".join(f"{r}:{re.sub(r'\\W+', ' ', t.lower()).strip()}" for r, t in turns)
    return hashlib.blake2b(joined.encode("utf-8"), digest_size=16).digest()


class Sink:
    def __init__(self, out_dir, split):
        self.f_ids = open(out_dir / f"{split}_ids.bin", "wb")
        self.f_mask = open(out_dir / f"{split}_mask.bin", "wb")
        self.f_idx = open(out_dir / f"{split}_index.bin", "wb")
        self.pos = 0
        self.n = 0
        self.asst = 0
        self.buckets = Counter()

    def add(self, ids, mask, bucket):
        np.asarray(ids, dtype=np.int32).tofile(self.f_ids)
        np.asarray(mask, dtype=np.int32).tofile(self.f_mask)
        np.asarray([self.pos, len(ids)], dtype=np.int64).tofile(self.f_idx)
        self.pos += len(ids)
        self.n += 1
        self.asst += sum(mask)
        self.buckets[bucket] += 1

    def close(self):
        for f in (self.f_ids, self.f_mask, self.f_idx):
            f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--pretrain-dir", default="data/pretrain")
    ap.add_argument("--persona", "--lyra", dest="persona",
                    default="data/sft/aletheia_sft.jsonl")
    ap.add_argument("--custom", nargs="*", default=[],
                    help="local custom SFT file(s) or dir(s) (.jsonl/.json/.parquet); never tracked by git")
    ap.add_argument("--custom-cap", type=int, default=100_000)
    ap.add_argument("--custom-weight", type=int, default=3)
    ap.add_argument("--custom-only", action="store_true",
                    help="use only persona + --custom local SFT files and skip HF sources")
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--system-chars", type=int, default=220)
    ap.add_argument("--min-answer-chars", type=int, default=2)
    ap.add_argument("--strip-emphasis", action="store_true",
                    help="remove ** __ and leading # from assistant text")
    ap.add_argument("--enable", nargs="*", default=[], help="force-enable source names")
    ap.add_argument("--disable", nargs="*", default=[], help="force-disable source names")
    ap.add_argument("--weight", nargs="*", default=[], metavar="NAME=N",
                    help="override repeat count, e.g. --weight dutch-alpaca=4")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    if args.block_size < 1:
        ap.error("--block-size must be positive")
    buckets = length_buckets(args.block_size)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    src_tok = Path(args.pretrain_dir) / "tok.model"
    if not src_tok.exists():
        raise SystemExit(f"missing pretrain tokenizer: {src_tok}")
    for name in ("tok.model", "tok.vocab"):
        s = Path(args.pretrain_dir) / name
        if s.exists():
            shutil.copy2(s, out / name)
    tok = Tokenizer(out / "tok.model")
    print(f"[tok] reusing pretrain tokenizer, vocab {tok.vocab_size} (never retrained)")

    persona_path = Path(args.persona)
    if not persona_path.exists():
        alt = persona_path.with_suffix(".json")
        if alt.exists():
            persona_path = alt
        else:
            raise SystemExit(f"missing custom set: {args.persona} (or .json)")

    sources = [dict(s) for s in SOURCES]
    if args.custom:
        sources.append(dict(
            name="custom",
            local_custom=True,
            repo=", ".join(args.custom),
            schema="auto",
            cap=max(1, args.custom_cap),
            weight=max(1, args.custom_weight),
            enabled=True,
            system="fold",
            license="local/custom",
            note="User-provided local SFT dataset(s).",
        ))

    for spec in args.weight:
        if "=" not in spec:
            raise SystemExit(f"--weight expects NAME=N, got {spec!r}")
        key, val = spec.split("=", 1)
        match = [s for s in sources if s["name"] == key]
        if not match:
            raise SystemExit(f"--weight: unknown source {key!r}")
        match[0]["weight"] = max(1, int(val))

    active = []
    for s in sources:
        if args.custom_only and not (s.get("local") or s.get("local_custom")):
            continue
        on = s["enabled"]
        if s["name"] in args.enable:
            on = True
        if s["name"] in args.disable:
            on = False
        if on:
            active.append(s)

    print("=" * 78)
    print("ALETHEIA SFT · SECOND VOICE — corpus build")
    print("=" * 78)
    for s in active:
        origin = str(persona_path) if s.get("local") else s["repo"]
        license_note = f" [{s['license']}]" if s.get("license") else ""
        print(f"  {s['name']:<20} cap {s['cap']:>7,}  x{s['weight']}  "
              f"{origin}{license_note}")
    print("=" * 78)

    seen = set()
    stats = {}
    dropped = Counter()
    examples = []

    for s in active:
        name = s["name"]
        kept = 0
        first_shape = None
        try:
            if s.get("local"):
                rows = (json.loads(l) for l in open(persona_path, encoding="utf-8") if l.strip())
            elif s.get("local_custom"):
                rows = iter_local_sft_rows(args.custom)
            elif name == "cybersecurity":
                rows = iter_cybersecurity_rows(mode="sft", seed=args.seed)
            else:
                rows = iter(load_dataset(s["repo"], name=s.get("config"),
                                         split=s["split"], streaming=True))
            for row in tqdm(rows, desc=name, unit="ex"):
                if kept >= s["cap"]:
                    break
                if not isinstance(row, dict):
                    dropped["not_dict"] += 1
                    continue
                if first_shape is None:
                    first_shape = {k: type(v).__name__ for k, v in row.items()}
                row = {str(k).strip(): v for k, v in row.items()}
                turns = turns_from(row, s["schema"])
                if not turns:
                    dropped["schema"] += 1
                    continue
                turns = apply_system(
                    turns, s["system"], s.get("system_chars", args.system_chars)
                )
                turns = collapse(turns)
                if len(turns) < 2:
                    dropped["no_pair"] += 1
                    continue
                if args.strip_emphasis:
                    turns = [(r, EMPHASIS.sub("", t) if r == "assistant" else t)
                             for r, t in turns]
                # one substantial assistant turn is enough; casual dialogue is full
                # of "?" and "!" and rejecting the whole exchange for those loses real data
                if not any(r == "assistant" and len(t) >= args.min_answer_chars
                           for r, t in turns):
                    dropped["short_answer"] += 1
                    continue
                key = dedup_key(turns)
                if key in seen:
                    dropped["duplicate"] += 1
                    continue
                ids, mask = format_example(turns, tok)
                if len(ids) > args.block_size:
                    dropped["too_long"] += 1
                    continue
                if sum(mask) < 2:
                    dropped["no_target"] += 1
                    continue
                seen.add(key)
                bucket = next(b for b in buckets if b >= len(ids))
                examples.append((name, ids, mask, bucket, s["weight"]))
                kept += 1
        except Exception as exc:
            if name == "cybersecurity" and is_gated_or_auth_error(exc):
                print(
                    f"[{name}] skipped (gated dataset): accept terms at "
                    f"https://huggingface.co/datasets/{CYBERSECURITY_REPO} and run "
                    "'huggingface-cli login' (or set HF_TOKEN) to include it."
                )
            else:
                print(f"[{name}] skipped: {type(exc).__name__}: {str(exc)[:120]}")
        stats[name] = kept
        print(f"[{name}] kept {kept:,}")
        if kept == 0 and first_shape:
            print(f"[{name}] nothing matched schema {s['schema']!r}; "
                  f"first row keys: {first_shape}")

    if not examples:
        raise SystemExit("no examples survived filtering")

    # split before upsampling: duplicating first puts identical examples on both
    # sides of the boundary, so memorisation scores well on validation and
    # best.pt stops meaning anything
    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_frac))
    val_rows = [(n, i, m, b) for n, i, m, b, _ in examples[:n_val]]
    train_rows = []
    for name, ids, mask, bucket, w in examples[n_val:]:
        train_rows.extend([(name, ids, mask, bucket)] * w)
    rng.shuffle(train_rows)
    splits = {"val": val_rows, "train": train_rows}

    sinks = {k: Sink(out, k) for k in splits}
    for split, rows in splits.items():
        for name, ids, mask, bucket in rows:
            sinks[split].add(ids, mask, bucket)
        sinks[split].close()

    shares = Counter(n for n, _, _, _ in train_rows)
    meta = {
        "phase": "sft",
        "designation": "SFT-1 · SECOND VOICE",
        "masked": True,
        "vocab_size": tok.vocab_size,
        "block_size": args.block_size,
        "buckets": list(buckets),
        "train_examples": sinks["train"].n,
        "val_examples": sinks["val"].n,
        "train_tokens": sinks["train"].pos,
        "val_tokens": sinks["val"].pos,
        "train_assistant_tokens": sinks["train"].asst,
        "val_assistant_tokens": sinks["val"].asst,
        "tokenizer_from": str(src_tok),
        "sources": {s["name"]: {"kept": stats.get(s["name"], 0),
                                "share": shares.get(s["name"], 0),
                                **({"license": s["license"]} if s.get("license") else {}),
                                "note": s["note"]} for s in active},
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 78)
    print("ALETHEIA SFT CORPUS READY")
    print("=" * 78)
    print(f"  train examples   {sinks['train'].n:,}")
    print(f"  val examples     {sinks['val'].n:,}")
    print(f"  assistant tokens {sinks['train'].asst:,} (the only positions with loss)")
    total = sum(shares.values())
    for name, cnt in shares.most_common():
        print(f"  {name:<16} {cnt:>8,}  {100*cnt/total:5.1f}%")
    print(f"  dropped          {dict(dropped)}")
    print(f"  output           {out.resolve()}")
    print("\nNext: python instruct.py --data-dir data/sft "
          "--base checkpoints/pretrain/best.pt")
    print("=" * 78)


if __name__ == "__main__":
    main()
