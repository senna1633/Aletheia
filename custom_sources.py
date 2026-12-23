"""Shared loaders for local custom datasets and gated/heterogeneous HF corpora."""
import json
import os
import random
from pathlib import Path

CYBERSECURITY_REPO = "Vyber07/cyber-security"
SUPPORTED_LOCAL_EXTS = {".jsonl", ".json", ".txt", ".md", ".parquet"}


def _clean_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _iter_json_records(path):
    """Yield dict records from a .jsonl or .json file without assuming uniform schema."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            yield item
        return

    with open(path, encoding="utf-8", errors="replace") as f:
        try:
            obj = json.load(f)
        except json.JSONDecodeError:
            return
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                yield item
    elif isinstance(obj, dict):
        # Some JSON files wrap records under a top-level list key
        list_found = False
        for key in ("data", "records", "examples", "items", "rows", "entries"):
            val = obj.get(key)
            if isinstance(val, list):
                list_found = True
                for item in val:
                    if isinstance(item, dict):
                        yield item
        if not list_found:
            yield obj


def iter_local_files(paths):
    """Expand files/directories into sorted list of supported dataset file paths."""
    expanded = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"custom dataset path not found: {raw}")
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_LOCAL_EXTS:
                expanded.append(p)
        else:
            for root, _, files in os.walk(p):
                for name in sorted(files):
                    fp = Path(root) / name
                    if fp.suffix.lower() in SUPPORTED_LOCAL_EXTS:
                        expanded.append(fp)
    return expanded


def record_to_pretrain_text(row):
    """Extract plain training text from a local JSON/Parquet dict record."""
    if not isinstance(row, dict):
        return _clean_text(row)
    for key in ("text", "content", "body", "document", "markdown", "code", "article"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    msgs = row.get("messages") or row.get("conversations") or row.get("conversation")
    if isinstance(msgs, list) and msgs:
        parts = []
        for m in msgs:
            if isinstance(m, dict):
                txt = m.get("content") or m.get("value") or m.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        if parts:
            return "\n\n".join(parts)
    q = row.get("instruction") or row.get("question") or row.get("prompt") or row.get("query")
    inp = row.get("input") or row.get("context")
    a = row.get("output") or row.get("answer") or row.get("response") or row.get("completion")
    parts = [p for p in (_clean_text(q), _clean_text(inp), _clean_text(a)) if p]
    return "\n\n".join(parts) if len(parts) >= 2 else (parts[0] if parts else "")


def iter_local_pretrain_texts(paths, min_chars=100):
    """Yield raw document strings from local .txt/.md/.jsonl/.json/.parquet files."""
    files = iter_local_files(paths)
    for fp in files:
        ext = fp.suffix.lower()
        if ext in (".txt", ".md"):
            text = fp.read_text(encoding="utf-8", errors="replace").strip()
            # Split very large monolithic text files on blank lines / double newlines into docs
            if len(text) > 16_000 and "\n\n" in text:
                buf = []
                buf_len = 0
                for para in text.split("\n\n"):
                    para = para.strip()
                    if not para:
                        continue
                    buf.append(para)
                    buf_len += len(para)
                    if buf_len >= 2000:
                        doc = "\n\n".join(buf)
                        if len(doc) >= min_chars:
                            yield doc
                        buf.clear()
                        buf_len = 0
                if buf:
                    doc = "\n\n".join(buf)
                    if len(doc) >= min_chars:
                        yield doc
            elif len(text) >= min_chars:
                yield text
        elif ext in (".jsonl", ".json"):
            for rec in _iter_json_records(fp):
                txt = record_to_pretrain_text(rec)
                if len(txt) >= min_chars:
                    yield txt
        elif ext == ".parquet":
            from datasets import load_dataset
            ds = load_dataset("parquet", data_files=str(fp), split="train", streaming=True)
            for rec in ds:
                txt = record_to_pretrain_text(rec)
                if len(txt) >= min_chars:
                    yield txt


def iter_local_sft_rows(paths):
    """Yield dict rows from local .jsonl/.json/.parquet SFT files."""
    files = iter_local_files(paths)
    for fp in files:
        ext = fp.suffix.lower()
        if ext in (".jsonl", ".json"):
            yield from _iter_json_records(fp)
        elif ext == ".parquet":
            from datasets import load_dataset
            ds = load_dataset("parquet", data_files=str(fp), split="train", streaming=True)
            for rec in ds:
                if isinstance(rec, dict):
                    yield rec


def is_gated_or_auth_error(exc):
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    return (
        "gated" in name
        or "gated" in msg
        or "401" in msg
        or "403" in msg
        or "unauthorized" in msg
        or "authentication" in msg
    )


def _cyber_file_priority(filename):
    """Prefer structured instruction/ShareGPT JSON/JSONL files over raw dumps."""
    low = filename.lower()
    score = 0
    if low.endswith(".jsonl"):
        score -= 4
    elif low.endswith(".json"):
        score -= 3
    elif low.endswith(".parquet"):
        score -= 2
    else:
        return (99, low)
    for kw in ("sharegpt", "instruct", "qa", "chat", "alpaca", "mitre", "owasp", "defense", "blue"):
        if kw in low:
            score -= 2
    return (score, low)


def iter_cybersecurity_rows(mode="sft", seed=1337, max_files=120):
    """Stream records from Vyber07/cyber-security file-by-file via huggingface_hub.

    Because Vyber07/cyber-security is a gated, multi-hundred-file heterogeneous repo (~60-95 GB),
    streaming individual JSON/JSONL files avoids schema-merge crashes and avoids downloading the
    entire archive when only a capped high-signal slice is needed.
    """
    from huggingface_hub import HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=CYBERSECURITY_REPO, repo_type="dataset", token=token)

    candidates = [
        f for f in files
        if f.lower().endswith((".jsonl", ".json", ".parquet"))
        or (mode == "pretrain" and f.lower().endswith((".md", ".txt")))
    ]
    if not candidates:
        return

    rng = random.Random(seed)
    rng.shuffle(candidates)
    # Keep deterministic diversity across folders while prioritizing structured files
    candidates.sort(key=lambda f: _cyber_file_priority(f)[0])
    candidates = candidates[:max_files]

    for rel_path in candidates:
        local_path = Path(hf_hub_download(
            repo_id=CYBERSECURITY_REPO,
            filename=rel_path,
            repo_type="dataset",
            token=token,
        ))
        ext = local_path.suffix.lower()
        if ext in (".jsonl", ".json"):
            for rec in _iter_json_records(local_path):
                if mode == "sft":
                    yield rec
                else:
                    txt = record_to_pretrain_text(rec)
                    if txt:
                        yield {"text": txt}
        elif ext == ".parquet":
            from datasets import load_dataset
            ds = load_dataset("parquet", data_files=str(local_path), split="train", streaming=True)
            for rec in ds:
                if mode == "sft":
                    yield rec
                else:
                    txt = record_to_pretrain_text(rec)
                    if txt:
                        yield {"text": txt}
        elif mode == "pretrain" and ext in (".md", ".txt"):
            txt = local_path.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                yield {"text": txt}
