"""Evaluate a local Aletheia checkpoint on the untouched GSM8K test split."""
import argparse
import dataclasses
import re

import torch
from datasets import load_dataset

from data import Tokenizer
from model import GPT, GPTConfig, generate

MATH_PROMPT = "Solve this math problem. Show concise calculations and give a final answer."
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FINAL_RE = re.compile(r"(?:####|(?:final\s+)?answer\s*:)", re.IGNORECASE)


def extract_numeric_answer(text):
    """Return the last number in an explicit final answer, or the last number overall."""
    parts = FINAL_RE.split(text)
    candidate = parts[-1] if len(parts) > 1 else text
    matches = NUMBER_RE.findall(candidate)
    return matches[-1].replace(",", "") if matches else None


def load_model(checkpoint_path, tokenizer_path, device):
    """Load a native trainer checkpoint and its matching tokenizer."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "cfg" not in checkpoint:
        raise ValueError(f"not a Lyra/Aletheia training checkpoint: {checkpoint_path}")

    fields = {field.name for field in dataclasses.fields(GPTConfig)}
    cfg = GPTConfig(**{key: value for key, value in checkpoint["cfg"].items() if key in fields})
    model = GPT(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    tokenizer = Tokenizer(tokenizer_path)
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"tokenizer vocab {tokenizer.vocab_size} does not match model vocab {cfg.vocab_size}"
        )
    return model, tokenizer, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="local native .pt trainer checkpoint")
    parser.add_argument("--tokenizer", default="data/sft/tok.model")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--limit", type=int, default=0, help="evaluate first N test items (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    torch.manual_seed(args.seed)
    model, tokenizer, cfg = load_model(args.checkpoint, args.tokenizer, device)
    dtype = (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    amp = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    rows = load_dataset("openai/gsm8k", "main", split="test")
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))

    correct = 0
    total = len(rows)
    invalid = 0
    stop_ids = {tokenizer.eos_token_id, tokenizer.user_token_id}
    for index, row in enumerate(rows, start=1):
        prompt = (
            [tokenizer.user_token_id]
            + tokenizer.encode(f"{MATH_PROMPT}\n\n{row['question']}")
            + [tokenizer.assistant_token_id]
        )
        if len(prompt) > cfg.block_size:
            raise ValueError(
                f"GSM8K prompt has {len(prompt)} tokens, exceeding model block size {cfg.block_size}"
            )
        idx = torch.tensor([prompt], dtype=torch.long, device=device)
        output = []
        with torch.no_grad(), amp:
            for token_id in generate(
                model, idx, max_new=args.max_new_tokens, temperature=0, repetition_penalty=1.0
            ):
                if token_id in stop_ids:
                    break
                output.append(token_id)

        prediction = extract_numeric_answer(tokenizer.decode(output))
        expected = extract_numeric_answer(row["answer"])
        if prediction is None or expected is None:
            invalid += 1
        elif prediction == expected:
            correct += 1
        if index % 100 == 0:
            print(f"[eval] {index}/{total}: {correct}/{index} correct", flush=True)

    print(
        f"GSM8K test: {correct}/{total} correct ({100 * correct / max(total, 1):.2f}%), "
        f"unparsed={invalid}, device={device}, checkpoint={args.checkpoint}"
    )


if __name__ == "__main__":
    main()
