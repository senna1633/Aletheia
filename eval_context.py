"""Compare held-out next-token loss at several context lengths on identical targets."""

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from model import GPT, GPTConfig


def evaluation_anchors(token_count, max_context, windows, seed):
    if max_context < 1 or windows < 1 or token_count <= max_context:
        raise ValueError("validation corpus must be longer than the largest context")
    return np.random.default_rng(seed).integers(max_context, token_count, size=windows)


def load_release(path, device):
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    names = {field.name for field in fields(GPTConfig)}
    config = GPTConfig(**{k: v for k, v in raw.items() if k in names})
    config.loss_backend = "chunked"
    model = GPT(config)
    state = load_file(str(path / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) - {"wte.weight", "lm_head.weight"} or unexpected:
        raise ValueError(f"Incompatible weights: missing={missing}, unexpected={unexpected}")
    if "wte.weight" in missing and "lm_head.weight" in missing:
        raise ValueError("Release is missing the tied embedding weights")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    if device.type == "cuda":
        model.configure_gqa(device, dtype)
    return model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="exported safetensors release")
    parser.add_argument("--data-dir", type=Path, required=True, help="prepared corpus with val_ids.bin")
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 4096, 32768])
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--score-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    contexts = sorted(set(args.contexts))
    if min(contexts) < args.score_tokens or args.score_tokens < 1 or args.windows < 1 or args.seed < 0:
        parser.error("contexts must cover score-tokens; windows and score-tokens must be positive")
    device = torch.device(args.device)
    ids = np.memmap(args.data_dir / "val_ids.bin", dtype=np.int32, mode="r")
    mask_path = args.data_dir / "val_mask.bin"
    masks = np.memmap(mask_path, dtype=np.int32, mode="r") if mask_path.exists() else None
    if masks is not None and len(masks) != len(ids):
        parser.error("validation mask and token counts differ")
    anchors = evaluation_anchors(len(ids), max(contexts), args.windows, args.seed)
    model = load_release(args.model_dir, device)
    if max(contexts) > model.cfg.block_size:
        parser.error("requested context exceeds the model's configured context")
    for context in contexts:
        total_loss, total_weight = 0.0, 0.0
        for anchor in anchors:
            start = int(anchor) - context
            x = torch.tensor(ids[start:anchor], dtype=torch.long, device=device)[None]
            y = torch.tensor(ids[start + 1:anchor + 1], dtype=torch.long, device=device)[None]
            weight = np.ones(args.score_tokens, dtype=np.float32)
            if masks is not None:
                weight *= masks[anchor + 1 - args.score_tokens:anchor + 1]
            count = float(weight.sum())
            if count == 0:
                continue
            mask = torch.zeros_like(y, dtype=torch.float32)
            mask[:, -args.score_tokens:] = torch.as_tensor(weight, device=device)
            _, loss = model(x, y, mask, loss_last_n=args.score_tokens)
            total_loss += float(loss) * count
            total_weight += count
        nll = total_loss / total_weight if total_weight else None
        if nll is not None and not math.isfinite(nll):
            nll = None
        print(json.dumps({"context": context, "scored_weight": total_weight,
                          "nll": nll, "perplexity": math.exp(nll) if nll is not None and nll < 709 else None}))


if __name__ == "__main__":
    main()
