# pretrain_test.py sanity-check a raw pretrained base model on 9 prompts
"""Loads the base safetensors release and generates continuations.
Because this is a BASE model, we feed it raw text and let it continue 
the document. No chat formatting is applied."""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from model import GPT, GPTConfig
try:
    from lyra_tokenizer import Tokenizer
except ImportError:
    from data import Tokenizer

PROMPTS_EN = [
    "The capital of France is",
    "William Shakespeare wrote",
    "Two plus two equals",
    "Gravity is the force that",
    "The largest planet in our solar system is",
    "Python is a programming language that",
    "Water is made up of",
    "The Mona Lisa was painted by",
    "World War II ended in",
]

PROMPTS_NL = [
    "De hoofdstad van Nederland is",
    "Het Rijksmuseum staat in",
    "Water bestaat uit de elementen",
    "Een computerprogramma in Python werkt door",
    "De Tweede Wereldoorlog eindigde in",
    "Zwaartekracht is de kracht die",
]

def load_model(model_dir, device):
    model_dir = Path(model_dir)
    import json
    with open(model_dir / "config.json") as f:
        cfg_dict = json.load(f)
    
    tied_keys = cfg_dict.pop("tied_keys", [])
    cfg_dict.pop("torch_dtype", None)
    cfg_dict.pop("tie_word_embeddings", None)
    
    cfg = GPTConfig(**cfg_dict)
    model = GPT(cfg).to(device)
    state_dict = load_file(str(model_dir / "model.safetensors"), device=str(device))
    missing, _ = model.load_state_dict(state_dict, strict=False)
    
    for target, source in tied_keys:
        if target in missing:
            mod_t, mod_s = model, model
            for p in target.split('.')[:-1]: mod_t = getattr(mod_t, p)
            for p in source.split('.')[:-1]: mod_s = getattr(mod_s, p)
            setattr(mod_t, target.split('.')[-1], getattr(mod_s, source.split('.')[-1]))
            missing.remove(target)
            
    model.eval()
    tok = Tokenizer(str(model_dir / "tok.model"))
    return model, tok, cfg

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="release/lyra-326m-base")
    p.add_argument("--max-new", type=int, default=80)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--topk", type=int, default=40)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    p.add_argument("--lang", choices=("both", "en", "nl"), default="both")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[pretrain_test] device={device}")

    model, tok, cfg = load_model(args.model_dir, device)
    print(f"[pretrain_test] loaded {args.model_dir} (vocab={cfg.vocab_size})")

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    prompts = (PROMPTS_NL + PROMPTS_EN) if args.lang == "both" else (PROMPTS_NL if args.lang == "nl" else PROMPTS_EN)
    t0 = time.time()

    for i, prompt in enumerate(prompts, 1):
        ids = tok.encode(prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids = []
        kv_cache = None

        with torch.no_grad(), amp:
            for _ in range(args.max_new):
                if kv_cache is None:
                    ctx = idx[:, -cfg.block_size:]
                elif kv_cache[0][0].size(2) >= cfg.block_size:
                    ctx = idx[:, -(cfg.block_size - 1):]
                    kv_cache = None
                else:
                    ctx = idx[:, -1:]
                logits, kv_cache = model(ctx, past_kv=kv_cache, use_cache=True)
                s = logits[0, -1, :].float()
                
                if args.rep_penalty != 1.0:
                    seen = torch.unique(idx[0])
                    v = s[seen]
                    s[seen] = torch.where(v > 0, v / args.rep_penalty, v * args.rep_penalty)
                    
                s = s / max(args.temp, 1e-6)
                if args.topk > 0:
                    kth = torch.topk(s, min(args.topk, s.size(-1))).values[-1]
                    s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
                    
                nxt = torch.multinomial(F.softmax(s, dim=-1), 1)
                tid = int(nxt.item())
                if tid == tok.eos_token_id:
                    break
                out_ids.append(tid)
                idx = torch.cat([idx, nxt.view(1, 1)], dim=1)

        continuation = tok.decode(out_ids).strip()
        print(f"\n[{i}/{len(prompts)}] PROMPT: {prompt}")
        print(f"       CONTINUATION: {continuation if continuation else '(empty)'}")

    dt = time.time() - t0
    print(f"\n[pretrain_test] done: {len(prompts)} prompts in {dt:.1f}s ({dt / len(prompts):.1f}s/prompt)")

if __name__ == "__main__":
    main()
