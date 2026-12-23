# generate.py load from safetensors release and generate text or chat
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from model import GPT, GPTConfig

# Try to import the standalone tokenizer shipped in the release, fallback to data.py's
try:
    from lyra_tokenizer import Tokenizer
except ImportError:
    from data import Tokenizer


@torch.no_grad()
def generate_stream(model, tok, prompt_ids, max_new, temperature, top_k, rep_penalty, device):
    """Streams decoded text to stdout and returns the full generated string."""
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    printed = 0
    generated_text = ""
    
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp = torch.autocast(device_type="cuda", dtype=amp_dtype) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    stop_tokens = {tok.eos_token_id}
    if hasattr(tok, 'user_token_id'):
        stop_tokens.add(tok.user_token_id)

    kv_cache = None
    with amp:
        for _ in range(max_new):
            if kv_cache is None:
                ctx = idx[:, -model.cfg.block_size:]
            elif kv_cache[0][0].size(2) >= model.cfg.block_size:
                ctx = idx[:, -(model.cfg.block_size - 1):]
                kv_cache = None
            else:
                ctx = idx[:, -1:]
            logits, kv_cache = model(ctx, past_kv=kv_cache, use_cache=True)
            s = logits[0, -1, :].float()

            # Repetition penalty
            if rep_penalty != 1.0:
                seen = torch.unique(idx[0])
                v = s[seen]
                s[seen] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)

            # Sampling
            if temperature <= 0:
                nxt = torch.argmax(s).view(1)
            else:
                s = s / temperature
                if top_k > 0:
                    kth = torch.topk(s, min(top_k, s.size(-1))).values[-1]
                    s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
                nxt = torch.multinomial(F.softmax(s, dim=-1), num_samples=1)

            tid = int(nxt.item())
            if tid in stop_tokens:
                break
            
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
            
            # Stream output
            text = tok.decode(idx[0, len(prompt_ids):].tolist())
            if len(text) > printed:
                sys.stdout.write(text[printed:])
                sys.stdout.flush()
                printed = len(text)
                generated_text = text
                
    sys.stdout.write("\n")
    return generated_text


def load_model(model_dir, device):
    """Loads config, safetensors, and re-links tied weights."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        sys.exit(f"Error: Model directory not found: {model_dir}")

    with open(model_dir / "config.json") as f:
        cfg_dict = json.load(f)
    
    # Pop metadata keys that aren't part of GPTConfig
    tied_keys = cfg_dict.pop("tied_keys", [])
    cfg_dict.pop("torch_dtype", None)
    cfg_dict.pop("tie_word_embeddings", None)
    
    cfg = GPTConfig(**cfg_dict)
    model = GPT(cfg).to(device)
    
    # Load weights (strict=False because tied weights are missing from the file)
    state_dict = load_file(str(model_dir / "model.safetensors"), device=str(device))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    # Manually re-link tied weights (e.g., lm_head to wte)
    for target, source in tied_keys:
        if target in missing:
            mod_t, mod_s = model, model
            t_parts, s_parts = target.split('.'), source.split('.')
            for p in t_parts[:-1]: mod_t = getattr(mod_t, p)
            for p in s_parts[:-1]: mod_s = getattr(mod_s, p)
            setattr(mod_t, t_parts[-1], getattr(mod_s, s_parts[-1]))
            missing.remove(target)
            
    if missing:
        print(f"[lyra] Warning: Missing keys in checkpoint: {missing}")
        
    model.eval()
    tok = Tokenizer(str(model_dir / "tok.model"))
    return model, tok, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="release/lyra-326m-instruct", 
                   help="Path to the release directory")
    p.add_argument("--prompt", default=None, help="Prompt for one-shot generation")
    p.add_argument("--chat", action="store_true", help="Interactive chat mode")
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--topk", type=int, default=40)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[lyra] device={device}")
    
    model, tok, cfg = load_model(args.model_dir, device)
    print(f"[lyra] loaded {args.model_dir} ({cfg.n_layer}L, {cfg.n_embd}d, vocab {cfg.vocab_size})")

    if args.chat:
        print("Lyra chat — type 'quit' or 'exit' to stop.\n")
        history = []
        while True:
            try:
                user = input("you › ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nbye")
                break
            if not user or user.lower() in ("quit", "exit", "q"):
                break
                
            history.append({"role": "user", "content": user})
            
            # Build prompt using exact token IDs to avoid tokenizer mangling markers
            ids = []
            for turn in history:
                if turn["role"] == "user":
                    ids.append(tok.user_token_id)
                    ids.extend(tok.encode(turn["content"]))
                else:
                    ids.append(tok.assistant_token_id)
                    ids.extend(tok.encode(turn["content"]))
                    ids.append(tok.eos_token_id)
            ids.append(tok.assistant_token_id)
            
            # Truncate history if it exceeds context window
            while len(ids) > cfg.block_size - args.max_new and len(history) > 1:
                history.pop(0)
                ids = []
                for turn in history:
                    if turn["role"] == "user":
                        ids.append(tok.user_token_id)
                        ids.extend(tok.encode(turn["content"]))
                    else:
                        ids.append(tok.assistant_token_id)
                        ids.extend(tok.encode(turn["content"]))
                        ids.append(tok.eos_token_id)
                ids.append(tok.assistant_token_id)
                
            print("lyra › ", end="", flush=True)
            gen_text = generate_stream(model, tok, ids, args.max_new, args.temp, args.topk, args.rep_penalty, device)
            history.append({"role": "assistant", "content": gen_text.strip()})
            
    else:
        prompt = args.prompt if args.prompt else "The capital of France is"
        ids = tok.encode(prompt)
        print(prompt, end="", flush=True)
        generate_stream(model, tok, ids, args.max_new, args.temp, args.topk, args.rep_penalty, device)


if __name__ == "__main__":
    main()
