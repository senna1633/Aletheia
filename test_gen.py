import torch
from data import Tokenizer
from model import GPT, GPTConfig, generate

ckpt = torch.load("checkpoints/aletheia-350m-muon-32k/last.pt", map_location="cpu", weights_only=False)
cfg = GPTConfig(**ckpt["cfg"])
model = GPT(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
model.load_state_dict(sd)
tok = Tokenizer("data/pretrain-12b/tok.model")

print(f"Loaded step {ckpt['step']:,} (fuse_mlp={cfg.fuse_mlp}). Ctrl+C to quit.")
while True:
    prompt = input("\nPrompt > ")
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = list(ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for tid in generate(model, x, max_new=80, temperature=0.8, top_k=40, repetition_penalty=1.1):
            out.append(tid)
    print(tok.decode(out))
