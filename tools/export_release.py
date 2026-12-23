# tools/export_release.py — strip optimizer, dedupe tied weights, write safetensors
import argparse, json, shutil
from pathlib import Path
import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/instruct/best.pt")
ap.add_argument("--tokenizer-dir", default="data/sft")
ap.add_argument("--out", default="release/lyra-326m-instruct")
ap.add_argument("--bf16", action="store_true")
a = ap.parse_args()

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
sd = c["model"]

seen, tensors, tied = {}, {}, []
for k, v in sd.items():
    ptr = v.data_ptr()
    if ptr in seen:
        tied.append([k, seen[ptr]])   # loader must re-tie these
        continue
    seen[ptr] = k
    tensors[k] = (v.to(torch.bfloat16) if a.bf16 else v.float()).contiguous().clone()

save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
cfg = dict(c["cfg"]); cfg["tied_keys"] = tied
cfg["torch_dtype"] = "bfloat16" if a.bf16 else "float32"
(out / "config.json").write_text(json.dumps(cfg, indent=2))
for n in ("tok.model", "tok.vocab"):
    src = Path(a.tokenizer_dir) / n
    if src.exists():
        shutil.copy2(src, out / n)

n_params = sum(v.numel() for v in tensors.values())
print(f"params {n_params:,}  tied {tied}")
print(f"step {c.get('step')}  val {c.get('best_val')}")
print(f"wrote {out}  {(out/'model.safetensors').stat().st_size/1e9:.2f} GB")
