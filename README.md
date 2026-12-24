# Aletheia

Aletheia is a toolkit for preparing data, pretraining a language model from random initialization, fine-tuning it on instruction data, and running local chat. The project includes a SentencePiece tokenizer, streaming data preparation, BF16 optimizers with stochastic rounding (`muon` and `adafactor-sr`), atomic checkpoint resume support, and optional GPU training features.

The repository contains code and small starter datasets; it does not include pretrained Aletheia weights. Training quality depends on the selected data, compute, and training configuration.

## Requirements

- Python 3.12 is the recommended version.
- PyTorch installed for your platform and, for GPU training, your CUDA setup (`train.py` requires CUDA; `chat.py` supports CUDA and CPU).
- Packages in `requirements.txt`.
- Use `--doctor` and `--bench` to check the environment and measure a configuration before a long run.

Create and activate a virtual environment, install a compatible PyTorch build, then install the project requirements:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
```

Choose the PyTorch package appropriate for your operating system and CUDA version. The command above is only a placeholder if you need a CUDA-enabled build.

## Prepare pretraining data

The data builder streams its configured source mix, trains a new SentencePiece tokenizer (`--vocab-size 16384` by default), and writes prepared data to `data/pretrain`. The default token budget is 3 billion across Dutch, English, and Python (`fineweb2-dutch`, `dutch-wikipedia`, `fineweb-edu`, `cosmopedia-v2`, `python-edu`):

```bash
python data.py --out data/pretrain --tokens 3e9
```

### English-only (or custom language mixes)

Use `--disable` to drop sources you do not want; the remaining sources are automatically rescaled to fill your `--tokens` budget. Always write to a new `--out` directory:

```bash
# English + Python (57.1% fineweb-edu, 28.6% cosmopedia-v2, 14.3% python-edu)
python data.py --out data/pretrain-en --tokens 3e9 --disable fineweb2-dutch dutch-wikipedia

# English prose only (66.7% fineweb-edu, 33.3% cosmopedia-v2)
python data.py --out data/pretrain-en --tokens 3e9 --disable fineweb2-dutch dutch-wikipedia python-edu
```

For a higher-signal Stage-2 WSD cooldown mix (20% `python-edu` by default), add `--mix cooldown` (can also be combined with `--disable`):

```bash
python data.py --out data/cooldown --tokens 1e9 --mix cooldown
```

To include your own text files or directories, add `--custom`:

```bash
python data.py --out data/pretrain --tokens 3e9 --custom path/to/text-files
```

Use `--custom-only` to build from local data only. Review upstream dataset terms before using or distributing data or model weights. Prepared data, tokenizers, and checkpoints can require substantial disk space.

## Pretrain

First check the environment and benchmark a candidate configuration (`--bench` runs on synthetic data if no prepared dataset exists yet):

```bash
python train.py --doctor
python train.py --data-dir data/pretrain --preset medium --bench
```

Start a run with a new checkpoint directory:

```bash
python train.py --data-dir data/pretrain --preset medium --ckpt-dir checkpoints/run1
```

Available presets in `model.py`: `baby`, `small`, `287m` (legacy 24-layer `350m` layout), `medium`, `350m` (26-layer, `mlp_hidden=3328`), `large`, `775m`, and `2b`.

To use the final 775M profile, which uses a context curriculum by default:

```bash
python train.py --profile final-775m --data-dir data/pretrain --ckpt-dir checkpoints/final-775m
```

Add `--all-32k` to that profile to use 32K context for every training step. This substantially increases compute and memory requirements. The profile is a configuration, not a guarantee of fit, training time, or model quality; benchmark on your hardware before committing to a long run.

Common training options:

- `--optimizer`: `adamw`, `adamw8bit`, `paged-adamw8bit`, `adafactor`, `adafactor-sr`, or `muon` (`adafactor-sr` and `muon` apply stochastic rounding for BF16 weights).
- `--lr-schedule`: `cosine` or `wsd` (warmup-stable-decay).
- `--slab-pool`: async sequential slab pooling for faster large-file / HDD streaming.
- `--fuse-mlp`: experimental fused SwiGLU gate+up projection (faster, but **not** checkpoint-compatible with unfused checkpoints).

Training saves progress periodically. Press `Ctrl+C` (or send `SIGTERM`) for a graceful checkpoint, then resume with the same data, checkpoint directory, preset, optimizer, and layout flags (`--fuse-mlp`, `--mhc-streams`, `--data-seed`):

```bash
python train.py --data-dir data/pretrain --preset medium --ckpt-dir checkpoints/run1 --resume
```

The trainer refuses to overwrite a non-empty checkpoint directory unless `--resume` is specified. Use `--print-config` to inspect the effective settings without starting training.

## Fine-tune and chat

Build supervised fine-tuning data with the pretraining tokenizer:

```bash
python sft_data.py --pretrain-dir data/pretrain --out data/sft --block-size 1024
```

Fine-tune a pretraining checkpoint:

```bash
python sft.py --ckpt checkpoints/run1/best.pt --out checkpoints/sft.pt --data-dir data/sft
```

Start a local chat session using a trained checkpoint (add `--tok path/to/tok.model` if the tokenizer is not in a default location):

```bash
python chat.py --model checkpoints/sft.pt
```

The chat client does not run generated code. Optional web search requires `BRAVE_SEARCH_API_KEY` and must be explicitly enabled with `--web-search`; each query requires user approval.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Repository map

- `model.py`: model architecture and generation support.
- `train.py`: pretraining CLI, training loop, checkpointing, diagnostics, and benchmarks.
- `data.py`: pretraining text and tokenizer preparation.
- `sft_data.py`, `sft.py`: instruction-data preparation and fine-tuning.
- `chat.py`, `generate.py`: local inference.
- `optim.py`, `linear_loss.py`, `fp8_linear.py`: optimizers and optional performance components.
- `tools/`: export, training estimates, and benchmark utilities.
- `tests/`: automated tests.

## Data, weights, and license

Aletheia is built on top of the Lyra trainer codebase.

Code is licensed under Apache-2.0; see `LICENSE`. Dataset licenses and terms are separate and vary by source. Review those terms before training or redistributing weights. Do not assume custom or bundled training data is public domain.