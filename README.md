# Aletheia

## Start the 775m trainer

From the project directory on Kubuntu, open the data folder picker with

```bash
python train.py --profile final-775m --choose-data
```

Select the **prepared** folder containing `meta.json`, `train_ids.bin` and
`val_ids.bin`. The trainer shows a live terminal dashboard when run in a
terminal. The folder picker uses Tk. If it is unavailable on Kubuntu, install
`python3-tk` or specify the folder directly.

```bash
python train.py --profile final-775m --data-dir /path/to/prepared-data
```

To prepare your own text files first, use a new output directory.

```bash
python data.py --custom /path/to/text-files --custom-only \
  --out data/my-pretrain --tokens 3e9
python train.py --profile final-775m --data-dir data/my-pretrain
```

The profile defaults to 20B training tokens with a gradual increase to 32K
context. Add `--all-32k` for 32K throughout, `--resume` to continue the same
checkpoint, or `--print-config` to inspect settings without training. Set
`--ckpt-dir` to choose where checkpoints are saved. The profile is a starting
configuration and has not been validated for 32K fit or 20B-token model quality.

For the bounded Kubuntu benchmark suite, see
[Ten-hour benchmark plan](docs/ten-hour-benchmark.md).

For coordinated GPU training on Kubuntu, see
[Distributed training](docs/distributed-training.md).
For single-GPU measurements, see [Single-GPU benchmarking](docs/single-gpu-benchmarks.md).
For GPU setup and hybrid attention, see [GPU doctor and hybrid training](docs/gpu-doctor-and-hybrid.md).
For progressive context training and held-out evaluation, see
[Curriculum training](docs/curriculum-training.md).
For public weight releases, use the [model card template](docs/model-card-template.md).
For the 20B-token, 32k-context goal, see the
[feasibility analysis](docs/20b-32k-feasibility.md).
See [training efficiency research](docs/training-efficiency-research.md) for
alternative approaches and their trade-offs.

Aletheia is an open-source, from-scratch language-model training toolkit forked from Lyra,
aimed at a bilingual **Dutch & English** assistant with coding, cybersecurity knowledge, and permissioned tool use.
It automatically tunes defaults for **any CUDA GPU with 8 GB or more VRAM** (tested around an 8 GB RTX 4060 Ti on Kubuntu Linux with 32 GB system RAM, as well as 12 GB, 16 GB, and 24 GB+ cards) and supports **safe mid-training pause & multi-day resume**.

The repository includes streaming corpus preparation, random-initialization
pretraining, supervised fine-tuning (SFT), an export path, and a terminal chat
client. Existing Lyra checkpoints and tokenizer formats remain supported.

**Historical Lyra releases (not Aletheia models):**
- Base: [luka0x12/Lyra-326M-base](https://huggingface.co/luka0x12/Lyra-326M-base)
- Instruct: [luka0x12/Lyra-326M-Instruct](https://huggingface.co/luka0x12/Lyra-326M-Instruct)

## The Build

- **Pretraining:** The default 3B-token source mix is 45% FineWeb-2 Dutch, 20% Dutch Wikipedia, 20% FineWeb-Edu, 10% Cosmopedia v2, and 5% Python-Edu, interleaved in balanced slices. Supports local custom datasets (`--custom`, ignored by git) and optional `Vyber07/cyber-security` (`--enable cybersecurity`). Dutch FineWeb-2 rows are filtered by language score.
- **SFT:** Dutch Alpaca examples, general instruction data, function-calling, coding examples, human-written multi-step math problems from GSM8K (MIT; train split only), a capped `Vyber07/cyber-security` slice (when HF-authenticated), local custom datasets (`--custom`), and the Aletheia persona set. Assistant-only loss masks are used; each source has different quality and licensing terms. GSM8K improves targeted arithmetic practice; it does not by itself establish general reasoning gains.
- **Hardware target:** Any CUDA GPU with **8 GB+ VRAM** (e.g. RTX 4060 Ti 8GB/16GB, 3060 Ti, 4070, 3090/4090). `train.py` and `instruct.py` auto-select `weight_dtype`, activation checkpointing, optimizer (`adamw`, `adamw8bit`, `adafactor`), and `torch.compile` based on detected VRAM and compute capability. The `775m` 8GB profile uses `bfloat16` weights/gradients, fused `F.rms_norm`, chunked FP32 cross-entropy, full activation checkpointing, and Adafactor (**4,572 tok/s** at **3.61 GB peak** on RTX 4060 Ti 8GB), while `350m` offers RoPE + 4:1 GQA at ~333M parameters for much faster runs.
- **Stop & Resume Across Days:** Press `Ctrl+C` (`SIGINT`), send `SIGTERM`, or create a `PAUSE` file in `--ckpt-dir` at any time. Both `train.py` and `instruct.py` finish the current optimizer step, save atomically to `last.pt` and `interrupt.pt` (including model, optimizer, scaler, step/epoch/batch cursor, and Python/NumPy/PyTorch/CUDA RNG states), and resume cleanly the next day with `--resume`.

## Repository Structure

```text
Lyra/
├── model.py              # Custom GPT architecture (RMSNorm, SwiGLU, QK-norm, residual scaling)
├── data.py               # Streaming pretraining data builder (crash-safe, zero-copy memmap)
├── train.py              # Pretraining loop with custom TUI dashboard and VRAM management
├── optim.py              # Shared AdamW / optional 8-bit optimizer factory
├── sft_data.py           # SFT corpus builder (normalizes schemas, applies loss masks)
├── instruct.py           # SFT training loop with bucketed batching
├── qlora_train.py        # 4-bit LoRA fine-tuning for pretrained HF models
├── qlora_chat.py         # Chat with a saved adapter on a CUDA GPU
├── requirements-qlora.txt # Optional QLoRA dependencies
├── chat.py               # Ollama-style terminal chat interface with live context gauges
├── generate.py           # One-shot text continuation for the base model
├── pretrain_test.py      # 9-prompt sanity check for the base model
├── tools/
│   ├── runtime.py        # Allow-listed, approval-gated Brave Search
│   └── export_release.py # Strips optimizer states, dedupes tied weights, exports safetensors
├── docs/
│   ├── architecture.md   # Deep-dive technical writeup and failure ledger
│   ├── index.html        # Interactive documentation site
│   ├── style.css
│   └── main.js
└── data/
    └── sft/
        └── aletheia_sft.jsonl # Small local Dutch/English persona and tool examples
```

## Run an existing release (inference only)

This optional path downloads already-trained weights for inference; it is not
part of the from-scratch training workflow below.

```bash
# Clone the repository
git clone https://huggingface.co/luka0x12/Lyra-326M-Instruct
cd Lyra-326M-Instruct

# Install dependencies
pip install torch sentencepiece safetensors numpy

# Start chatting
python chat.py --model path/to/Lyra-326M-Instruct
```

## Train Aletheia from scratch

`train.py` constructs the model with random weights; it does not load a
pretrained model. `--resume` restores only this trainer's compatible checkpoint.
`instruct.py` performs SFT on a pretraining checkpoint. The separate
`qlora_train.py` experiment loads a pretrained model and is not part of this
from-scratch path.

### Kubuntu / Linux setup (recommended for training)

Create a Python 3.12 virtual environment, install PyTorch for CUDA, and install dependencies from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Verify your GPU, VRAM, RAM, and recommended settings with the built-in doctor and benchmark (works even before downloading data):

```bash
python train.py --doctor
python train.py --preset 775m --bench
python train.py --preset 350m --bench
```

*(Optional) To include the gated `Vyber07/cyber-security` dataset, accept the terms on [Hugging Face](https://huggingface.co/datasets/Vyber07/cyber-security) and authenticate once:*

```bash
hf auth login   # or export HF_TOKEN=hf_...
```

### Custom datasets (kept out of git)

`.gitignore` excludes `datasets/`, `checkpoints/`, `release/`, `data/pretrain*/`, `data/custom*/`, and all `.bin`/`.pt`/`.safetensors`/`.jsonl` user data files (only the small starter files `data/sft/aletheia_sft.jsonl` and `data/sft/lyra_sft.jsonl` are tracked).

Place your own Dutch/English `.jsonl`, `.json`, `.txt`, `.md`, or `.parquet` files in e.g. `data/custom/` and pass them with `--custom`:

```bash
# Pretraining corpus with your custom dataset + default Dutch/English mix (interleaved & resumable)
python data.py --out data/pretrain --tokens 3e9 --custom data/custom

# Or include Vyber07/cyber-security in pretraining too (requires HF login)
python data.py --out data/pretrain --tokens 3e9 --custom data/custom --enable cybersecurity

# SFT corpus (automatically includes a capped Vyber07/cyber-security slice if HF-authenticated, plus your custom SFT)
python sft_data.py --pretrain-dir data/pretrain --block-size 512 --custom data/custom/my_sft.jsonl --custom-weight 3
```

### Pause mid-training & resume on another day

Both `data.py`, `train.py`, and `instruct.py` are designed to be stopped and resumed across days without losing progress or repeating data:

- **Pause anytime:** Press `Ctrl+C` once (or `touch checkpoints/aletheia-775m/PAUSE` from another terminal). Training finishes the current optimizer step, saves atomically (`.tmp` + rename) with full optimizer, scaler, step/epoch cursor, and RNG state, and exits cleanly. Periodic auto-saves also run every 15 minutes (`--save-minutes 15`).
- **Resume later:** Run the same command with `--resume` — it automatically picks the newest valid checkpoint (`interrupt.pt`, `last.pt`, or `best.pt`):

```bash
# Start training (auto-tunes batch size, checkpointing, dtype, and optimizer for any 8GB+ GPU)
python train.py --data-dir data/pretrain --preset 775m --tokens 3e9 --ckpt-dir checkpoints/aletheia-775m

# Stop with Ctrl+C, shut down Kubuntu, and continue days later:
python train.py --data-dir data/pretrain --preset 775m --tokens 3e9 --ckpt-dir checkpoints/aletheia-775m --resume
```

### Windows PowerShell setup

Use Python 3.12 (64-bit) for the broadest compatibility with the current
PyTorch/CUDA and optional `bitsandbytes` stack. Python 3.15 is the interpreter
that produced the reported missing-NumPy error; avoid it unless you have
verified that all required packages support it.

From the repository folder, first check whether Python 3.12 is installed:

```powershell
py -0p
```

If it is, create a project-local virtual environment and install dependencies
into it. Use `py -3.12 -m venv .venv`; `python venv` is not the command for
creating an environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install the PyTorch build for Windows and the CUDA option shown by the official
[PyTorch install selector](https://pytorch.org/get-started/locally/), then run:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy sentencepiece datasets tqdm safetensors bitsandbytes
.\.venv\Scripts\python.exe -c "import torch, numpy; print('torch', torch.__version__, 'CUDA available', torch.cuda.is_available())"
```

If Python 3.12 is not listed by `py -0p`, install Python 3.12 (64-bit) first.
All following Python commands should use `.\.venv\Scripts\python.exe` so
PowerShell does not fall back to the global interpreter.

Prepare the tokenizer and data, then benchmark before committing to a long run:

```powershell
.\.venv\Scripts\python.exe data.py --out data/pretrain --tokens 3e9
.\.venv\Scripts\python.exe train.py --data-dir data/pretrain --preset 775m --bench --no-compile
```

The `775m` preset is 37 layers, width 1280, and 20 attention heads (~773M
parameters with the 16K vocabulary). It defaults to `bfloat16` weights and
gradients (when supported), fused `F.rms_norm`, chunked cross-entropy, batch size 8,
accum steps 2, 512-token context, `--checkpoint full`, factored Adafactor, and no
sampling. Adafactor reduces matrix optimizer-state memory, while `bfloat16`
weights, `F.rms_norm`, and chunked cross-entropy cut model, gradient, and
activation VRAM down to **3.61 GB peak at batch 8** (`4,572 tok/s`).

After a successful preflight, use the fastest benchmark row that stays under
the memory reserve. On an RTX 4060 Ti 8 GB, `--batch-size 8 --checkpoint full`
(the default) hit **4,572 tok/s** at **3.61 GB** peak, and `--batch-size 4
--checkpoint selective` hit **4,530 tok/s** at **5.32 GB** peak:

```bash
.\.venv\Scripts\python.exe train.py --data-dir data\pretrain --preset 775m --block-size 512 --tokens 3e9 --batch-size 8 --accum-steps 2 --checkpoint full --optimizer adafactor --no-compile --ckpt-dir checkpoints\aletheia-775m
```

If that setting faces VRAM pressure from other desktop apps, use the default
`--batch-size 4 --checkpoint full` (~3.40 GB peak). Note that on a 22.06 TFLOPS
RTX 4060 Ti, 773M dense parameters require ~4.64 GFLOP/token (`6N`), so the
hardware compute ceiling is ~4.75k tok/s (10k tok/s is only reachable on smaller
presets like `medium` or on higher-TFLOPS GPUs).

### 32k-context training in under 300 hours (2-stage curriculum)

Because `775m` now uses RoPE (`rope_theta=500000.0`) and 5:1 GQA (`n_kv_head=4`),
you can train a **32k-context** model inside the 300-hour 8 GB budget using a
two-stage context curriculum (short-context pretraining followed by 32k
extension via `--resume`):

1. **Stage 1 (~2.7B tokens at `block_size=512`, ~165–170 hours at ~4.4k tok/s):**
   ```powershell
   .\.venv\Scripts\python.exe train.py --data-dir data\pretrain --preset 775m --block-size 512 --tokens 2.7e9 --no-compile --ckpt-dir checkpoints\aletheia-775m
   ```
2. **Stage 2 (~250M–300M tokens at `block_size=32768`, ~60–72 hours at ~1.2k tok/s):**
   For `block_size >= 8192`, `train.py` automatically enables full activation
   checkpointing, sequence-chunked `SwiGLU`, and pinned-CPU activation offloading
   (`--offload-activations`, **5.39 GB** torch peak VRAM at 32k), and `model.py`
   expands GQA K/V heads explicitly so PyTorch's Memory-Efficient SDPA kernel
   runs instead of the 80 GB Math fallback:
   ```powershell
   .\.venv\Scripts\python.exe train.py --data-dir data\pretrain --preset 775m --block-size 32768 --tokens 3e9 --resume --no-compile --ckpt-dir checkpoints\aletheia-775m
   ```

The 3B-token corpus alone uses roughly 12GB for token IDs and up to another
12GB for masks, in addition to dataset caches and tokenizer files. A 300-hour
budget must include data downloads, tokenization, training, evaluation, and
SFT. Measure end-to-end throughput and estimate the remaining time from a
representative sustained run; do not extrapolate from a brief warm-up or claim
the target is feasible before the benchmark.

## Optional efficiency features and research status

The trainer already combines several established techniques:

- **Attention:** `model.py` uses PyTorch scaled-dot-product attention. Compatible
  builds/devices may use Flash Attention or memory-efficient SDPA kernels; the
  math backend remains available as a fallback. This is not a newly invented
  attention mechanism.
- **Lower activation memory:** `--checkpoint none|selective|full` trades
  recomputation for activation storage. This can make a run fit, but may lower
  throughput.
- **Lower optimizer-state memory:** the 775M preset defaults to
  `--optimizer adafactor`, which factors matrix second-moment estimates. An
  alternative `--optimizer paged-adamw8bit` uses bitsandbytes when supported.
  Neither compresses model weights, gradients, or activations.
- **Factored optimizer-state memory:** `--optimizer adafactor` is an optional,
  built-in PyTorch Adafactor implementation (with a local fallback for older
  PyTorch). It disables `foreach` to avoid extra tensor-list memory. For matrix parameters
  it stores row and column second-moment estimates instead of one full-size
  estimate, but keeps full model weights and gradients. It has no first-moment
  momentum, so it may train differently or worse than AdamW; compare validation
  loss and task quality rather than assuming it is better.
- **Multi-GPU offload:** experimental `--strategy fsdp` can shard model state
  and offload work to host RAM in a supported distributed setup. This is not
  the same as DDP pooling two GPUs, and it has not been validated on the
  intended T4 setup.

`python train.py --bench` performs a local configuration sweep for batch sizes
1, 2, 4, and 8 with no, selective, and full activation checkpointing. It
reports throughput and peak allocated VRAM (stopping a checkpoint mode early if
it OOMs or spills past physical VRAM), then recommends the fastest tested
setting under a memory reserve. On an RTX 4060 Ti (8 GB) with `775m` and
`adafactor` (`--no-compile`), the full sweep measured:
- `batch 1, none`: 3,001 tok/s, 3.20 GB peak
- `batch 2, none`: 4,092 tok/s, 5.33 GB peak
- `batch 4, selective`: 4,530 tok/s, 5.32 GB peak
- `batch 4, full`: 4,141 tok/s, 3.39 GB peak
- `batch 8, full`: 4,572 tok/s, 3.61 GB peak (fastest under 7.19 GB)

Accordingly, this repository does **not** claim a novel attention mechanism,
an invented optimizer, a proven improvement over established methods, or a
published reproducible benchmark supporting such a discovery. To make that
claim, compare against a baseline with the same model, data, token count,
precision, hardware, software versions, and warm-up/measurement protocol, and
publish the raw measurements and configuration.

For a fair initial optimizer comparison on the current smoke corpus, run the
same benchmark once with each optimizer:

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data\pretrain-smoke --preset medium --block-size 512 --optimizer adamw --bench --no-compile
.\.venv\Scripts\python.exe train.py --data-dir data\pretrain-smoke --preset medium --block-size 512 --optimizer adafactor --bench --no-compile
```

Compare the same batch/checkpoint rows, not just each sweep's winning
configuration. The benchmark measures speed and allocated memory only; compare
training loss and fixed validation loss in separate short training runs before
choosing an optimizer for the 775M model.

Build the SFT set using the same tokenizer and context, then fine-tune the
pretraining checkpoint:

```bash
python sft_data.py --pretrain-dir data/pretrain --block-size 512
python instruct.py --data-dir data/sft --base checkpoints/aletheia-775m/best.pt --ckpt-dir checkpoints/aletheia-sft
```

The SFT builder includes the GSM8K training split with concise worked-solution
prompts. To measure arithmetic reasoning without evaluating on training data,
run the local checkpoint against GSM8K's untouched test split:

```powershell
.\.venv\Scripts\python.exe eval_gsm8k.py --checkpoint checkpoints\aletheia-sft\best.pt --tokenizer data\sft\tok.model
```

Use the same test command and decoding settings when comparing checkpoints.
This score measures grade-school math only; it is not a general reasoning score.

Audit the licenses and quality of every enabled source before distributing
weights. In particular, the Dutch Alpaca source is CC-BY-NC-4.0; downstream
commercial use may be restricted. Dataset source metadata and notes are written
to the SFT `meta.json`.

For two CUDA GPUs on a Linux/NCCL setup, `train.py` supports distributed data
parallel training. It uses both cards for each step, selects BF16 when the
hardware supports it, and falls back to scaled FP16 on T4 GPUs. Benchmark each
card separately first, then launch with `torchrun`, for example:

```bash
torchrun --standalone --nproc_per_node=2 train.py --data-dir data/pretrain --preset medium --block-size 1024 --tokens 6e9 --batch-size 1 --accum-steps 8 --checkpoint selective --no-compile --ckpt-dir checkpoints/two-t4
```

The `--strategy fsdp` mode shards model states across both GPUs and offloads
parameters/optimizer work to host RAM, trading a lot of speed for lower VRAM.
Try a one-step 2B smoke test first, with short context and sampling disabled:

```bash
torchrun --standalone --nproc_per_node=2 train.py --strategy fsdp --preset 2b --block-size 256 --max-steps 1 --batch-size 1 --accum-steps 1 --checkpoint full --eval-every 1 --eval-batches 1 --sample-tokens 0 --ckpt-dir checkpoints/fsdp-2b-smoke
```

This is experimental and requires Linux, NCCL-enabled PyTorch, two visible
CUDA GPUs, sufficient host RAM, and about 8 GB of disk for each full FP32
checkpoint (the smoke test writes `last.pt` and `best.pt`).
FSDP checkpoints save model weights but not AdamW moments; `--resume` restores
weights and resets the optimizer. Test a few steps and monitor both GPU and host
memory before any long run. Two T4s still do not make 128K training practical:
long-context attention is prohibitively expensive, and FSDP does not make the
compute cheaper. Training a 2B model from scratch also needs far more compute
and curated data than a short smoke test; no performance against other 2B
models is guaranteed.

`instruct.py` also supports the same experimental FSDP/CPU-offload path for
supervised fine-tuning a base checkpoint. Build masked SFT data with a block
size matching the base checkpoint (256 for the short-context smoke checkpoint),
for example `python sft_data.py --block-size 256`, then run:

```bash
torchrun --standalone --nproc_per_node=2 instruct.py --strategy fsdp --data-dir data/sft --base checkpoints/fsdp-2b-smoke/best.pt --max-steps 1 --no-compile --ckpt-dir checkpoints/fsdp-sft-smoke
```

FSDP SFT defaults to 256 micro-tokens, one accumulation step, and no generated
sample probes to keep the initial test conservative. Its checkpoints contain
full model weights but omit AdamW moments; resuming resets the optimizer. This
path has not been runtime-verified on T4s here. A 2B smoke run writes `best`,
`last`, and `final` full checkpoints, so budget roughly 24 GB of free disk.

This is genuinely scratch training, but it does not promise a competitive
general-purpose model. Dutch web text provides language exposure, not
high-quality Dutch assistant behavior. SFT data is also limited and partly
synthetic. For permissioned web search, install a compatible runtime
environment, set `BRAVE_SEARCH_API_KEY`, then opt in explicitly:

```bash
python chat.py --model path/to/aletheia-instruct --web-search
```

Each search query is displayed and must be approved before it is sent to Brave.
Only the allow-listed `web_search` tool is executable; the client does not run
arbitrary model-generated code or functions. Without `--web-search`, the chat
client does not execute tools.

## Optional pretrained-model adapter experiment

`qlora_train.py` is separate from Aletheia's scratch path: it loads a pretrained
model and trains LoRA adapters. It is included only as an alternative
experiment, not as the way to build Aletheia from scratch. It defaults to
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and targets a 2K training
window on 8 GB; 128K-context training is not realistic on this hardware.

Its dependencies and example usage are documented here for users who
specifically want an adapter: install the optional dependencies from
`requirements-qlora.txt`, then pass a curated JSONL file or `--hf-dataset`
sources. The adapter does not replace the base model and does not provide a
tool execution runtime.

## Experimental scaling: ~2B and long context

The `2b` preset uses 28 layers, width 2,560, 20 query heads, and 5 key/value
heads (grouped-query attention), for approximately 1.99B parameters with the
default 16K vocabulary. It uses RoPE rather than learned position embeddings,
so `--block-size 131072` is representable without allocating a 128K-by-width
position-embedding table. The legacy presets and checkpoints keep learned
positions by default.

For example, after preparing token data with the matching vocabulary, an
experimental run can be configured with:

```bash
python train.py --preset 2b --block-size 131072 --batch-size 1 --accum-steps 1 --checkpoint full --no-compile
```

This is an architecture/configuration path, not a promise that it fits on the
original 8 GB RTX 3060 Ti. The trainer is single-process, keeps optimizer state
on the training device, and full 128K attention has substantial compute and
activation costs. Use appropriately provisioned hardware and validate a short
run before committing to a long one. The data builder currently targets only
3B tokens by default, which is not an adequate pretraining corpus for a
well-trained 2B model; substantially more varied, licensed data is needed.
SFT data can use the same context by
building it with `sft_data.py --block-size 131072`; SFT still requires a base
checkpoint trained with that context and tokenizer.

The current data mix prioritizes Dutch text and includes a small Python-Edu
share; it cannot guarantee strong Dutch or coding performance. The SFT
normalizer serializes OpenAI-style `tool_calls` and tool results into explicit
`<tool_call>` and `<tool_result>` markers. The runtime can execute only approved
Brave web searches. Search requires an API key and a per-query user approval;
other generated tools are refused. Tool reliability still needs curated
examples and task-specific evaluation.

## The Failure Ledger

Building a training pipeline from scratch on constrained hardware means hitting every edge case in PyTorch. The `docs/architecture.md` file contains a detailed ledger of the 9 major bugs encountered during this project, including:

1. **The 8x Loss Illusion:** The dashboard displayed a loss of 35.2 because the GPU accumulator summed micro-steps but the readout only divided by optimizer steps. The model was fine; the math in the UI was wrong.
2. **The Resume Rewind:** `best.pt` only saved when validation improved. Restarting with `--resume` loaded a checkpoint from 20,000 steps ago, silently throwing away 10 hours of compute. Fixed by introducing a separate `last.pt` progress tracker.
3. **CUDAGraph Collisions:** `torch.compile(mode="max-autotune")` enables CUDA graphs, which require static memory addresses. Combined with gradient accumulation and `set_to_none=True`, the backward pass allocated new gradient tensors inside the captured graph, causing instant OOM crashes.
4. **The "Drunk" Base Model:** At 1.5B tokens, the base model output pure semantic drift (e.g., claiming the capital of France was Luxembourg). This wasn't a bug; it was the expected intermediate state of a model that had learned syntax but not yet bound sparse factual entities.

## License

- **Code:** Apache-2.0. Use it, fork it, build your own.
- **Weights:** The historical Lyra releases retain their published license. For new Aletheia weights, review the license and terms for every enabled source before redistribution or commercial use; the included Dutch Alpaca source is CC-BY-NC-4.0.
- **Custom SFT Data (`data/sft/aletheia_sft.jsonl`):** This small local file has no separate license declaration in the repository. Do not assume it is public domain.
