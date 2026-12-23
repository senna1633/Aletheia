"""Memory-conscious QLoRA fine-tuning for a pretrained causal language model."""
import argparse
import json
import math
from pathlib import Path

import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


def normalize_messages(row):
    messages = row.get("messages") or row.get("conversations") or row.get("conversation")
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError as exc:
            raise ValueError("conversation/messages must be a JSON-encoded list") from exc
    if isinstance(messages, list):
        normalized = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role") or message.get("from")
            content = (message.get("content") or message.get("value")
                       or message.get("text") or "")
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "bot"):
                role = "assistant"
            elif role == "function":
                role = "tool"
            if role in ("system", "user", "assistant", "tool", "function"):
                item = {"role": role, "content": content or ""}
                for key in ("tool_calls", "tool_call_id", "name"):
                    if key in message:
                        item[key] = message[key]
                if role == "assistant" and "function_call" in message and "tool_calls" not in item:
                    item["tool_calls"] = [{
                        "type": "function",
                        "function": message["function_call"],
                    }]
                normalized.append(item)
        if any(m["role"] == "assistant" for m in normalized):
            return normalized

    prompt = row.get("prompt") or row.get("instruction") or row.get("question") or row.get("query")
    answer = row.get("completion") or row.get("output") or row.get("response") or row.get("answer")
    extra = row.get("input")
    if extra and prompt and extra != prompt:
        prompt = f"{prompt}\n\n{extra}"
    if prompt is not None and answer is not None:
        return [
            {"role": "user", "content": str(prompt)},
            {"role": "assistant", "content": str(answer)},
        ]
    return None


def normalize_example(row):
    row = {str(key).lower(): value for key, value in row.items()}
    messages = normalize_messages(row)
    if messages is None:
        return None
    tools = row.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    if tools is None and isinstance(row.get("functions"), list):
        tools = [{"type": "function", "function": fn} for fn in row["functions"]]
    return {"messages": messages, "tools": tools}


def encode_example(row, tokenizer, max_seq_len, enable_thinking):
    example = (json.loads(row["conversation_json"])
               if "conversation_json" in row else normalize_example(row))
    if example is None:
        return {"input_ids": [], "labels": [], "length": 0}
    messages = example["messages"]

    template_options = {"enable_thinking": enable_thinking}
    if example.get("tools"):
        template_options["tools"] = example["tools"]
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, **template_options
    )
    labels = [-100] * len(input_ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(
            messages[:i], tokenize=True, add_generation_prompt=True, **template_options
        )
        completed = tokenizer.apply_chat_template(
            messages[:i + 1], tokenize=True, add_generation_prompt=False,
            **template_options
        )
        if completed[:len(prefix)] != prefix:
            raise ValueError(
                "The tokenizer chat template does not produce a stable assistant "
                "generation prefix; use a compatible model/tokenizer template."
            )
        for position in range(len(prefix), len(completed)):
            labels[position] = completed[position]

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[-max_seq_len:]
        labels = labels[-max_seq_len:]

    if not any(label != -100 for label in labels):
        return {"input_ids": [], "labels": [], "length": 0}
    return {"input_ids": input_ids, "labels": labels, "length": len(input_ids)}


class CausalCollator:
    def __init__(self, pad_token_id, multiple=8):
        self.pad_token_id = pad_token_id
        self.multiple = multiple

    def __call__(self, examples):
        width = max(len(row["input_ids"]) for row in examples)
        width = ((width + self.multiple - 1) // self.multiple) * self.multiple
        input_ids = torch.full((len(examples), width), self.pad_token_id, dtype=torch.long)
        labels = torch.full((len(examples), width), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
        for i, row in enumerate(examples):
            n = len(row["input_ids"])
            input_ids[i, :n] = torch.tensor(row["input_ids"], dtype=torch.long)
            labels[i, :n] = torch.tensor(row["labels"], dtype=torch.long)
            attention_mask[i, :n] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B",
                        help="pretrained HF causal model; fine-tunes adapters, not weights")
    parser.add_argument("--train-file", default=None,
                        help="local JSONL messages file; defaults to Lyra's small custom set")
    parser.add_argument("--hf-dataset", action="append", default=[], metavar="REPO[:CONFIG]",
                        help="additional HF dataset; may be repeated, loaded from its train split")
    parser.add_argument("--max-samples-per-dataset", type=int, default=50000,
                        help="cap each HF dataset download; 0 loads its full train split")
    parser.add_argument("--output-dir", default="adapters/lyra-qlora")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--enable-thinking", action="store_true",
                        help="train using the tokenizer's reasoning-mode chat template")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_seq_len < 16 or args.max_seq_len % 8:
        parser.error("--max-seq-len must be at least 16 and divisible by 8")
    if args.batch_size < 1 or args.grad_accum < 1:
        parser.error("--batch-size and --grad-accum must be positive")
    if args.epochs <= 0 or args.learning_rate <= 0:
        parser.error("--epochs and --learning-rate must be positive")
    if args.lora_rank < 1 or args.lora_alpha < 1:
        parser.error("--lora-rank and --lora-alpha must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 (epoch-based) or a positive integer")
    if args.max_samples_per_dataset < 0:
        parser.error("--max-samples-per-dataset cannot be negative")
    if args.logging_steps < 1 or args.save_steps < 1:
        parser.error("--logging-steps and --save-steps must be positive")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if not torch.cuda.is_available():
        parser.error("4-bit QLoRA requires a CUDA GPU; this trainer targets 8 GB cards")

    train_path = Path(args.train_file) if args.train_file else None
    dataset_parts = []
    if train_path is not None:
        if not train_path.is_file():
            parser.error(f"training JSONL file not found: {train_path}")
        dataset_parts.append(load_dataset("json", data_files=str(train_path), split="train"))
    elif not args.hf_dataset:
        default_path = Path("data/sft/lyra_sft.jsonl")
        if not default_path.is_file():
            parser.error(f"default training JSONL file not found: {default_path}")
        dataset_parts.append(load_dataset("json", data_files=str(default_path), split="train"))

    for spec in args.hf_dataset:
        repo, separator, config = spec.partition(":")
        if not repo or (separator and not config):
            parser.error(f"invalid --hf-dataset value: {spec!r}; expected REPO[:CONFIG]")
        split = ("train" if args.max_samples_per_dataset == 0
                 else f"train[:{args.max_samples_per_dataset}]")
        dataset_parts.append(load_dataset(
            repo, name=config or None, split=split, trust_remote_code=False
        ))
    if not dataset_parts:
        parser.error("provide a local --train-file or at least one --hf-dataset")

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(f"[qlora] GPU {torch.cuda.get_device_name(0)} · "
          f"{total_bytes / 1e9:.1f} GB total · {free_bytes / 1e9:.1f} GB free")
    if total_bytes > 10_000_000_000:
        print("[qlora] note: this run is configured for small-GPU QLoRA; "
              "the detected GPU has more than 8 GB")

    compute_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                     else torch.float16)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.chat_template:
        parser.error(f"{args.model} does not provide a chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            parser.error("tokenizer must define either a pad token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model_context = getattr(model.config, "max_position_embeddings", None)
    if model_context and args.max_seq_len > model_context:
        parser.error(
            f"--max-seq-len {args.max_seq_len} exceeds model context {model_context}; "
            "use a supported context length or a model configured for long context"
        )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    normalized_parts = []
    for part in dataset_parts:
        normalized_parts.append(part.map(
            lambda row: {
                "conversation_json": json.dumps(
                    normalize_example(row), ensure_ascii=False
                )
            },
            remove_columns=part.column_names,
            desc="Normalizing messages",
        ))
    dataset = (normalized_parts[0] if len(normalized_parts) == 1
               else concatenate_datasets(normalized_parts))
    if not len(dataset):
        parser.error("the selected training dataset(s) are empty")
    encoded = dataset.map(
        lambda row: encode_example(
            row, tokenizer, args.max_seq_len, args.enable_thinking
        ),
        remove_columns=dataset.column_names,
        desc="Tokenizing assistant targets",
    )
    encoded = encoded.filter(lambda row: row["length"] > 0, desc="Filtering empty targets")
    if not len(encoded):
        parser.error("no assistant targets found; check the JSONL message schema")
    eval_dataset = None
    if len(encoded) >= 20:
        split = encoded.train_test_split(test_size=0.02, seed=1337)
        encoded, eval_dataset = split["train"], split["test"]
    steps_per_epoch = math.ceil(
        len(encoded) / (args.batch_size * args.grad_accum)
    )
    expected_steps = (args.max_steps if args.max_steps > 0 else
                      math.ceil(steps_per_epoch * args.epochs))
    save_steps = min(args.save_steps, max(1, expected_steps))

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=True,
        length_column_name="length",
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=save_steps if eval_dataset is not None else None,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="eval_loss" if eval_dataset is not None else None,
        report_to="none",
        seed=1337,
        data_seed=1337,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded,
        eval_dataset=eval_dataset,
        data_collator=CausalCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[qlora] saved adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
