"""Chat with a saved QLoRA adapter on a CUDA GPU."""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def prompt_ids(tokenizer, messages, max_prompt_tokens, enable_thinking):
    while True:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        if len(ids) <= max_prompt_tokens:
            return ids

        first_turn = 1 if messages and messages[0]["role"] == "system" else 0
        if len(messages) - first_turn > 1:
            del messages[first_turn:first_turn + 2]
            continue

        user = messages[-1]
        content_ids = tokenizer.encode(user["content"], add_special_tokens=False)
        lo, hi, best = 0, len(content_ids), None
        while lo <= hi:
            keep = (lo + hi) // 2
            user["content"] = tokenizer.decode(content_ids[-keep:]) if keep else ""
            candidate = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if len(candidate) <= max_prompt_tokens:
                best = (user["content"], candidate)
                lo = keep + 1
            else:
                hi = keep - 1
        if best is None:
            raise ValueError("system prompt and chat template exceed the available context")
        user["content"], ids = best
        return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default="adapters/lyra-qlora")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--thinking", action="store_true",
                        help="enable the model's reasoning-mode chat template")
    args = parser.parse_args()
    if args.context < 32 or args.max_new_tokens < 1 or args.max_new_tokens >= args.context:
        parser.error("--context must be >= 32 and max-new-tokens must be positive and smaller")
    if args.temperature < 0 or not 0 <= args.top_p <= 1:
        parser.error("--temperature must be non-negative and --top-p must be in [0, 1]")
    if not torch.cuda.is_available():
        parser.error("4-bit adapter inference requires a CUDA GPU")

    compute_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                     else torch.float16)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, use_fast=True)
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
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    max_context = getattr(model.config, "max_position_embeddings", args.context)
    if args.context > max_context:
        parser.error(f"--context {args.context} exceeds model context {max_context}")

    messages = []
    print("Lyra QLoRA chat · /reset clears history · /exit quits")
    while True:
        try:
            text = input("\nyou › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if text == "/reset":
            messages.clear()
            print("history cleared")
            continue
        if not text:
            continue

        messages.append({"role": "user", "content": text})
        ids = prompt_ids(
            tokenizer, messages, args.context - args.max_new_tokens, args.thinking
        )
        if not ids:
            print("prompt is empty after context trimming")
            messages.pop()
            continue
        input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
        attention_mask = torch.ones_like(input_ids)
        do_sample = args.temperature > 0
        generation_args = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
        if do_sample:
            generation_args.update(temperature=args.temperature, top_p=args.top_p)
        with torch.inference_mode():
            output = model.generate(**generation_args)
        answer = tokenizer.decode(
            output[0, input_ids.shape[1]:], skip_special_tokens=False
        ).strip()
        print(f"lyra › {answer}")
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
