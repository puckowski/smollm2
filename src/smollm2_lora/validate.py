import argparse
import gc
from pathlib import Path

import torch

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.modeling import (
    complete_chat,
    load_base_model,
    load_model_with_adapter,
    load_tokenizer,
)

VALIDATION_PROMPTS = [
    "My order AC-1042 arrived with a cracked mug. What should I do?",
    "I was charged twice for order AC-2091.",
    "Can I change the shipping address for order AC-3022 after placing it?",
]
SYSTEM_PROMPT = "You are Acme's concise customer support assistant."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare base and LoRA chat completions.")
    parser.add_argument("--adapter", default="outputs/smollm2-support-lora")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", default="outputs/validation.md")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def generate_all(model, tokenizer, max_new_tokens: int) -> list[str]:
    return [
        complete_chat(
            model,
            tokenizer,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_new_tokens=max_new_tokens,
        )
        for prompt in VALIDATION_PROMPTS
    ]


def main() -> None:
    args = parse_args()
    adapter_path = Path(args.adapter)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")

    tokenizer = load_tokenizer(args.model_id)
    base_model = load_base_model(args.model_id)
    base_completions = generate_all(base_model, tokenizer, args.max_new_tokens)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    tuned_model = load_model_with_adapter(adapter_path, args.model_id)
    tuned_completions = generate_all(tuned_model, tokenizer, args.max_new_tokens)

    sections = ["# SmolLM2 LoRA validation", ""]
    for prompt, base, tuned in zip(VALIDATION_PROMPTS, base_completions, tuned_completions):
        sections.extend(
            [
                f"## Prompt: {prompt}",
                "",
                "### Base model",
                base,
                "",
                "### LoRA model",
                tuned,
                "",
            ]
        )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Comparison written to {output_path}")


if __name__ == "__main__":
    main()
