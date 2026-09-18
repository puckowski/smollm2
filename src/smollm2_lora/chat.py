import argparse

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.modeling import (
    complete_chat,
    load_merged_model,
    load_model_with_adapter,
    load_tokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a chat completion with a LoRA adapter or merged model.")
    parser.add_argument("prompt")
    parser.add_argument("--adapter", default="outputs/smollm2-support-lora")
    parser.add_argument("--model-path", help="Path to a standalone merged model directory.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Force FP16 inference instead of BF16 when the GPU supports BF16.",
    )
    parser.add_argument("--system", default="You are Acme's concise customer support assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument(
        "--ascii-only",
        action="store_true",
        help="Suppress non-ASCII tokens when generating code trained on an ASCII-only corpus.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer_source = args.model_path or args.model_id
    tokenizer = load_tokenizer(tokenizer_source)
    model = (
        load_merged_model(args.model_path, fp16=args.fp16)
        if args.model_path
        else load_model_with_adapter(args.adapter, args.model_id, fp16=args.fp16)
    )
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    print(
        complete_chat(
            model,
            tokenizer,
            messages,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            num_beams=args.num_beams,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            ascii_only=args.ascii_only,
        )
    )


if __name__ == "__main__":
    main()
