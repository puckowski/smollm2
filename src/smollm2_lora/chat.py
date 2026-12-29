import argparse

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.adaptive_branching import (
    add_adaptive_branching_argument,
    validate_adaptive_branching_arguments,
)
from smollm2_lora.beam_patience import add_beam_patience_argument, validate_beam_patience_arguments
from smollm2_lora.beam_sampling import add_beam_sampling_arguments, resolve_beam_sampling_arguments
from smollm2_lora.lookahead import add_lookahead_argument, validate_lookahead_arguments
from smollm2_lora.modeling import (
    add_threejs_html_prefix_argument,
    complete_chat,
    load_merged_model,
    load_model_with_adapter,
    load_tokenizer,
    lora_strength,
    resolve_response_prefix,
    set_lora_strength,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a chat completion with a LoRA adapter or merged model.")
    parser.add_argument("prompt")
    parser.add_argument("--adapter", default="outputs/smollm2-support-lora")
    parser.add_argument("--model-path", help="Path to a standalone merged model directory.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--lora-strength", type=lora_strength, default=1.0,
                        help="Multiplier for the unmerged LoRA contribution (default: 1).")
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Force FP16 inference instead of BF16 when the GPU supports BF16.",
    )
    parser.add_argument("--system", default="You are Acme's concise customer support assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    add_beam_sampling_arguments(parser, default_beams=1)
    add_beam_patience_argument(parser)
    add_lookahead_argument(parser)
    add_adaptive_branching_argument(parser)
    add_threejs_html_prefix_argument(parser)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument(
        "--ascii-only",
        action="store_true",
        help="Suppress non-ASCII tokens when generating code trained on an ASCII-only corpus.",
    )
    args = parser.parse_args()
    resolve_beam_sampling_arguments(parser, args)
    validate_lookahead_arguments(parser, args)
    validate_adaptive_branching_arguments(parser, args)
    validate_beam_patience_arguments(parser, args)
    if args.model_path and args.lora_strength != 1.0:
        parser.error("--lora-strength requires an unmerged adapter, not --model-path.")
    return args


def main() -> None:
    args = parse_args()
    tokenizer_source = args.model_path or args.model_id
    tokenizer = load_tokenizer(tokenizer_source)
    model = (
        load_merged_model(args.model_path, fp16=args.fp16)
        if args.model_path
        else load_model_with_adapter(args.adapter, args.model_id, fp16=args.fp16)
    )
    if args.lora_strength != 1.0:
        set_lora_strength(model, args.lora_strength)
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
            reasoning_prefix=resolve_response_prefix(args),
            multi_token_lookahead=args.multi_token_lookahead,
            entropy_adaptive_branching=args.entropy_adaptive_branching,
            beam_patience=args.beam_patience,
            beam_early_stopping_never=args.beam_early_stopping_never,
        )
    )


if __name__ == "__main__":
    main()
