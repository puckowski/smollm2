import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.adaptive_branching import (
    add_adaptive_branching_argument,
    validate_adaptive_branching_arguments,
)
from smollm2_lora.beam_patience import add_beam_patience_argument, validate_beam_patience_arguments
from smollm2_lora.beam_sampling import add_beam_sampling_arguments, resolve_beam_sampling_arguments
from smollm2_lora.browser_reward import (
    BrowserRewardScorer,
    RewardBreakdown,
    extract_html,
    javascript_correctness_reward,
)
from smollm2_lora.constrained_plan import (
    add_constrained_plan_argument,
    validate_constrained_plan_argument,
)
from smollm2_lora.lookahead import add_lookahead_argument, validate_lookahead_arguments
from smollm2_lora.looped_inference import (
    add_loop_arguments,
    enable_decoder_loop,
    validate_loop_arguments,
)
from smollm2_lora.modeling import (
    add_threejs_html_prefix_argument,
    append_system_instruction,
    complete_chat_candidates,
    load_base_model,
    load_merged_model,
    load_model_with_adapter,
    load_tokenizer,
    lora_strength,
    repetition_penalty_value,
    resolve_response_prefix,
    set_lora_strength,
    validate_contrastive_arguments,
    validate_reasoning_prefix_arguments,
    validate_reasoning_temperature,
)
from smollm2_lora.reasoning import SYSTEM as REASONING_SYSTEM
from smollm2_lora.reasoning import complete_budgeted_chat, load_stacked_model
from smollm2_lora.robust_scoring import add_robust_scoring_argument, robust_sample_passes
from smollm2_lora.threejs_prompts import SYSTEM_PROMPT
from smollm2_lora.verifier_beam import (
    BeamVerifier,
    add_verifier_beam_arguments,
    completed_page,
    validate_verifier_beam_arguments,
)

EVAL_PROMPTS = (
    "Create a standalone Three.js index.html demonstrating rotating cubes with lighting.",
    "Create a standalone Three.js index.html demonstrating WASD movement with delta time.",
    "Create a standalone interactive Three.js index.html demonstrating click targets.",
    "Create a standalone interactive Three.js index.html demonstrating raycast hover color.",
    (
        "Create a standalone Three.js Minecraft-style pointer-events example for breaking "
        "and placing grid-snapped blocks."
    ),
    "Create a standalone Three.js mini-game learning example for maze exit.",
    "Create a standalone Three.js mini-game learning example for platform coins.",
    "Create a standalone Three.js index.html combining racer checkpoints.",
    "Create a standalone Three.js index.html demonstrating camera perspective.",
    "Create a standalone Three.js index.html demonstrating camera orthographic.",
    "Create a standalone Three.js index.html demonstrating terrain.",
    "Create a standalone Three.js index.html demonstrating textures.",
    "Create a standalone Three.js index.html demonstrating shadows.",
    "Create a standalone Three.js index.html demonstrating pointer lock.",
    "Create a standalone Three.js index.html demonstrating third person.",
    "Create a standalone Three.js index.html demonstrating orbit.",
    "Create a standalone Three.js index.html demonstrating renderer basic.",
    "Create a standalone Three.js index.html demonstrating resize camera.",
    "Create a standalone Three.js index.html demonstrating resize pixel ratio.",
    "Create a standalone Three.js index.html demonstrating cubes.",
    "Create a standalone Three.js index.html demonstrating spheres.",
    "Create a standalone Three.js index.html demonstrating colors.",
    "Create a standalone Three.js index.html demonstrating transparency.",
    "Create a standalone Three.js index.html demonstrating ambient.",
)


def sample_passes(result: RewardBreakdown, *, robust_scoring: bool = False) -> bool:
    if robust_scoring:
        return robust_sample_passes(result)
    return (
        javascript_correctness_reward(result) == 1
        and result.visual == 1
        and result.requirements == 1
        and result.quality == 1
    )


def select_best_candidate(
    scored: list[tuple[str, RewardBreakdown]],
) -> tuple[str, RewardBreakdown]:
    return max(
        scored,
        key=lambda item: (
            not item[1].syntax_failure,
            not item[1].runtime_exception,
            item[1].reward,
        ),
    )


def summarize_results(samples: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(samples)
    if count == 0:
        raise ValueError("At least one evaluation sample is required.")

    metric_names = (
        "syntax_failure",
        "runtime_exception",
        "early_runtime_exception",
        "blank_canvas",
        "missing_core_behavior",
        "complete_document",
        "ascii_only",
    )
    passed = sum(bool(sample["passed"]) for sample in samples)
    return {
        "sample_count": count,
        "passed": passed,
        "pass_rate": passed / count,
        "syntax_error_rate": sum(sample["syntax_failure"] for sample in samples) / count,
        "runtime_error_rate": sum(sample["runtime_exception"] for sample in samples) / count,
        "mean_browser_reward": sum(sample["reward"] for sample in samples) / count,
        "mean_javascript_reward": sum(sample["javascript_reward"] for sample in samples)
        / count,
        "rates": {
            name: sum(bool(sample[name]) for sample in samples) / count
            for name in metric_names
        },
    }


def load_prompts(path: Path | None) -> list[str]:
    if path is None:
        return list(EVAL_PROMPTS)
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = [prompt for prompt in prompts if prompt]
    if not prompts:
        raise ValueError(f"Prompt file is empty: {path}")
    return prompts


def evaluation_html(completion: str) -> str:
    html = extract_html(completion)
    if html.lstrip().startswith("Plan:"):
        parts = re.split(r"(?m)^HTML:[ \t]*(?:\r?\n)?", html, maxsplit=1)
        candidate = parts[-1]
        document = re.search(
            r"(?im)(?:^[ \t]*|\bHTML:[ \t]*)(?=<!doctype[ \t]+html\b|<html\b)",
            candidate,
        )
        if document is not None:
            return candidate[document.end():].strip()
        return candidate.strip()
    return html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and browser-evaluate held-out Three.js completions."
    )
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--adapter", default="outputs/train-three-lora-overfit-long")
    model.add_argument("--model-path", help="Path to a standalone merged model directory.")
    model.add_argument("--base", action="store_true", help="Evaluate the untouched base model.")
    parser.add_argument("--reasoning-adapter", help="Reasoning adapter to stack with --adapter.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--lora-strength", type=lora_strength, default=1.0,
                        help="Multiplier for the coding LoRA contribution (default: 1).")
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        help="Force FP16 inference instead of BF16 when the GPU supports BF16.",
    )
    parser.add_argument(
        "--base-fp16",
        action="store_true",
        help="Load unquantized FP16 base weights instead of the default 4-bit base.",
    )
    parser.add_argument("--prompts", type=Path, help="Optional UTF-8 file with one prompt per line.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threejs-eval"))
    parser.add_argument("--system", help="Override the model's evaluation system instruction.")
    parser.add_argument("--supplemental-system",
                        help="Append instructions to the default or overridden system prompt.")
    parser.add_argument(
        "--supplemental-user",
        help="Append guidance to each user prompt without changing the scoring prompt.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1572)
    add_loop_arguments(parser)
    add_constrained_plan_argument(parser)
    add_verifier_beam_arguments(parser)
    add_lookahead_argument(parser)
    add_adaptive_branching_argument(parser)
    parser.add_argument("--adapter-contrastive", action="store_true",
                        help="Contrast adapter and base logits during greedy decoding.")
    parser.add_argument("--thinking-budget", type=int, default=None,
                        help="Maximum plan tokens; use only the coding adapter for the answer.")
    parser.add_argument("--reasoning-prefix", help="Start the assistant response with this exact text.")
    add_threejs_html_prefix_argument(parser)
    add_beam_sampling_arguments(parser, default_beams=4)
    parser.add_argument("--reasoning-temperature", type=float, default=None,
                        help="Sampling temperature before the HTML section (default: --temperature).")
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--repetition-penalty", type=repetition_penalty_value,
                        help="Repetition penalty (default: 1.0 for standard generation).")
    add_beam_patience_argument(parser)
    parser.add_argument("--ascii-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    add_robust_scoring_argument(parser)
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    parser.add_argument("--max-syntax-error-rate", type=float, default=1.0)
    args = parser.parse_args()
    resolve_beam_sampling_arguments(parser, args)
    validate_loop_arguments(parser, args)
    validate_constrained_plan_argument(parser, args)
    validate_reasoning_prefix_arguments(parser, args)
    validate_verifier_beam_arguments(parser, args)
    validate_contrastive_arguments(parser, args)
    validate_lookahead_arguments(parser, args)
    validate_adaptive_branching_arguments(parser, args)
    validate_beam_patience_arguments(parser, args)
    if args.lora_strength != 1.0 and (args.base or args.model_path):
        parser.error("--lora-strength requires an unmerged adapter, not --base or --model-path.")
    if args.base_fp16:
        if args.fp16 is False:
            parser.error("--base-fp16 cannot be combined with --no-fp16.")
        args.fp16 = True
    if args.reasoning_adapter and (args.base or args.model_path):
        parser.error("--reasoning-adapter requires a coding --adapter, not --base or --model-path.")
    if args.thinking_budget is not None:
        if not args.reasoning_adapter:
            parser.error("--thinking-budget requires --reasoning-adapter.")
        if args.thinking_budget < 0 or args.thinking_budget >= args.max_new_tokens:
            parser.error("--thinking-budget must be non-negative and less than --max-new-tokens.")
        if args.num_beams != 1 or args.num_candidates != 1:
            parser.error("--thinking-budget requires --num-beams 1 and --num-candidates 1.")
    try:
        validate_reasoning_temperature(args.temperature, args.reasoning_temperature, args.num_beams)
        if args.thinking_budget is not None and args.reasoning_temperature is None:
            validate_reasoning_temperature(args.temperature, args.temperature, args.num_beams)
    except ValueError as exc:
        parser.error(str(exc))
    if args.system is None:
        args.system = REASONING_SYSTEM if args.reasoning_adapter else SYSTEM_PROMPT
    args.system = append_system_instruction(args.system, args.supplemental_system)
    return args


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_source = args.model_path or args.model_id
    tokenizer = load_tokenizer(tokenizer_source)
    if args.base:
        model = load_base_model(args.model_id, fp16=args.fp16, base_fp16=args.base_fp16)
    elif args.model_path:
        model = load_merged_model(args.model_path, fp16=args.fp16, base_fp16=args.base_fp16)
    elif args.reasoning_adapter:
        model = load_stacked_model(
            args.adapter, args.model_id, training=False,
            reasoning_adapter=args.reasoning_adapter, fp16=bool(args.fp16),
            base_fp16=args.base_fp16,
        )
        model.eval()
    else:
        model = load_model_with_adapter(
            args.adapter, args.model_id, fp16=args.fp16, base_fp16=args.base_fp16,
        )
    if args.lora_strength != 1.0:
        set_lora_strength(model, args.lora_strength)
    loop_layers = None
    if args.loop_passes > 1:
        model.eval()
        loop_layers = enable_decoder_loop(
            model, args.loop_passes,
            (args.loop_layers[0], args.loop_layers[1]) if args.loop_layers else None,
        )
    robust_scoring = getattr(args, "robust_scoring", False)
    scorer = BrowserRewardScorer(
        timeout_ms=args.timeout_ms,
        settle_ms=args.settle_ms,
        robust_scoring=robust_scoring,
    )
    samples: list[dict[str, Any]] = []
    generation_seconds = 0.0
    try:
        for index, prompt in enumerate(prompts, start=1):
            user_prompt = f"{prompt}\n\n{args.supplemental_user}" if args.supplemental_user else prompt
            messages = [
                {"role": "system", "content": args.system},
                {"role": "user", "content": user_prompt},
            ]
            verified_pages: dict[str, RewardBreakdown] = {}

            def score_verified_page(
                html: str, task_prompt: str = prompt, cache: dict[str, RewardBreakdown] = verified_pages,
            ) -> float:
                result = scorer.score(html, task_prompt)
                cache[html] = result
                return javascript_correctness_reward(result)

            weight = args.verifier_guided_beam_search
            verifier = (
                BeamVerifier(weight, score_verified_page, threejs_structure=args.verifier_threejs_structure)
                if weight is not None else None
            )
            started = perf_counter()
            if args.thinking_budget is None:
                completions = complete_chat_candidates(
                    model, tokenizer, messages, max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature, reasoning_temperature=args.reasoning_temperature,
                    num_beams=args.num_beams, num_return_sequences=args.num_candidates,
                    repetition_penalty=(args.repetition_penalty
                                        if args.repetition_penalty is not None else 1.0),
                    ascii_only=args.ascii_only,
                    adapter_contrastive=args.adapter_contrastive,
                    beam_verifier=verifier, length_penalty=args.length_penalty,
                    reasoning_prefix=resolve_response_prefix(args),
                    multi_token_lookahead=args.multi_token_lookahead,
                    entropy_adaptive_branching=args.entropy_adaptive_branching,
                    beam_patience=args.beam_patience,
                    beam_early_stopping_never=args.beam_early_stopping_never,
                )
            else:
                completions = [complete_budgeted_chat(
                    model, tokenizer, messages, thinking_budget=args.thinking_budget,
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                    reasoning_temperature=args.reasoning_temperature, ascii_only=args.ascii_only,
                    repetition_penalty=args.repetition_penalty,
                    constrained_plan=args.constrained_plan,
                )]
            generation_seconds += perf_counter() - started
            if verifier is not None:
                completion = completions[0]
                html = completed_page(completion) or evaluation_html(completion)
                result = verified_pages.get(html)
                if result is None:
                    result = scorer.score(html, prompt)
            else:
                scored = [(completion, scorer.score(evaluation_html(completion), prompt))
                          for completion in completions]
                completion, result = select_best_candidate(scored)
                html = evaluation_html(completion)
            stem = f"{index:02d}"
            (args.output_dir / f"{stem}.txt").write_text(completion, encoding="utf-8")
            (args.output_dir / f"{stem}.html").write_text(html, encoding="utf-8")
            sample = {
                "id": stem,
                "prompt": prompt,
                "passed": sample_passes(result, robust_scoring=robust_scoring),
                "javascript_reward": javascript_correctness_reward(result),
                **asdict(result),
            }
            samples.append(sample)
            status = "PASS" if sample["passed"] else "FAIL"
            print(f"[{index}/{len(prompts)}] {status} reward={result.reward:.3f}")
    finally:
        scorer.close()

    summary = summarize_results(samples)
    report = {
        "model": args.model_path or (args.model_id if args.base else args.adapter),
        "settings": {
            "model_id": args.model_id,
            "base_fp16": args.base_fp16,
            "fp16": bool(args.fp16),
            "lora_strength": args.lora_strength,
            "max_new_tokens": args.max_new_tokens,
            "loop_passes": args.loop_passes,
            "loop_layers": loop_layers,
            "adapter_contrastive": args.adapter_contrastive,
            "multi_token_lookahead": args.multi_token_lookahead,
            "entropy_adaptive_branching": args.entropy_adaptive_branching,
            "verifier_guided_beam_search": args.verifier_guided_beam_search,
            "verifier_threejs_structure": args.verifier_threejs_structure,
            "length_penalty": args.length_penalty,
            "temperature": args.temperature,
            "repetition_penalty": (
                args.repetition_penalty if args.thinking_budget is not None
                else (args.repetition_penalty if args.repetition_penalty is not None else 1.0)
            ),
            "low_temperature_beam_sampling": args.low_temperature_beam_sampling,
            "reasoning_temperature": args.reasoning_temperature,
            "thinking_budget": args.thinking_budget,
            "reasoning_prefix": args.reasoning_prefix,
            "threejs_html_prefix": args.threejs_html_prefix,
            "constrained_plan": args.constrained_plan,
            "num_beams": args.num_beams,
            "beam_patience": args.beam_patience,
            "beam_early_stopping_never": args.beam_early_stopping_never,
            "num_candidates": args.num_candidates,
            "ascii_only": args.ascii_only,
            "robust_scoring": robust_scoring,
            "system": args.system,
            "supplemental_system": args.supplemental_system,
            "supplemental_user": args.supplemental_user,
            "reasoning_adapter": args.reasoning_adapter,
        },
        "summary": summary,
        "generation_seconds": generation_seconds,
        "samples": samples,
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Report written to {report_path}")

    if (
        summary["pass_rate"] < args.min_pass_rate
        or summary["syntax_error_rate"] > args.max_syntax_error_rate
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()