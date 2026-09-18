import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.browser_reward import (
    BrowserRewardScorer,
    RewardBreakdown,
    extract_html,
    javascript_correctness_reward,
)
from smollm2_lora.modeling import (
    complete_chat_candidates,
    load_base_model,
    load_merged_model,
    load_model_with_adapter,
    load_tokenizer,
)

SYSTEM_PROMPT = (
    "You are a concise Three.js coding assistant. Produce correct standalone browser "
    "mini-games using Three.js ES modules. Keep each game focused, interactive, and "
    "readable, with visible camera framing, an animation loop, resize handling, correct "
    "pointer coordinates, and no external assets."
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


def sample_passes(result: RewardBreakdown) -> bool:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and browser-evaluate held-out Three.js completions."
    )
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--adapter", default="outputs/train-three-lora-overfit-long")
    model.add_argument("--model-path", help="Path to a standalone merged model directory.")
    model.add_argument("--base", action="store_true", help="Evaluate the untouched base model.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        help="Force FP16 inference instead of BF16 when the GPU supports BF16.",
    )
    parser.add_argument("--prompts", type=Path, help="Optional UTF-8 file with one prompt per line.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threejs-eval"))
    parser.add_argument("--system", default=SYSTEM_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=1572)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--ascii-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    parser.add_argument("--max-syntax-error-rate", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_source = args.model_path or args.model_id
    tokenizer = load_tokenizer(tokenizer_source)
    if args.base:
        model = load_base_model(args.model_id, fp16=args.fp16)
    elif args.model_path:
        model = load_merged_model(args.model_path, fp16=args.fp16)
    else:
        model = load_model_with_adapter(args.adapter, args.model_id, fp16=args.fp16)
    scorer = BrowserRewardScorer(timeout_ms=args.timeout_ms, settle_ms=args.settle_ms)
    samples: list[dict[str, Any]] = []
    try:
        for index, prompt in enumerate(prompts, start=1):
            completions = complete_chat_candidates(
                model,
                tokenizer,
                [
                    {"role": "system", "content": args.system},
                    {"role": "user", "content": prompt},
                ],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                num_beams=args.num_beams,
                num_return_sequences=args.num_candidates,
                ascii_only=args.ascii_only,
            )
            scored = [(completion, scorer.score(completion, prompt)) for completion in completions]
            completion, result = select_best_candidate(scored)
            stem = f"{index:02d}"
            (args.output_dir / f"{stem}.txt").write_text(completion, encoding="utf-8")
            (args.output_dir / f"{stem}.html").write_text(
                extract_html(completion), encoding="utf-8"
            )
            sample = {
                "id": stem,
                "prompt": prompt,
                "passed": sample_passes(result),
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
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "num_beams": args.num_beams,
            "num_candidates": args.num_candidates,
            "ascii_only": args.ascii_only,
        },
        "summary": summary,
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