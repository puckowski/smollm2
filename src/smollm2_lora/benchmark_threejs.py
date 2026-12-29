import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.adaptive_branching import (
    add_adaptive_branching_argument,
    validate_adaptive_branching_arguments,
)
from smollm2_lora.beam_patience import add_beam_patience_argument, validate_beam_patience_arguments
from smollm2_lora.beam_sampling import add_beam_sampling_arguments, resolve_beam_sampling_arguments
from smollm2_lora.constrained_plan import (
    add_constrained_plan_argument,
    validate_constrained_plan_argument,
)
from smollm2_lora.lookahead import add_lookahead_argument, validate_lookahead_arguments
from smollm2_lora.looped_inference import add_loop_arguments, validate_loop_arguments
from smollm2_lora.robust_scoring import add_robust_scoring_argument
from smollm2_lora.verifier_beam import add_verifier_beam_arguments, validate_verifier_beam_arguments

SUMMARY_METRICS = (
    "pass_rate",
    "syntax_error_rate",
    "runtime_error_rate",
    "mean_browser_reward",
    "mean_javascript_reward",
)


def load_tasks(path: Path) -> dict[str, Any]:
    suite = json.loads(path.read_text(encoding="utf-8"))
    tasks = suite.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Benchmark suite has no tasks: {path}")
    required = {"id", "category", "prompt"}
    if any(not isinstance(task, dict) or not required <= task.keys() for task in tasks):
        raise ValueError("Every benchmark task requires id, category, and prompt fields.")
    ids = [task["id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark task ids must be unique.")
    return suite


def compare_reports(
    suite: dict[str, Any], base_report: dict[str, Any], tuned_report: dict[str, Any]
) -> dict[str, Any]:
    tasks = suite["tasks"]
    base_samples = base_report["samples"]
    tuned_samples = tuned_report["samples"]
    if len(base_samples) != len(tasks) or len(tuned_samples) != len(tasks):
        raise ValueError("Model reports must contain exactly one sample per benchmark task.")

    category_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paired = []
    wins = {"base": 0, "fine_tune": 0, "ties": 0}
    for task, base, tuned in zip(tasks, base_samples, tuned_samples, strict=True):
        delta = tuned["reward"] - base["reward"]
        winner = "fine_tune" if delta > 1e-9 else "base" if delta < -1e-9 else "tie"
        wins["ties" if winner == "tie" else winner] += 1
        row = {
            "id": task["id"],
            "category": task["category"],
            "prompt": task["prompt"],
            "winner": winner,
            "reward_delta": delta,
            "base": {
                "passed": base["passed"],
                "reward": base["reward"],
                "javascript_reward": base["javascript_reward"],
            },
            "fine_tune": {
                "passed": tuned["passed"],
                "reward": tuned["reward"],
                "javascript_reward": tuned["javascript_reward"],
            },
        }
        paired.append(row)
        category_rows[task["category"]].append(row)

    categories = {}
    for category, rows in category_rows.items():
        count = len(rows)
        categories[category] = {
            "task_count": count,
            "base_pass_rate": sum(row["base"]["passed"] for row in rows) / count,
            "fine_tune_pass_rate": sum(row["fine_tune"]["passed"] for row in rows) / count,
            "base_mean_reward": sum(row["base"]["reward"] for row in rows) / count,
            "fine_tune_mean_reward": sum(row["fine_tune"]["reward"] for row in rows)
            / count,
        }

    base_summary = base_report["summary"]
    tuned_summary = tuned_report["summary"]
    return {
        "suite": {key: value for key, value in suite.items() if key != "tasks"},
        "task_count": len(tasks),
        "wins": wins,
        "summary": {
            "base": {metric: base_summary[metric] for metric in SUMMARY_METRICS},
            "fine_tune": {metric: tuned_summary[metric] for metric in SUMMARY_METRICS},
            "delta": {
                metric: tuned_summary[metric] - base_summary[metric]
                for metric in SUMMARY_METRICS
            },
        },
        "categories": categories,
        "tasks": paired,
    }


def parse_args() -> argparse.Namespace:
    from smollm2_lora.modeling import (
        add_threejs_html_prefix_argument,
        lora_strength,
        repetition_penalty_value,
        validate_reasoning_prefix_arguments,
    )

    default_suite = Path(__file__).with_name("threejs_benchmark.json")
    parser = argparse.ArgumentParser(
        description="Compare base SmolLM2 and a fine-tuned adapter on a browser-scored suite."
    )
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--lora-strength", type=lora_strength, default=1.0,
                        help="Multiplier for the fine-tuned coding LoRA contribution (default: 1).")
    parser.add_argument("--reasoning-adapter", type=Path, help="Reasoning adapter stacked on --adapter.")
    parser.add_argument("--baseline-adapter", type=Path, help="Compare against this coding adapter instead of the base model.")
    parser.add_argument("--system", help="Use the same system instruction for both policies.")
    parser.add_argument("--supplemental-system",
                        help="Append instructions to the system prompt for both policies.")
    parser.add_argument(
        "--supplemental-user",
        help="Append guidance to each user prompt for both policies.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        help="Force FP16 inference instead of BF16 when the GPU supports BF16.",
    )
    parser.add_argument(
        "--base-fp16",
        action="store_true",
        help="Load unquantized FP16 base weights for both policies instead of 4-bit weights.",
    )
    parser.add_argument("--suite", type=Path, default=default_suite)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threejs-benchmark"))
    parser.add_argument("--max-new-tokens", type=int, default=1572)
    add_loop_arguments(parser)
    add_constrained_plan_argument(parser)
    add_verifier_beam_arguments(parser)
    add_lookahead_argument(parser)
    add_adaptive_branching_argument(parser)
    parser.add_argument("--adapter-contrastive", action="store_true",
                        help="Use adapter-contrastive decoding on the fine-tune side only.")
    parser.add_argument("--thinking-budget", type=int, default=None,
                        help="Maximum plan tokens for the stacked policy.")
    parser.add_argument("--reasoning-prefix", help="Start both assistant responses with this exact text.")
    add_threejs_html_prefix_argument(parser)
    add_beam_sampling_arguments(parser, default_beams=1)
    parser.add_argument("--reasoning-temperature", type=float, default=None,
                        help="Sampling temperature before the HTML section (default: --temperature).")
    parser.add_argument("--num-candidates", type=int, default=1)
    parser.add_argument("--repetition-penalty", type=repetition_penalty_value,
                        help="Repetition penalty (default: 1.0 for standard generation).")
    add_beam_patience_argument(parser)
    parser.add_argument("--ascii-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    add_robust_scoring_argument(parser)
    args = parser.parse_args()
    resolve_beam_sampling_arguments(parser, args)
    validate_loop_arguments(parser, args)
    validate_constrained_plan_argument(parser, args)
    validate_reasoning_prefix_arguments(parser, args)
    validate_verifier_beam_arguments(parser, args)
    validate_lookahead_arguments(parser, args)
    validate_adaptive_branching_arguments(parser, args)
    validate_beam_patience_arguments(parser, args)
    if args.adapter_contrastive:
        from smollm2_lora.modeling import validate_contrastive_arguments

        validate_contrastive_arguments(parser, args)
    if args.base_fp16:
        if args.fp16 is False:
            parser.error("--base-fp16 cannot be combined with --no-fp16.")
        args.fp16 = True
    if args.thinking_budget is not None:
        if not args.reasoning_adapter:
            parser.error("--thinking-budget requires --reasoning-adapter.")
        if args.thinking_budget < 0 or args.thinking_budget >= args.max_new_tokens:
            parser.error("--thinking-budget must be non-negative and less than --max-new-tokens.")
        if args.num_beams != 1 or args.num_candidates != 1:
            parser.error("--thinking-budget requires --num-beams 1 and --num-candidates 1.")
    return args


def comparison_system(args) -> str | None:
    system = getattr(args, "system", None)
    if system is None and getattr(args, "reasoning_adapter", None):
        from smollm2_lora.reasoning import SYSTEM

        system = SYSTEM
    return system


def _evaluate(name: str, model_args: list[str], prompts_path: Path, args) -> dict[str, Any]:
    output_dir = args.output_dir / name
    command = [
        sys.executable,
        "-m",
        "smollm2_lora.eval_threejs",
        *model_args,
        "--model-id",
        args.model_id,
        "--prompts",
        str(prompts_path),
        "--output-dir",
        str(output_dir),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--num-beams",
        str(args.num_beams),
        "--num-candidates",
        str(args.num_candidates),
        "--fp16" if args.fp16 else "--no-fp16",
        "--timeout-ms",
        str(args.timeout_ms),
        "--settle-ms",
        str(args.settle_ms),
        "--ascii-only" if args.ascii_only else "--no-ascii-only",
    ]
    if getattr(args, "robust_scoring", False):
        command.append("--robust-scoring")
    if getattr(args, "low_temperature_beam_sampling", False):
        command.append("--low-temperature-beam-sampling")
    else:
        command.extend(["--temperature", str(args.temperature)])
    if getattr(args, "repetition_penalty", None) is not None:
        command.extend(["--repetition-penalty", str(args.repetition_penalty)])
    if getattr(args, "base_fp16", False):
        command.append("--base-fp16")
    if getattr(args, "beam_patience", None) is not None:
        command.extend(["--beam-patience", str(args.beam_patience)])
    if getattr(args, "beam_early_stopping_never", False):
        command.append("--beam-early-stopping-never")
    if name == "fine-tune":
        command.extend(["--lora-strength", str(getattr(args, "lora_strength", 1.0))])
    reasoning_temperature = getattr(args, "reasoning_temperature", None)
    if reasoning_temperature is not None:
        command.extend(["--reasoning-temperature", str(reasoning_temperature)])
    reasoning_prefix = getattr(args, "reasoning_prefix", None)
    if reasoning_prefix is not None:
        command.append(f"--reasoning-prefix={reasoning_prefix}")
    if getattr(args, "threejs_html_prefix", False):
        command.append("--threejs-html-prefix")
    thinking_budget = getattr(args, "thinking_budget", None)
    if thinking_budget is not None and name == "fine-tune":
        command.extend(["--thinking-budget", str(thinking_budget)])
        if getattr(args, "constrained_plan", False):
            command.append("--constrained-plan")
    loop_passes = getattr(args, "loop_passes", 1)
    if name == "fine-tune" and loop_passes > 1:
        command.extend(["--loop-passes", str(loop_passes)])
        if args.loop_layers is not None:
            command.extend(["--loop-layers", *map(str, args.loop_layers)])
    if name == "fine-tune" and getattr(args, "adapter_contrastive", False):
        command.append("--adapter-contrastive")
    if name == "fine-tune" and getattr(args, "multi_token_lookahead", False):
        command.append("--multi-token-lookahead")
    if name == "fine-tune" and getattr(args, "entropy_adaptive_branching", False):
        command.append("--entropy-adaptive-branching")
    length_penalty = getattr(args, "length_penalty", None)
    if length_penalty is not None:
        command.extend(["--length-penalty", str(length_penalty)])
    verifier_weight = getattr(args, "verifier_guided_beam_search", None)
    if name == "fine-tune" and verifier_weight is not None:
        command.extend(["--verifier-guided-beam-search", str(verifier_weight)])
        if getattr(args, "verifier_threejs_structure", False):
            command.append("--verifier-threejs-structure")
    system = comparison_system(args)
    if system is not None:
        command.extend(["--system", system])
    supplemental_system = getattr(args, "supplemental_system", None)
    if supplemental_system is not None:
        command.extend(["--supplemental-system", supplemental_system])
    supplemental = getattr(args, "supplemental_user", None)
    if supplemental is not None:
        command.extend(["--supplemental-user", supplemental])
    print(f"Evaluating {name}...", flush=True)
    subprocess.run(command, check=True)
    return json.loads((output_dir / "report.json").read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    if not args.adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")
    reasoning_adapter = getattr(args, "reasoning_adapter", None)
    baseline_adapter = getattr(args, "baseline_adapter", None)
    for path in (reasoning_adapter, baseline_adapter):
        if path is not None and not path.is_dir():
            raise FileNotFoundError(f"Adapter directory not found: {path}")
    suite = load_tasks(args.suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = args.output_dir / "prompts.txt"
    prompts_path.write_text(
        "\n".join(task["prompt"] for task in suite["tasks"]) + "\n", encoding="utf-8"
    )

    tuned_args = ["--adapter", str(args.adapter)]
    if reasoning_adapter is not None:
        tuned_args.extend(["--reasoning-adapter", str(reasoning_adapter)])
    base_args = ["--adapter", str(baseline_adapter)] if baseline_adapter else ["--base"]
    tuned_report = _evaluate("fine-tune", tuned_args, prompts_path, args)
    base_report = _evaluate("base", base_args, prompts_path, args)
    comparison = compare_reports(suite, base_report, tuned_report)
    comparison["models"] = {
        "base": str(baseline_adapter) if baseline_adapter else args.model_id,
        "fine_tune": str(args.adapter),
        "reasoning_adapter": str(reasoning_adapter) if reasoning_adapter else None,
    }
    comparison["generation"] = {
        "base_fp16": getattr(args, "base_fp16", False),
        "fp16": bool(getattr(args, "fp16", False)),
        "lora_strength": getattr(args, "lora_strength", 1.0),
        "max_new_tokens": args.max_new_tokens,
        "loop_passes": getattr(args, "loop_passes", 1),
        "loop_layers": tuned_report.get("settings", {}).get("loop_layers"),
        "adapter_contrastive": getattr(args, "adapter_contrastive", False),
        "multi_token_lookahead": getattr(args, "multi_token_lookahead", False),
        "entropy_adaptive_branching": getattr(args, "entropy_adaptive_branching", False),
        "verifier_guided_beam_search": getattr(args, "verifier_guided_beam_search", None),
        "verifier_threejs_structure": getattr(args, "verifier_threejs_structure", False),
        "length_penalty": getattr(args, "length_penalty", None),
        "temperature": args.temperature,
        "repetition_penalty": (
            getattr(args, "repetition_penalty", None)
            if getattr(args, "thinking_budget", None) is not None
            else (getattr(args, "repetition_penalty", None) or 1.0)
        ),
        "low_temperature_beam_sampling": getattr(args, "low_temperature_beam_sampling", False),
        "reasoning_temperature": getattr(args, "reasoning_temperature", None),
        "thinking_budget": getattr(args, "thinking_budget", None),
        "reasoning_prefix": getattr(args, "reasoning_prefix", None),
        "threejs_html_prefix": getattr(args, "threejs_html_prefix", False),
        "constrained_plan": getattr(args, "constrained_plan", False),
        "num_beams": args.num_beams,
        "beam_patience": getattr(args, "beam_patience", None),
        "beam_early_stopping_never": getattr(args, "beam_early_stopping_never", False),
        "num_candidates": args.num_candidates,
        "ascii_only": args.ascii_only,
        "robust_scoring": getattr(args, "robust_scoring", False),
        "system": comparison_system(args),
        "supplemental_system": getattr(args, "supplemental_system", None),
        "supplemental_user": getattr(args, "supplemental_user", None),
    }
    if "generation_seconds" in base_report and "generation_seconds" in tuned_report:
        comparison["generation_seconds"] = {
            "base": base_report["generation_seconds"],
            "fine_tune": tuned_report["generation_seconds"],
        }
    report_path = args.output_dir / "comparison.json"
    report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps({"wins": comparison["wins"], **comparison["summary"]}, indent=2))
    print(f"Comparison written to {report_path}")


if __name__ == "__main__":
    main()