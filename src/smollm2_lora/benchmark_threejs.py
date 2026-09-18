import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from smollm2_lora import DEFAULT_MODEL_ID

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
    default_suite = Path(__file__).with_name("threejs_benchmark.json")
    parser = argparse.ArgumentParser(
        description="Compare base SmolLM2 and a fine-tuned adapter on a browser-scored suite."
    )
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        help="Force FP16 inference instead of BF16 when the GPU supports BF16.",
    )
    parser.add_argument("--suite", type=Path, default=default_suite)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threejs-benchmark"))
    parser.add_argument("--max-new-tokens", type=int, default=1572)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--num-candidates", type=int, default=1)
    parser.add_argument("--ascii-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    return parser.parse_args()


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
        "--temperature",
        str(args.temperature),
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
    print(f"Evaluating {name}...", flush=True)
    subprocess.run(command, check=True)
    return json.loads((output_dir / "report.json").read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    if not args.adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")
    suite = load_tasks(args.suite)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = args.output_dir / "prompts.txt"
    prompts_path.write_text(
        "\n".join(task["prompt"] for task in suite["tasks"]) + "\n", encoding="utf-8"
    )

    tuned_report = _evaluate("fine-tune", ["--adapter", str(args.adapter)], prompts_path, args)
    base_report = _evaluate("base", ["--base"], prompts_path, args)
    comparison = compare_reports(suite, base_report, tuned_report)
    comparison["models"] = {"base": args.model_id, "fine_tune": str(args.adapter)}
    comparison["generation"] = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "num_beams": args.num_beams,
        "num_candidates": args.num_candidates,
        "ascii_only": args.ascii_only,
    }
    report_path = args.output_dir / "comparison.json"
    report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps({"wins": comparison["wins"], **comparison["summary"]}, indent=2))
    print(f"Comparison written to {report_path}")


if __name__ == "__main__":
    main()