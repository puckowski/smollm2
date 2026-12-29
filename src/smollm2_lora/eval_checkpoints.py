import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.beam_sampling import add_beam_sampling_arguments, resolve_beam_sampling_arguments

COMPARISON_METRICS = (
    "pass_rate",
    "syntax_error_rate",
    "runtime_error_rate",
    "mean_browser_reward",
    "mean_javascript_reward",
)


def checkpoint_paths(run_dir: Path) -> list[Path]:
    checkpoints = []
    for path in run_dir.glob("checkpoint-*"):
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit():
            checkpoints.append(path)
    return sorted(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-")))


def comparison_rows(
    summaries: dict[str, dict[str, Any]], baseline_name: str = "baseline"
) -> list[dict[str, Any]]:
    baseline = summaries[baseline_name]
    rows = []
    for name, summary in summaries.items():
        row = {"name": name, **{metric: summary[metric] for metric in COMPARISON_METRICS}}
        row["delta_from_baseline"] = {
            metric: summary[metric] - baseline[metric] for metric in COMPARISON_METRICS
        }
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DPO/GRPO checkpoints against an SFT adapter baseline."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--include-steered-prompts", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    add_beam_sampling_arguments(parser, default_beams=4)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--ascii-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--threejs-html-prefix",
        action="store_true",
        help="Start inference with the standard Three.js HTML and importmap prefix.",
    )
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    parser.add_argument("--skip-final", action="store_true")
    args = parser.parse_args()
    resolve_beam_sampling_arguments(parser, args)
    return args


def select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Retain the baseline unless a checkpoint is strictly better on development metrics."""
    return max(rows, key=lambda row: (
        row["pass_rate"], -row["syntax_error_rate"], -row["runtime_error_rate"],
        row["mean_javascript_reward"], row["mean_browser_reward"],
        row["name"] == "baseline",
    ))


def _evaluate(adapter: Path, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "smollm2_lora.eval_threejs",
        "--adapter",
        str(adapter),
        "--output-dir",
        str(output_dir),
        "--model-id",
        args.model_id,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--num-beams",
        str(args.num_beams),
        "--num-candidates",
        str(args.num_candidates),
        "--timeout-ms",
        str(args.timeout_ms),
        "--settle-ms",
        str(args.settle_ms),
        "--ascii-only" if args.ascii_only else "--no-ascii-only",
    ]
    if getattr(args, "low_temperature_beam_sampling", False):
        command.append("--low-temperature-beam-sampling")
    else:
        command.extend(["--temperature", str(args.temperature)])
    if args.prompts:
        command.extend(("--prompts", str(args.prompts)))
    if args.include_steered_prompts:
        command.append("--include-steered-prompts")
    if getattr(args, "threejs_html_prefix", False):
        command.append("--threejs-html-prefix")
    subprocess.run(command, check=True)
    return json.loads((output_dir / "report.json").read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    if not args.run_dir.is_dir():
        raise FileNotFoundError(f"Training run directory not found: {args.run_dir}")
    if not args.baseline_adapter.is_dir():
        raise FileNotFoundError(f"Baseline adapter not found: {args.baseline_adapter}")

    adapters = [("baseline", args.baseline_adapter)]
    adapters.extend((path.name, path) for path in checkpoint_paths(args.run_dir))
    if not args.skip_final:
        adapters.append(("final", args.run_dir))
    if len(adapters) == 1:
        raise ValueError(f"No checkpoints found in {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict[str, Any]] = {}
    for index, (name, adapter) in enumerate(adapters, start=1):
        print(f"[{index}/{len(adapters)}] Evaluating {name}: {adapter}", flush=True)
        reports[name] = _evaluate(adapter, args.output_dir / name, args)

    summaries = {name: report["summary"] for name, report in reports.items()}
    rows = comparison_rows(summaries)
    best = select_best(rows)
    comparison = {
        "baseline_adapter": str(args.baseline_adapter),
        "run_dir": str(args.run_dir),
        "best": best["name"],
        "recommended_adapter": str(dict(adapters)[best["name"]]),
        "improved_over_baseline": best["name"] != "baseline",
        "selection_note": "Select on development prompts; reserve the final benchmark for confirmation.",
        "results": rows,
    }
    report_path = args.output_dir / "comparison.json"
    report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))
    print(f"Comparison written to {report_path}")


if __name__ == "__main__":
    main()