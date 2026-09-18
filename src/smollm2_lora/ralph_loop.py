import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from smollm2_lora.browser_reward import (
    IsolatedBrowserRewardScorer,
    RewardBreakdown,
    extract_html,
    javascript_correctness_reward,
)
from smollm2_lora.eval_checkpoints import select_best

DEFAULT_TEACHER_MODEL = "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iteratively improve an adapter with browser-gated Qwen teacher distillation."
    )
    parser.add_argument("--baseline-adapter", type=Path, default=Path("outputs/noover"))
    parser.add_argument("--source-data", type=Path, default=Path("data/train-three.jsonl"))
    parser.add_argument("--dev-prompts", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/ralph-qwen38-noover"))
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--teacher-samples", type=int, default=32)
    parser.add_argument("--teacher-attempts", type=int, default=2)
    parser.add_argument("--teacher-temperature", type=float, default=0.3)
    parser.add_argument("--teacher-max-tokens", type=int, default=1568)
    parser.add_argument("--target-pass-rate", type=float, default=0.26)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-learning-rate", type=float, default=2e-5)
    parser.add_argument("--sft-max-steps", type=int, default=24)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=1572)
    parser.add_argument("--llama-executable", default="llama")
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--teacher-context", type=int, default=32768)
    parser.add_argument("--teacher-gpu-layers", type=int, default=999)
    parser.add_argument("--teacher-port", type=int, default=8080)
    parser.add_argument("--server-timeout-seconds", type=int, default=300)
    parser.add_argument("--browser-timeout-ms", type=int, default=15_000)
    parser.add_argument("--browser-settle-ms", type=int, default=1_000)
    parser.add_argument(
        "--skip-final-benchmark",
        action="store_true",
        help="Do not run the reserved 24-task benchmark after the development loop.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def server_command(args: argparse.Namespace) -> list[str]:
    return [
        args.llama_executable,
        "serve",
        "-hf",
        args.teacher_model,
        "-c",
        str(args.teacher_context),
        "-ngl",
        str(args.teacher_gpu_layers),
        "--port",
        str(args.teacher_port),
    ]


def load_source_prompts(path: Path) -> list[tuple[list[dict[str, str]], str]]:
    prompts = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            messages = json.loads(line).get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"Record {line_number} has no usable conversation.")
            prompt_messages = messages[:-1] if messages[-1].get("role") == "assistant" else messages
            user_messages = [
                message.get("content") for message in prompt_messages
                if message.get("role") == "user" and isinstance(message.get("content"), str)
            ]
            if not user_messages:
                raise ValueError(f"Record {line_number} has no user prompt.")
            prompts.append((prompt_messages, user_messages[-1]))
    if not prompts:
        raise ValueError(f"No source prompts found in {path}.")
    return prompts


def candidate_rank(summary: dict[str, Any], name: str) -> dict[str, Any]:
    return {
        "name": name,
        "pass_rate": summary["pass_rate"],
        "syntax_error_rate": summary["syntax_error_rate"],
        "runtime_error_rate": summary["runtime_error_rate"],
        "mean_browser_reward": summary["mean_browser_reward"],
        "mean_javascript_reward": summary["mean_javascript_reward"],
    }


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_server(process: subprocess.Popen, base_url: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama server exited with code {process.returncode}.")
        try:
            request_json(f"{base_url}/health", timeout=2)
            return
        except (OSError, ValueError, urllib.error.URLError) as error:
            last_error = error
            time.sleep(1)
    raise TimeoutError(f"llama server did not become ready: {last_error}")


@contextmanager
def teacher_server(args: argparse.Namespace, log_path: Path) -> Iterator[str]:
    command = server_command(args)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        try:
            base_url = f"http://127.0.0.1:{args.teacher_port}"
            wait_for_server(process, base_url, args.server_timeout_seconds)
            yield base_url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def teacher_rejection_reasons(result: RewardBreakdown) -> list[str]:
    checks = {
        "incomplete_document": not result.complete_document,
        "javascript_not_perfect": javascript_correctness_reward(result) != 1.0,
        "browser_errors": bool(result.errors) or result.early_runtime_exception,
        "syntax_failure": result.syntax_failure,
        "runtime_exception": result.runtime_exception,
        "blank_canvas": result.blank_canvas,
        "missing_core_behavior": result.missing_core_behavior,
        "requirements_below_0.8": result.requirements < 0.8,
        "quality_below_0.75": result.quality < 0.75,
    }
    return [name for name, failed in checks.items() if failed]


def teacher_completion(
    base_url: str,
    prompt: str,
    args: argparse.Namespace,
    *,
    previous_completion: str | None = None,
    rejection_reasons: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    instruction = (
        "Do not think aloud. Return only a complete standalone index.html beginning with "
        "<!doctype html>, with no Markdown fence or explanation. Target 900-1100 output tokens "
        "and never exceed 1400. Use compact CSS and JavaScript with no comments, instructions, "
        "optional UI, or decorative complexity; reserve room for </script></body></html>. "
        "Import Three.js exactly as: import * as THREE from "
        "'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js'; "
        "Never import from the bare specifier 'three' and do not use addons or external assets. "
        "Implement every requested interaction with visible geometry, lighting, animation, "
        "and resize handling."
    )
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": prompt},
    ]
    if previous_completion is not None:
        reason_text = ", ".join(rejection_reasons or ["browser validation failed"])
        messages.extend([
            {"role": "assistant", "content": previous_completion},
            {
                "role": "user",
                "content": (
                    f"Repair the HTML. Validation failures: {reason_text}. Return a shorter, "
                    "complete replacement only; ensure </script></body></html> are present."
                ),
            },
        ])
    response = request_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": args.teacher_model,
            "messages": messages,
            "temperature": args.teacher_temperature,
            "max_tokens": args.teacher_max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=args.server_timeout_seconds,
    )
    try:
        choice = response["choices"][0]
        content = choice["message"]["content"].strip()
        metadata = {
            "finish_reason": choice.get("finish_reason"),
            "usage": response.get("usage"),
            "content_characters": len(content),
        }
        return content, metadata
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise ValueError(f"Unexpected llama server response: {response!r}") from error


def generate_teacher_data(
    source_prompts: list[tuple[list[dict[str, str]], str]],
    output_path: Path,
    report_path: Path,
    base_url: str,
    iteration: int,
    args: argparse.Namespace,
) -> int:
    shuffled = list(source_prompts)
    random.Random(args.seed + iteration).shuffle(shuffled)
    selected = shuffled[: args.teacher_samples]
    scorer = IsolatedBrowserRewardScorer(
        timeout_ms=args.browser_timeout_ms,
        settle_ms=args.browser_settle_ms,
    )
    accepted = []
    samples = []
    try:
        for index, (prompt_messages, prompt) in enumerate(selected, start=1):
            best = None
            attempts = []
            previous_completion = None
            previous_reasons = None
            for _ in range(args.teacher_attempts):
                completion, generation = teacher_completion(
                    base_url,
                    prompt,
                    args,
                    previous_completion=previous_completion,
                    rejection_reasons=previous_reasons,
                )
                result = scorer.score(completion, prompt)
                reasons = teacher_rejection_reasons(result)
                attempts.append({
                    "generation": generation,
                    "result": asdict(result),
                    "rejection_reasons": reasons,
                })
                if not reasons:
                    best = extract_html(completion)
                    break
                previous_completion = completion
                previous_reasons = [*reasons, *(f"browser error: {error}" for error in result.errors)]
            if best is not None:
                accepted.append({"messages": [*prompt_messages, {"role": "assistant", "content": best}]})
            samples.append({"prompt": prompt, "accepted": best is not None, "attempts": attempts})
            print(f"Teacher [{index}/{len(selected)}] {'ACCEPT' if best else 'REJECT'}", flush=True)
    finally:
        scorer.close()
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in accepted),
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps({"source_count": len(selected), "accepted_count": len(accepted), "samples": samples}, indent=2),
        encoding="utf-8",
    )
    return len(accepted)


def run(command: list[str]) -> None:
    print("Running:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def evaluate(adapter: Path, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "smollm2_lora.eval_threejs",
        "--adapter",
        str(adapter),
        "--output-dir",
        str(output_dir),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        "0",
        "--num-beams",
        "1",
        "--num-candidates",
        "1",
        "--timeout-ms",
        str(args.browser_timeout_ms),
        "--settle-ms",
        str(args.browser_settle_ms),
    ]
    if args.dev_prompts:
        command.extend(("--prompts", str(args.dev_prompts)))
    run(command)
    return json.loads((output_dir / "report.json").read_text(encoding="utf-8"))["summary"]


def train(init_adapter: Path, data_path: Path, output_dir: Path, args: argparse.Namespace) -> None:
    run([
        sys.executable,
        "-m",
        "smollm2_lora.train",
        "--data",
        str(data_path),
        "--init-adapter",
        str(init_adapter),
        "--output-dir",
        str(output_dir),
        "--max-steps",
        str(args.sft_max_steps),
        "--learning-rate",
        str(args.sft_learning_rate),
        "--max-seq-length",
        str(args.max_seq_length),
        "--batch-size",
        "1",
        "--gradient-accumulation-steps",
        "4",
        "--seed",
        str(args.seed),
    ])


def write_state(path: Path, state: dict[str, Any]) -> None:
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.baseline_adapter.is_dir():
        raise FileNotFoundError(f"Baseline adapter not found: {args.baseline_adapter}")
    if not args.source_data.is_file():
        raise FileNotFoundError(f"Source data not found: {args.source_data}")
    if args.dev_prompts and not args.dev_prompts.is_file():
        raise FileNotFoundError(f"Development prompts not found: {args.dev_prompts}")
    if args.max_iterations < 1 or args.teacher_samples < 1 or args.teacher_attempts < 1:
        raise ValueError("Iteration, sample, and attempt counts must be positive.")
    if not 0 < args.target_pass_rate <= 1:
        raise ValueError("--target-pass-rate must be greater than zero and at most one.")

    source_prompts = load_source_prompts(args.source_data)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps({
            "server_command": server_command(args),
            "source_prompts": len(source_prompts),
            "baseline_adapter": str(args.baseline_adapter),
            "target_pass_rate": args.target_pass_rate,
        }, indent=2))
        return

    state_path = args.work_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        best_adapter = Path(state["best_adapter"])
        best_summary = state["best_summary"]
        start_iteration = state["completed_iterations"] + 1
    else:
        best_adapter = args.baseline_adapter
        best_summary = evaluate(best_adapter, args.work_dir / "dev-baseline", args)
        state = {
            "baseline_adapter": str(args.baseline_adapter),
            "best_adapter": str(best_adapter),
            "best_summary": best_summary,
            "completed_iterations": 0,
            "history": [],
        }
        write_state(state_path, state)
        start_iteration = 1

    for iteration in range(start_iteration, args.max_iterations + 1):
        if best_summary["pass_rate"] >= args.target_pass_rate:
            break
        iteration_dir = args.work_dir / f"iteration-{iteration:02d}"
        iteration_dir.mkdir(parents=True, exist_ok=True)
        data_path = iteration_dir / "teacher-sft.jsonl"
        with teacher_server(args, iteration_dir / "llama-server.log") as base_url:
            accepted = generate_teacher_data(
                source_prompts,
                data_path,
                iteration_dir / "teacher-report.json",
                base_url,
                iteration,
                args,
            )
        if accepted == 0:
            state["history"].append({"iteration": iteration, "accepted": 0, "promoted": False})
            state["completed_iterations"] = iteration
            write_state(state_path, state)
            continue

        candidate_adapter = iteration_dir / "adapter"
        train(best_adapter, data_path, candidate_adapter, args)
        candidate_summary = evaluate(candidate_adapter, iteration_dir / "dev-eval", args)
        rows = [
            candidate_rank(best_summary, "current"),
            candidate_rank(candidate_summary, "candidate"),
        ]
        promoted = select_best(rows)["name"] == "candidate"
        if promoted:
            best_adapter = candidate_adapter
            best_summary = candidate_summary
        state["history"].append({
            "iteration": iteration,
            "accepted": accepted,
            "candidate_adapter": str(candidate_adapter),
            "candidate_summary": candidate_summary,
            "promoted": promoted,
        })
        state.update({
            "best_adapter": str(best_adapter),
            "best_summary": best_summary,
            "completed_iterations": iteration,
        })
        write_state(state_path, state)

    if not args.skip_final_benchmark:
        benchmark_dir = args.work_dir / "final-benchmark"
        run([
            sys.executable,
            "-m",
            "smollm2_lora.benchmark_threejs",
            "--adapter",
            str(best_adapter),
            "--output-dir",
            str(benchmark_dir),
            "--max-new-tokens",
            str(args.max_new_tokens),
        ])
        comparison = json.loads((benchmark_dir / "comparison.json").read_text(encoding="utf-8"))
        state["final_benchmark"] = comparison["summary"]["fine_tune"]
        write_state(state_path, state)

    print(json.dumps({
        "best_adapter": str(best_adapter),
        "development": best_summary,
        "target_reached": best_summary["pass_rate"] >= args.target_pass_rate,
        "state": str(state_path),
    }, indent=2))


if __name__ == "__main__":
    main()