import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from transformers import set_seed

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.browser_reward import (
    IsolatedBrowserRewardScorer,
    RewardBreakdown,
    javascript_correctness_reward,
)
from smollm2_lora.modeling import (
    complete_chat_candidates,
    load_model_with_adapter,
    load_tokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate browser-ranked Three.js preference data for DPO."
    )
    parser.add_argument("--data", type=Path, default=Path("data/train-three.jsonl"))
    parser.add_argument("--adapter", type=Path, default=Path("outputs/long2"))
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--output", type=Path, default=Path("data/threejs-preferences.jsonl")
    )
    parser.add_argument(
        "--report", type=Path,
        help="Defaults to <output-stem>-report.json beside the preference data.",
    )
    parser.add_argument(
        "--rescore-data", type=Path,
        help="Re-score an existing preference JSONL instead of generating new answers (no GPU).",
    )
    parser.add_argument(
        "--verification-runs", type=int, default=2,
        help="Browser checks per selected pair; every run must confirm the preference.",
    )
    parser.add_argument("--num-generations", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Process at most this many source records.")
    parser.add_argument("--max-new-tokens", type=int, default=1568)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--min-chosen-score", type=float, default=0.7)
    parser.add_argument("--min-score-margin", type=float, default=0.1)
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def preference_score(result: RewardBreakdown) -> float:
    return round(0.8 * javascript_correctness_reward(result) + 0.2 * result.reward, 6)


def quality_rank(result: RewardBreakdown) -> tuple[float, ...]:
    return (
        preference_score(result),
        javascript_correctness_reward(result),
        float(not result.syntax_failure),
        float(not result.runtime_exception),
        result.loads,
        result.requirements,
        result.behavior,
        result.visual,
        result.compatibility,
        result.quality,
    )


def chosen_rejection_reasons(result: RewardBreakdown) -> list[str]:
    """Quality gates shared in meaning with evaluation, not task-specific benchmark answers."""
    checks = {
        "incomplete_document": not result.complete_document,
        "javascript_not_perfect": javascript_correctness_reward(result) != 1.0,
        "browser_errors": bool(result.errors) or result.early_runtime_exception,
        "syntax_failure": result.syntax_failure,
        "runtime_exception": result.runtime_exception,
        "blank_canvas": result.blank_canvas,
        "missing_core_behavior": result.missing_core_behavior,
        "partial_visual": result.visual != 1.0,
        "partial_requirements": result.requirements != 1.0,
        "partial_quality": result.quality != 1.0,
    }
    return [name for name, failed in checks.items() if failed]


def select_preference(
    candidates: list[tuple[str, RewardBreakdown]],
    *,
    min_chosen_score: float,
    min_score_margin: float,
) -> tuple[tuple[str, RewardBreakdown], tuple[str, RewardBreakdown]] | None:
    if not 0 <= min_chosen_score <= 1 or not 0 < min_score_margin <= 1:
        raise ValueError("Scores must be in [0, 1] and the score margin must be positive.")
    unique_candidates = list({completion.strip(): result for completion, result in candidates
                              if completion.strip()}.items())
    ranked = sorted(unique_candidates, key=lambda item: quality_rank(item[1]), reverse=True)
    if len(ranked) < 2:
        return None

    # A high aggregate score must not outrank a complete, passing answer.
    eligible = [item for item in ranked if not chosen_rejection_reasons(item[1])
                and preference_score(item[1]) >= min_chosen_score]
    if not eligible:
        return None
    chosen = eligible[0]
    chosen_result = chosen[1]

    for rejected in ranked:
        if rejected[0] == chosen[0]:
            continue
        margin = preference_score(chosen_result) - preference_score(rejected[1])
        if margin + 1e-9 >= min_score_margin:
            return chosen, rejected
    return None


def load_existing_pairs(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Only conversational pairs are accepted by the browser re-scoring workflow."""
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            for key in ("prompt", "chosen", "rejected"):
                messages = record.get(key)
                if not isinstance(messages, list) or not messages or any(
                    not isinstance(m, dict) or not isinstance(m.get("content"), str)
                    or not isinstance(m.get("role"), str) for m in messages
                ):
                    raise ValueError(f"Record {line_number}: {key} must be a nonempty message list.")
            if not any(m["role"] == "user" for m in record["prompt"]) or any(
                len(record[key]) != 1 or record[key][0]["role"] != "assistant"
                for key in ("chosen", "rejected")
            ):
                raise ValueError(f"Record {line_number}: expected user prompt and single assistant answers.")
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
    return records


def load_conversations(path: Path, limit: int | None = None) -> list[list[dict[str, str]]]:
    conversations: list[list[dict[str, str]]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) < 2
                or messages[-1].get("role") != "assistant"
                or not any(message.get("role") == "user" for message in messages[:-1])
            ):
                raise ValueError(
                    f"Record {line_number} must end with an assistant message and contain a user prompt."
                )
            conversations.append(messages)
            if limit is not None and len(conversations) >= limit:
                break
    return conversations


def user_prompt(messages: list[dict[str, str]]) -> str:
    return next(
        message["content"]
        for message in reversed(messages[:-1])
        if message.get("role") == "user"
    )


def result_report(result: RewardBreakdown) -> dict[str, Any]:
    return {
        "preference_score": preference_score(result),
        "javascript_reward": javascript_correctness_reward(result),
        "chosen_rejection_reasons": chosen_rejection_reasons(result),
        **asdict(result),
    }


def main() -> None:
    args = parse_args()
    source_path = args.rescore_data or args.data
    if not source_path.is_file():
        raise FileNotFoundError(f"Source data not found: {source_path}")
    if not args.rescore_data and not args.adapter.is_dir():
        raise FileNotFoundError(f"Adapter not found: {args.adapter}")
    if args.num_generations < 2:
        raise ValueError("--num-generations must be at least 2 to form a preference pair.")
    if args.temperature <= 0:
        raise ValueError("--temperature must be greater than zero for diverse candidates.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive when supplied.")
    if not 0 <= args.min_chosen_score <= 1:
        raise ValueError("--min-chosen-score must be between 0 and 1.")
    if not 0 < args.min_score_margin <= 1:
        raise ValueError("--min-score-margin must be greater than 0 and at most 1.")
    if args.verification_runs < 1:
        raise ValueError("--verification-runs must be positive.")
    if args.report is None:
        args.report = args.output.with_name(f"{args.output.stem}-report.json")
    paths = [source_path.resolve(), args.output.resolve(), args.report.resolve()]
    if len(set(paths)) != len(paths):
        raise ValueError("Source data, output data, and report must use different paths.")
    for path in (args.output, args.report):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")

    existing = load_existing_pairs(source_path, args.limit) if args.rescore_data else None
    conversations = ([record["prompt"] + record["chosen"] for record in existing]
                     if existing is not None else load_conversations(args.data, args.limit))
    if not conversations:
        raise ValueError(f"No conversations found in {source_path}")

    set_seed(args.seed)
    tokenizer = model = None
    if existing is None:
        tokenizer = load_tokenizer(args.model_id)
        model = load_model_with_adapter(args.adapter, args.model_id)
    scorer = IsolatedBrowserRewardScorer(
        timeout_ms=args.timeout_ms,
        settle_ms=args.settle_ms,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    pair_count = 0
    skip_counts: Counter[str] = Counter()

    try:
        with args.output.open("w", encoding="utf-8", newline="\n") as output:
            for index, messages in enumerate(conversations, start=1):
                prompt_messages = messages[:-1]
                prompt = user_prompt(messages)
                completions = ([existing[index - 1][key][0]["content"]
                                for key in ("chosen", "rejected")] if existing is not None else
                               complete_chat_candidates(
                    model,
                    tokenizer,
                    prompt_messages,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    num_return_sequences=args.num_generations,
                    ascii_only=True,
                ))
                candidates = [
                    (completion, scorer.score(completion, prompt))
                    for completion in completions
                ]
                selection = select_preference(
                    candidates,
                    min_chosen_score=args.min_chosen_score,
                    min_score_margin=args.min_score_margin,
                )
                sample = {
                    "source_index": index,
                    "prompt": prompt,
                    "candidates": [result_report(result) for _, result in candidates],
                }
                verification = []
                skip_reason = "no_eligible_pair"
                if selection is not None:
                    for _ in range(args.verification_runs - 1):
                        checked = [(text, scorer.score(text, prompt)) for text, _ in selection]
                        verification.append([result_report(result) for _, result in checked])
                        confirmed = select_preference(
                            checked, min_chosen_score=args.min_chosen_score,
                            min_score_margin=args.min_score_margin,
                        )
                        if confirmed is None or confirmed[0][0] != selection[0][0]:
                            selection = None
                            skip_reason = "unstable_preference"
                            break
                sample["verification"] = verification
                if selection is None:
                    sample["selected"] = False
                    sample["skip_reason"] = skip_reason
                    skip_counts[skip_reason] += 1
                    samples.append(sample)
                    print(f"[{index}/{len(conversations)}] SKIP no useful preference pair", flush=True)
                    continue

                chosen, rejected = selection
                chosen_score = preference_score(chosen[1])
                rejected_score = preference_score(rejected[1])
                record = {
                    "prompt": prompt_messages,
                    "chosen": [{"role": "assistant", "content": chosen[0]}],
                    "rejected": [{"role": "assistant", "content": rejected[0]}],
                }
                output.write(json.dumps(record, ensure_ascii=True) + "\n")
                output.flush()
                pair_count += 1
                sample.update(
                    {
                        "selected": True,
                        "chosen": result_report(chosen[1]),
                        "rejected": result_report(rejected[1]),
                        "score_margin": round(chosen_score - rejected_score, 6),
                    }
                )
                samples.append(sample)
                print(
                    f"[{index}/{len(conversations)}] PAIR chosen={chosen_score:.3f} "
                    f"rejected={rejected_score:.3f} margin={chosen_score - rejected_score:.3f}",
                    flush=True,
                )
    finally:
        scorer.close()

    report = {
        "source": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "adapter": str(args.adapter) if existing is None else None,
        "mode": "rescore" if existing is not None else "generate",
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "source_records": len(conversations),
        "preference_pairs": pair_count,
        "selection_rate": pair_count / len(conversations),
        "skip_counts": dict(skip_counts),
        "candidate_rejection_counts": dict(Counter(
            reason for sample in samples for candidate in sample["candidates"]
            for reason in candidate["chosen_rejection_reasons"]
        )),
        "settings": {
            "num_generations": args.num_generations,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "min_chosen_score": args.min_chosen_score,
            "min_score_margin": args.min_score_margin,
            "verification_runs": args.verification_runs,
            "chosen_quality_gate": "complete-clean-visible-requirements-quality-v1",
            "seed": args.seed,
        },
        "samples": samples,
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {pair_count} preference pairs to {args.output}")
    print(f"Granular score report written to {args.report}")


if __name__ == "__main__":
    main()