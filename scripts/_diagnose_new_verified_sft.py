import json
from pathlib import Path

from smollm2_lora.browser_reward import IsolatedBrowserRewardScorer, _quality_score, javascript_correctness_reward
from smollm2_lora.verified_sft_data import _rejection_reasons


def main() -> None:
    records = [
        json.loads(line)
        for line in Path("data/train-three.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scorer = IsolatedBrowserRewardScorer(
        timeout_ms=8_000,
        settle_ms=250,
        hard_timeout_ms=25_000,
    )
    try:
        for index, record in enumerate(records[303:], start=303):
            prompt = next(item["content"] for item in record["messages"] if item["role"] == "user")
            completion = next(item["content"] for item in record["messages"] if item["role"] == "assistant")
            result = scorer.score(completion, prompt)
            reasons = _rejection_reasons(
                result,
                quality_profile="benchmark",
                min_browser_reward=0.7,
            )
            print(json.dumps({
                "record_index": index,
                "source_line": index + 1,
                "reward": result.reward,
                "requirements": result.requirements,
                "quality": result.quality,
                "quality_static": _quality_score(completion),
                "complete_document": result.complete_document,
                "ascii_only": result.ascii_only,
                "has_javascript": result.has_javascript,
                "valid_imports": result.valid_imports,
                "javascript_correctness": javascript_correctness_reward(result),
                "compatibility": result.compatibility,
                "loads": result.loads,
                "visual": result.visual,
                "behavior": result.behavior,
                "syntax_failure": result.syntax_failure,
                "runtime_exception": result.runtime_exception,
                "blank_canvas": result.blank_canvas,
                "missing_core_behavior": result.missing_core_behavior,
                "reasons": reasons,
                "errors": result.errors,
                "quality_checks": {
                    "doctype": "<!doctype html" in completion.lower(),
                    "animation_loop": "setAnimationLoop" in completion or "requestAnimationFrame" in completion,
                    "resize_listener": "resize" in completion.lower() and "addEventListener" in completion,
                    "placeholder_marker": any(token in completion.lower() for token in ("todo", "...", "your code here")),
                },
                "placeholder_contexts": [
                    completion[max(0, position - 60):position + 80]
                    for position in range(len(completion) - 2)
                    if completion[position:position + 3] == "..."
                ],
                "non_ascii": sorted(set(character for character in completion if ord(character) > 127)),
            }))
    finally:
        scorer.close()


if __name__ == "__main__":
    main()
