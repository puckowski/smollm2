import importlib
import json
from pathlib import Path


def test_reasoning_dataset_is_mixed_disjoint_and_uses_tested_html(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_pointer_lock_reasoning_sft")
    coding = importlib.import_module("build_pointer_lock_coding_sft")
    destination = tmp_path / "reasoning.jsonl"
    replay, targets, skipped = builder.build(Path("data/reasoning-three-v8.jsonl"), destination)
    assert replay > targets
    assert targets == 4
    assert skipped == 0
    assert destination.read_bytes() == Path("data/pointer-lock-reasoning-sft-v1.jsonl").read_bytes()
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    held_out = builder.evaluation_prompts() + [
        builder.normalize(prompt) for prompt in builder.EVAL_PROMPTS
    ]
    assert len(records) == replay + targets
    assert all(not builder.held_out_match(r["messages"][1]["content"], held_out) for r in records)
    by_prompt = {r["messages"][1]["content"]: r["messages"][2]["content"] for r in records}
    for record in coding.targeted_examples()[-4:]:
        prompt = record["messages"][1]["content"]
        assert by_prompt[prompt].split("\n\nHTML:\n", 1)[1] == record["messages"][2]["content"]
