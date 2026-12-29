import importlib
import json
from pathlib import Path

import pytest


def test_dataset_preserves_answers_and_screens_replay(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_technical_hint_reasoning_sft")
    source = Path("data/reasoning-three-v8.jsonl")
    output = tmp_path / "hints.jsonl"
    count, hints, skipped = builder.build(source, output)
    assert output.read_bytes() == Path("data/technical-hint-reasoning-sft-v1.jsonl").read_bytes()
    originals = {
        r["messages"][1]["content"]: r
        for r in map(json.loads, source.read_text(encoding="utf-8").splitlines())
    }
    records = list(map(json.loads, output.read_text(encoding="utf-8").splitlines()))
    held_out = builder.evaluation_prompts() + [
        builder.normalize(prompt) for prompt in builder.EVAL_PROMPTS
    ]
    assert count == len(records) == len(originals) - skipped
    assert hints == len(builder.HINTS)
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == count
    for record in records:
        messages = record["messages"]
        prompt = messages[1]["content"]
        original = originals[prompt]
        assert not builder.held_out_match(prompt, held_out)
        assert messages[:2] == original["messages"][:2]
        if prompt not in builder.HINTS:
            assert record == original
        else:
            plan, html = messages[2]["content"].split("\n\nHTML:\n", 1)
            old_plan, old_html = original["messages"][2]["content"].split("\n\nHTML:\n", 1)
            assert plan == f"{old_plan} {builder.HINTS[prompt]}"
            assert html == old_html


def test_builder_rejects_changed_source_and_existing_output(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_technical_hint_reasoning_sft")
    source = Path("data/reasoning-three-v8.jsonl")
    changed = tmp_path / "changed.jsonl"
    changed.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source dataset changed"):
        builder.build(changed, tmp_path / "output.jsonl")
    output = tmp_path / "existing.jsonl"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        builder.build(source, output)
    assert output.read_text(encoding="utf-8") == "keep"
