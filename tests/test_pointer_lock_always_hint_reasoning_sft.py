import importlib
import json
from pathlib import Path

import pytest


def test_every_plan_has_hint_and_original_content_is_preserved(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_pointer_lock_always_hint_reasoning_sft")
    source = Path("data/pointer-lock-hint-reasoning-sft-v1.jsonl")
    destination = tmp_path / "output.jsonl"
    assert builder.build(source, destination) == (165, 141)
    assert destination.read_bytes() == Path("data/pointer-lock-always-hint-reasoning-sft-v1.jsonl").read_bytes()

    originals = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert len(records) == len(originals) == 165
    for original, record in zip(originals, records, strict=True):
        assert record["messages"][:2] == original["messages"][:2]
        old_answer = original["messages"][2]["content"]
        answer = record["messages"][2]["content"]
        old_plan, old_html = old_answer.split("\n\nHTML:\n", 1)
        plan, html = answer.split("\n\nHTML:\n", 1)
        assert plan.count(builder.HINT) == 1
        assert html == old_html
        expected_plan = old_plan if builder.HINT in old_plan else (
            f"Plan: {builder.HINT} {old_plan[len('Plan: '):]}"
        )
        assert plan == expected_plan

    second = tmp_path / "second.jsonl"
    assert builder.build(destination, second) == (165, 0)
    assert second.read_bytes() == destination.read_bytes()


def test_invalid_input_and_existing_output_are_rejected(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_pointer_lock_always_hint_reasoning_sft")
    source = tmp_path / "input.jsonl"
    destination = tmp_path / "output.jsonl"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        builder.build(source, destination)
    source.write_text(json.dumps({"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
        {"role": "assistant", "content": "not a plan"},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid answer format"):
        builder.build(source, destination)
    source.write_text(json.dumps({"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
        {"role": "assistant", "content": "Plan: example\n\nHTML:\n<html></html>"},
    ]}), encoding="utf-8")
    destination.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        builder.build(source, destination)
    assert destination.read_text(encoding="utf-8") == "keep"
