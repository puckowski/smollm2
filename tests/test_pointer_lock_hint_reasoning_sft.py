import importlib
import json
from pathlib import Path

import pytest


def test_hint_dataset_preserves_replay_and_teaches_addon_import(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_pointer_lock_hint_reasoning_sft")
    source = Path("data/pointer-lock-reasoning-sft-v1.jsonl")
    destination = tmp_path / "reasoning.jsonl"
    replay, targets, skipped = builder.build(source, destination)
    assert (replay, targets, skipped) == (141, 24, 0)
    assert destination.read_bytes() == Path("data/pointer-lock-hint-reasoning-sft-v1.jsonl").read_bytes()

    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    originals = {
        r["messages"][1]["content"]: r
        for r in map(json.loads, source.read_text(encoding="utf-8").splitlines())
    }
    variants = [
        (prompt, markup, script) for prompt, _, markup, script in builder.EXAMPLES
    ] + list(builder.EXTRA_EXAMPLES)
    known_prompts = {prompt for prompt, _, _ in variants}
    new_prompts = dict(builder.NEW_PROMPTS)
    held_out = builder.evaluation_prompts() + [
        builder.normalize(prompt) for prompt in builder.EVAL_PROMPTS
    ]
    assert len(records) == replay + targets
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == len(records)
    for record in records:
        messages = record["messages"]
        prompt = messages[1]["content"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert not builder.held_out_match(prompt, held_out)
        if prompt not in known_prompts and prompt not in new_prompts:
            assert record == originals[prompt]
            continue
        plan, html = messages[2]["content"].split("\n\nHTML:\n", 1)
        assert builder.HINT in plan
        assert 'import { PointerLockControls } from "three/addons/controls/PointerLockControls.js"' in html
        assert "new PointerLockControls(camera,renderer.domElement)" in html
        assert "new THREE.PointerLockControls" not in html
        assert html.count("three@0.180.0/") == 2
        if prompt in known_prompts:
            assert html == originals[prompt]["messages"][2]["content"].split("\n\nHTML:\n", 1)[1]
        else:
            _, markup, script = variants[new_prompts[prompt]]
            assert html == builder.new_html(markup, script)


def test_builder_rejects_missing_target_and_existing_output(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    builder = importlib.import_module("build_pointer_lock_hint_reasoning_sft")
    source = Path("data/pointer-lock-reasoning-sft-v1.jsonl")
    lines = source.read_text(encoding="utf-8").splitlines()
    missing = tmp_path / "missing.jsonl"
    missing.write_text(
        "\n".join(line for line in lines if builder.EXAMPLES[0][0] not in line), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing 1 expected"):
        builder.build(missing, tmp_path / "output.jsonl")
    existing = tmp_path / "existing.jsonl"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        builder.build(source, existing)
    assert existing.read_text(encoding="utf-8") == "keep"
