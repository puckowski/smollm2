import importlib
import json
from pathlib import Path

import pytest


def load_builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    return importlib.import_module("build_technical_scene_plans")


def test_every_plan_has_concrete_details_and_keeps_source_html(monkeypatch, tmp_path):
    builder = load_builder(monkeypatch)
    source = Path("data/scene-construction-reasoning-sft-v1.jsonl")
    output = tmp_path / "plans.jsonl"
    count = builder.build(source, output)
    assert output.read_bytes() == Path("data/technical-scene-plans-v2.jsonl").read_bytes()
    originals = {
        r["messages"][1]["content"]: r["messages"][2]["content"].split("\n\nHTML:\n", 1)[1]
        for r in map(json.loads, source.read_text(encoding="utf-8").splitlines())
    }
    records = list(map(json.loads, output.read_text(encoding="utf-8").splitlines()))
    held_out = builder.evaluation_prompts() + [
        builder.normalize(prompt) for prompt in builder.EVAL_PROMPTS
    ]
    assert count == len(records) == len(builder.PLANS) + len(builder.DETAILS)
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == count
    for record in records:
        system, user, assistant = record["messages"]
        prompt = user["content"]
        assert system["content"] == builder.SYSTEM
        assert not builder.held_out_match(prompt, held_out)
        assert not {"solar", "planet", "planets"} & set(builder.normalize(prompt).split())
        plan, html = assistant["content"].split("\n\nHTML:\n", 1)
        assert len(plan.split()) >= 50
        assert any(
            name in plan for name in ("THREE.", "Geometry", "renderer.", "camera.", "raycaster.", "Mesh")
        )
        assert html == originals[prompt]


def test_builder_rejects_modified_source_and_overwrite(monkeypatch, tmp_path):
    builder = load_builder(monkeypatch)
    source = Path("data/scene-construction-reasoning-sft-v1.jsonl")
    modified = tmp_path / "changed.jsonl"
    modified.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Source data changed"):
        builder.build(modified, tmp_path / "plans.jsonl")
    output = tmp_path / "existing.jsonl"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        builder.build(source, output)
    assert output.read_text(encoding="utf-8") == "keep"
