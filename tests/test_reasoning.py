import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from smollm2_lora import reasoning


def tiny_model():
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    config._name_or_path = "tiny"
    return LlamaForCausalLM(config)


def test_stacked_adapters_train_and_reload_without_changing_coding(monkeypatch, tmp_path):
    torch.manual_seed(4)
    base = tiny_model()
    initial_base = {name: value.clone() for name, value in base.state_dict().items()}
    coding = get_peft_model(base, LoraConfig(
        r=2, lora_alpha=4, lora_dropout=0.25, target_modules=["q_proj"],
        task_type="CAUSAL_LM", bias="none",
    ))
    for name, parameter in coding.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(parameter, 0.1)
    coding_path = tmp_path / "coding"
    coding.save_pretrained(coding_path)
    del coding

    base_calls = []

    def load_base(*args, **kwargs):
        base_calls.append(kwargs)
        model = tiny_model()
        model.load_state_dict(initial_base)
        return model

    monkeypatch.setattr(reasoning, "load_base_model", load_base)
    monkeypatch.setattr(reasoning, "prepare_model_for_kbit_training", lambda model, **kwargs: model)
    model = reasoning.load_stacked_model(str(coding_path), "tiny", training=True, rank=2, alpha=4)
    model.train()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    assert model.active_adapters == ["default", "reasoning"]
    assert all(("reasoning" in name.split(".")) == p.requires_grad
               for name, p in model.named_parameters())
    dropouts = [module.lora_dropout["default"] for module in model.modules()
                if isinstance(module, reasoning.LoraLayer) and "default" in module.lora_dropout]
    assert dropouts and all(dropout.p == 0 for dropout in dropouts)
    inputs = torch.tensor([[1, 2, 3, 4]])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    model(input_ids=inputs, labels=inputs).loss.backward()
    optimizer.step()
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters()
               if p.requires_grad)
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters()
               if not p.requires_grad)

    model.eval()
    with torch.no_grad():
        expected = model(input_ids=inputs).logits
        model.base_model.set_adapter("default")
        coding_only = model(input_ids=inputs).logits
    assert not torch.equal(expected, coding_only)
    reasoning.activate_adapters(model, train_reasoning=True)
    output = tmp_path / "output"
    model.save_pretrained(output)
    reloaded = reasoning.load_stacked_model(str(output), "tiny", training=False,
                                            reasoning_adapter=str(output / "reasoning"),
                                            base_fp16=True)
    assert base_calls[-1]["base_fp16"] is True
    reloaded.eval()
    with torch.no_grad():
        actual = reloaded(input_ids=inputs).logits
    torch.testing.assert_close(actual, expected)
    assert not any(p.requires_grad for p in reloaded.parameters())


def test_continue_existing_reasoning_adapter_on_new_coding_adapter(monkeypatch, tmp_path):
    torch.manual_seed(7)
    base = tiny_model()
    initial_base = {name: value.clone() for name, value in base.state_dict().items()}
    coding = get_peft_model(base, LoraConfig(
        r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM", bias="none",
    ))
    coding_path = tmp_path / "coding"
    coding.save_pretrained(coding_path)
    coding.add_adapter("reasoning", LoraConfig(
        r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM", bias="none",
    ))
    for name, parameter in coding.named_parameters():
        if "reasoning" in name and "lora_B" in name:
            torch.nn.init.constant_(parameter, 0.1)
    initial_path = tmp_path / "initial"
    coding.save_pretrained(initial_path)
    initial_reasoning = initial_path / "reasoning"

    def load_base(*args, **kwargs):
        model = tiny_model()
        model.load_state_dict(initial_base)
        return model

    monkeypatch.setattr(reasoning, "load_base_model", load_base)
    monkeypatch.setattr(reasoning, "prepare_model_for_kbit_training", lambda model, **kwargs: model)
    model = reasoning.load_stacked_model(
        str(coding_path), "tiny", training=True, reasoning_adapter=str(initial_reasoning)
    )
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    assert model.active_adapters == ["default", "reasoning"]
    assert all(("reasoning" in name.split(".")) == p.requires_grad
               for name, p in model.named_parameters())
    assert any("reasoning" in name and "lora_B" in name and torch.all(p == 0.1)
               for name, p in model.named_parameters())
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    inputs = torch.tensor([[1, 2, 3, 4]])
    model(input_ids=inputs, labels=inputs).loss.backward()
    optimizer.step()
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters()
               if p.requires_grad)
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters()
               if not p.requires_grad)
    model.eval()
    with torch.no_grad():
        expected = model(input_ids=inputs).logits
    output = tmp_path / "continued"
    model.save_pretrained(output)
    loaded = reasoning.load_stacked_model(
        str(output), "tiny", training=False, reasoning_adapter=str(output / "reasoning")
    )
    loaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(input_ids=inputs).logits, expected)


def test_data_preflight_rejects_truncation():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return list(range(11))

    dataset = [{"messages": [{"role": role, "content": "text"}
                             for role in ("system", "user", "assistant")]}]
    with pytest.raises(ValueError, match="11 tokens"):
        reasoning.validate_data(dataset, Tokenizer(), 10)


def test_curated_data_preserves_source_html(tmp_path):
    spec = importlib.util.spec_from_file_location("build_reasoning_three", "data/build_reasoning_three.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path / "reasoning.jsonl"
    assert module.build(Path("data/train-three.jsonl"), destination) == 4
    assert destination.read_text(encoding="utf-8") == Path("data/reasoning-three.jsonl").read_text(
        encoding="utf-8"
    )
    source = {r["messages"][1]["content"]: r["messages"][2]["content"]
              for r in map(json.loads, Path("data/train-three.jsonl").read_text(
                  encoding="utf-8").splitlines())}
    for record in map(json.loads, destination.read_text(encoding="utf-8").splitlines()):
        system, user, assistant = record["messages"]
        assert system["content"] == reasoning.SYSTEM
        assert assistant["content"].startswith("Plan: ")
        assert assistant["content"].split("\n\nHTML:\n", 1)[1] == source[user["content"]]
    with pytest.raises(FileExistsError):
        module.build(Path("data/train-three.jsonl"), destination)


def test_expanded_data_builder_reproduces_disjoint_source_examples(tmp_path):
    destination = tmp_path / "reasoning-v2.jsonl"
    subprocess.run(
        [sys.executable, "data/build_reasoning_three_v2.py", "--output", str(destination)],
        check=True,
    )
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v2.jsonl"
    ).read_text(encoding="utf-8")
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    source = {r["messages"][1]["content"]: r["messages"][2]["content"]
              for r in map(json.loads, Path("data/train-three.jsonl").read_text(
                  encoding="utf-8").splitlines())}
    assert len(records) == 19
    assert len({record["messages"][1]["content"] for record in records}) == 19
    for record in records:
        system, user, assistant = record["messages"]
        assert system["content"] == reasoning.SYSTEM
        assert assistant["content"].startswith("Plan: ")
        assert assistant["content"].split("\n\nHTML:\n", 1)[1] == source[user["content"]]


def test_expanded_builder_rejects_held_out_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    spec = importlib.util.spec_from_file_location(
        "build_reasoning_three_v2", "data/build_reasoning_three_v2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    held_out = module.normalize(next(iter(module.PLANS)))
    monkeypatch.setattr(module, "evaluation_prompts", lambda: [held_out])
    with pytest.raises(ValueError, match="overlaps a held-out prompt"):
        module.build(Path("data/train-three.jsonl"), tmp_path / "output.jsonl")
    assert not (tmp_path / "output.jsonl").exists()


def test_simplified_data_preserves_examples_and_shortens_each_plan(tmp_path):
    destination = tmp_path / "reasoning-v3.jsonl"
    command = [sys.executable, "data/build_reasoning_three_v3.py", "--output", str(destination)]
    subprocess.run(command, check=True)
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v3.jsonl"
    ).read_text(encoding="utf-8")
    v2 = [json.loads(line) for line in Path("data/reasoning-three-v2.jsonl").read_text(
        encoding="utf-8").splitlines()]
    v3 = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert len(v3) == len(v2) == 19
    for old, new in zip(v2, v3, strict=True):
        assert old["messages"][:2] == new["messages"][:2]
        old_plan, old_html = old["messages"][-1]["content"].split("\n\nHTML:\n", 1)
        new_plan, new_html = new["messages"][-1]["content"].split("\n\nHTML:\n", 1)
        assert new_html == old_html
        assert new_plan.startswith("Plan: ")
        assert len(new_plan.split()) <= 24
        assert len(new_plan) < len(old_plan)
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(command, check=True, capture_output=True)


def test_v4_builder_reproduces_100_distinct_complete_examples(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v4 as builder

    source_path = Path("data/train-three.jsonl")
    destination = tmp_path / "reasoning-v4.jsonl"
    assert builder.build(source_path, destination) == 100
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v4.jsonl"
    ).read_text(encoding="utf-8")
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    source = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines()]
    by_prompt = {record["messages"][1]["content"]: record for record in records}
    assert len(by_prompt) == len(records) == 100
    answers = [record["messages"][2]["content"] for record in records]
    assert len(set(answers)) == 100
    assert len({answer.split("\n\nHTML:\n", 1)[1] for answer in answers}) == 100
    for record in records:
        system, _, assistant = record["messages"]
        plan, html = assistant["content"].split("\n\nHTML:\n", 1)
        assert system["content"] == reasoning.SYSTEM
        assert plan.startswith("Plan: ") and len(plan.split()) <= 24
        assert html.lower().startswith("<!doctype html>")
        assert "</html>" in html.lower() and "</body>" in html.lower()
    for index, plan in builder.SOURCE_PLANS.items():
        original = source[index]["messages"]
        actual = by_prompt[original[1]["content"]]["messages"][2]["content"]
        assert actual == f"Plan: {plan}\n\nHTML:\n{builder.complete_html(original[2]['content'], index)}"
    for prompt, plan, markup, script in builder.NEW_EXAMPLES:
        actual = by_prompt[prompt]["messages"][2]["content"]
        assert actual == f"Plan: {plan}\n\nHTML:\n{builder.new_html(markup, script)}"
    for line in Path("data/reasoning-three-v3.jsonl").read_text(encoding="utf-8").splitlines():
        old = json.loads(line)
        assert by_prompt[old["messages"][1]["content"]] == old
    with pytest.raises(FileExistsError):
        builder.build(source_path, destination)


def test_v4_builder_rejects_source_changes_and_new_held_out_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v4 as builder

    source = tmp_path / "altered.jsonl"
    source.write_bytes(Path("data/train-three.jsonl").read_bytes() + b"\n")
    output = tmp_path / "output.jsonl"
    with pytest.raises(ValueError, match="Source data changed"):
        builder.build(source, output)
    monkeypatch.setattr(builder, "evaluation_prompts", lambda: [
        builder.normalize(builder.NEW_EXAMPLES[0][0])
    ])
    with pytest.raises(ValueError, match="overlaps a held-out prompt"):
        builder.build(Path("data/train-three.jsonl"), output)
    assert not output.exists()


def test_v4_fragment_wrapper_rejects_unexpected_document_shapes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v4 as builder

    html = "<!doctype html><html><body>complete</body></html>"
    assert builder.complete_html(html, 120) == html
    assert builder.complete_html("<!doctype html><p>fragment</p>", 120).endswith("</body></html>")
    with pytest.raises(ValueError, match="Unexpected HTML fragment"):
        builder.complete_html("<!doctype html><body>fragment", 120)


def test_v5_reproduces_v4_and_adds_distinct_collection_examples(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v5 as builder

    source = Path("data/reasoning-three-v4.jsonl")
    destination = tmp_path / "reasoning-v5.jsonl"
    assert builder.build(source, destination) == 113
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v5.jsonl"
    ).read_text(encoding="utf-8")
    old = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert records[:100] == old
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == 113
    assert len({r["messages"][2]["content"] for r in records}) == 113
    for record, (prompt, plan, markup, script) in zip(records[100:], builder.EXAMPLES, strict=True):
        system, user, assistant = record["messages"]
        assert system["content"] == reasoning.SYSTEM
        assert user["content"] == prompt
        assert assistant["content"] == f"Plan: {plan}\n\nHTML:\n{builder.new_html(markup, script)}"
        assert len(plan.split()) <= 24
        assert ".add(items)" not in script
    scripts = [script for _, _, _, script in builder.EXAMPLES]
    assert any("group.add(...items)" in script for script in scripts)
    assert any("scene.add(...items)" in script for script in scripts)
    assert any("scene.add(mesh)" in script for script in scripts)
    with pytest.raises(FileExistsError):
        builder.build(source, destination)


def test_v5_rejects_changed_source_and_held_out_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v5 as builder

    altered = tmp_path / "altered.jsonl"
    altered.write_bytes(Path("data/reasoning-three-v4.jsonl").read_bytes() + b"\n")
    output = tmp_path / "output.jsonl"
    with pytest.raises(ValueError, match="v4 dataset changed"):
        builder.build(altered, output)
    monkeypatch.setattr(builder, "evaluation_prompts", lambda: [
        builder.normalize(builder.EXAMPLES[0][0])
    ])
    with pytest.raises(ValueError, match="overlaps a held-out prompt"):
        builder.build(Path("data/reasoning-three-v4.jsonl"), output)
    assert not output.exists()


def test_v6_preserves_v5_and_reproduces_new_examples(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v6 as builder

    source = Path("data/reasoning-three-v5.jsonl")
    destination = tmp_path / "v6.jsonl"
    assert builder.build(source, destination) == 129
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v6.jsonl"
    ).read_text(encoding="utf-8")
    old = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert records[:113] == old
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == 129
    assert len({r["messages"][2]["content"] for r in records}) == 129
    assert len({r["messages"][2]["content"].split("\n\nHTML:\n", 1)[1] for r in records}) == 129
    for record, (prompt, plan, markup, script) in zip(records[113:], builder.EXAMPLES, strict=True):
        assert record["messages"] == [
            {"role": "system", "content": reasoning.SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"Plan: {plan}\n\nHTML:\n{builder.new_html(markup, script)}"},
        ]
        assert len(plan.split()) <= 24
    with pytest.raises(FileExistsError):
        builder.build(source, destination)


def test_v6_rejects_changed_v5_and_held_out_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v6 as builder

    altered = tmp_path / "altered.jsonl"
    altered.write_bytes(Path("data/reasoning-three-v5.jsonl").read_bytes() + b"\n")
    output = tmp_path / "output.jsonl"
    with pytest.raises(ValueError, match="v5 dataset changed"):
        builder.build(altered, output)
    monkeypatch.setattr(builder, "evaluation_prompts", lambda: [
        builder.normalize(builder.EXAMPLES[0][0])
    ])
    with pytest.raises(ValueError, match="overlaps a held-out prompt"):
        builder.build(Path("data/reasoning-three-v5.jsonl"), output)
    assert not output.exists()


def test_v7_reproduces_v6_and_lighting_examples(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v7 as builder

    source = Path("data/reasoning-three-v6.jsonl")
    destination = tmp_path / "v7.jsonl"
    assert builder.build(source, destination) == 141
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v7.jsonl"
    ).read_text(encoding="utf-8")
    old = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert records[:129] == old
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == 141
    assert len({r["messages"][2]["content"] for r in records}) == 141
    assert len({r["messages"][2]["content"].split("\n\nHTML:\n", 1)[1] for r in records}) == 141
    for record, (prompt, plan, markup, script) in zip(records[129:], builder.EXAMPLES, strict=True):
        assert record["messages"] == [
            {"role": "system", "content": reasoning.SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"Plan: {plan}\n\nHTML:\n{builder.new_html(markup, script)}"},
        ]
        assert len(plan.split()) <= 24
    with pytest.raises(FileExistsError):
        builder.build(source, destination)


def test_v7_rejects_changed_source_and_held_out_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v7 as builder

    altered = tmp_path / "altered.jsonl"
    altered.write_bytes(Path("data/reasoning-three-v6.jsonl").read_bytes() + b"\n")
    output = tmp_path / "output.jsonl"
    with pytest.raises(ValueError, match="v6 dataset changed"):
        builder.build(altered, output)
    monkeypatch.setattr(builder, "evaluation_prompts", lambda: [
        builder.normalize(builder.EXAMPLES[0][0])
    ])
    with pytest.raises(ValueError, match="overlaps a held-out prompt"):
        builder.build(Path("data/reasoning-three-v6.jsonl"), output)
    assert not output.exists()


def test_v8_reproduces_source_and_pointer_lock_examples(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v8 as builder

    source = Path("data/reasoning-three-v7.jsonl")
    destination = tmp_path / "v8.jsonl"
    assert builder.build(source, destination) == 149
    assert destination.read_text(encoding="utf-8") == Path(
        "data/reasoning-three-v8.jsonl"
    ).read_text(encoding="utf-8")
    old = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert records[:141] == old
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == 149
    assert len({r["messages"][2]["content"] for r in records}) == 149
    assert len({r["messages"][2]["content"].split("\n\nHTML:\n", 1)[1] for r in records}) == 149
    for record, (prompt, plan, markup, script) in zip(records[141:], builder.EXAMPLES, strict=True):
        assert record["messages"] == [
            {"role": "system", "content": reasoning.SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"Plan: {plan}\n\nHTML:\n{builder.new_html(markup, script)}"},
        ]
        assert "import pointerlockcontrols" in plan.lower()
        assert len(plan.split()) <= 24
    with pytest.raises(FileExistsError):
        builder.build(source, destination)


def test_v8_rejects_changed_source_and_held_out_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    import build_reasoning_three_v8 as builder

    altered = tmp_path / "altered.jsonl"
    altered.write_bytes(Path("data/reasoning-three-v7.jsonl").read_bytes() + b"\n")
    output = tmp_path / "output.jsonl"
    with pytest.raises(ValueError, match="v7 dataset changed"):
        builder.build(altered, output)
    monkeypatch.setattr(builder, "evaluation_prompts", lambda: [
        builder.normalize(builder.EXAMPLES[0][0])
    ])
    with pytest.raises(ValueError, match="overlaps a held-out prompt"):
        builder.build(Path("data/reasoning-three-v7.jsonl"), output)
    assert not output.exists()
