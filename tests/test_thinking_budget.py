import json
from typing import ClassVar

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from smollm2_lora import benchmark_threejs, eval_threejs, reasoning
from smollm2_lora.constrained_plan import PLAN_INSTRUCTION, PlanGrammar, label_plan


class Tokenizer:
    eos_token_id = 0
    words: ClassVar[dict[int, str]] = {
        3: "Plan: ", 4: "step", 5: "\nHTML:", 6: "<html>", 7: "\n\nHTML:\n",
    }

    def apply_chat_template(self, *args, **kwargs):
        class Encoded(dict):
            def to(self, device):
                return self

        return Encoded(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.tensor([[1, 1]]))

    def encode(self, text, add_special_tokens=False):
        assert text == "\n\nHTML:\n"
        return [7]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(self.words.get(int(token), "") for token in tokens)


class Model(torch.nn.Module):
    def __init__(self, plan, answer=(6,), fail_answer=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.active_adapters = ["default", "reasoning"]
        self.base_model = type("AdapterControl", (), {"set_adapter": self.set_adapter})()
        self.device = torch.device("cpu")
        self.plan = plan
        self.answer = answer
        self.fail_answer = fail_answer
        self.calls = []

    def set_adapter(self, adapter):
        self.active_adapters = [adapter] if isinstance(adapter, str) else adapter
        self.weight.requires_grad_(True)

    def generate(self, *, input_ids, attention_mask, max_new_tokens, **kwargs):
        self.calls.append((list(self.active_adapters), max_new_tokens, input_ids.clone(), kwargs))
        assert attention_mask.shape == input_ids.shape
        is_plan = "stopping_criteria" in kwargs
        if not is_plan and self.fail_answer:
            raise RuntimeError("answer failed")
        for token in (self.plan if is_plan else self.answer)[:max_new_tokens]:
            input_ids = torch.cat((input_ids, input_ids.new_tensor([[token]])), dim=-1)
            if token == 0:
                break
            if is_plan and kwargs["stopping_criteria"][0](input_ids, None).all():
                break
        return input_ids


@pytest.mark.parametrize(
    ("plan", "budget", "expected", "answer_prefix", "remaining"),
    [
        ([3, 4, 4], 2, "Plan: step\n\nHTML:\n<html>", [1, 2, 3, 4, 7], 5),
        ([3, 5, 4], 3, "Plan: \nHTML:<html>", [1, 2, 3, 5], 6),
        ([3, 0], 3, "Plan: \n\nHTML:\n<html>", [1, 2, 3, 7], 5),
        ([], 0, "HTML:\n<html>", [1, 2, 7], 7),
    ],
)
def test_budget_switches_adapters_and_respects_total(plan, budget, expected, answer_prefix, remaining):
    model = Model(plan)
    result = reasoning.complete_budgeted_chat(
        model, Tokenizer(), [], thinking_budget=budget, max_new_tokens=8,
        temperature=0.0, reasoning_temperature=0.7,
    )
    assert result == expected
    answer = model.calls[-1]
    assert answer[0] == ["default"]
    assert answer[1] == remaining
    assert answer[2].tolist() == [answer_prefix]
    if budget:
        assert model.calls[0][0] == ["default", "reasoning"]
        assert model.calls[0][1] == budget
        assert model.calls[0][3]["temperature"] == 0.7
    assert model.active_adapters == ["default", "reasoning"]
    assert not model.weight.requires_grad


def test_adapter_restored_when_answer_fails():
    model = Model([3], fail_answer=True)
    with pytest.raises(RuntimeError, match="answer failed"):
        reasoning.complete_budgeted_chat(model, Tokenizer(), [], thinking_budget=1, max_new_tokens=4)
    assert model.active_adapters == ["default", "reasoning"]
    assert not model.weight.requires_grad


@pytest.mark.parametrize("penalty", [None, 0.95])
def test_budgeted_generation_applies_explicit_repetition_penalty(penalty):
    model = Model([3, 5])
    reasoning.complete_budgeted_chat(
        model, Tokenizer(), [], thinking_budget=2, max_new_tokens=8,
        repetition_penalty=penalty,
    )
    assert len(model.calls) == 2
    for call in model.calls:
        if penalty is None:
            assert "repetition_penalty" not in call[3]
        else:
            assert call[3]["repetition_penalty"] == penalty


class CharacterTokenizer(Tokenizer):
    all_special_ids = (0, 1, 2)

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("ascii"))

    def decode(self, tokens, **kwargs):
        return bytes(int(token) for token in tokens if int(token) not in self.all_special_ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("tokenize"):
            assert PLAN_INSTRUCTION in messages[0]["content"]
            return [1, 2]
        return super().apply_chat_template(messages, **kwargs)


def test_constrained_training_labels_use_only_grammar_and_eos():
    tokenizer = CharacterTokenizer()
    grammar = PlanGrammar(tokenizer)
    prompt = "Click to place a block from an orthographic camera."
    html = "<script>requestAnimationFrame(draw); const fake = THREE.NotARealApi;</script>"
    record = {"messages": [
        {"role": "system", "content": "old system"},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": html},
    ]}
    row = reasoning.tokenize_constrained_record(record, tokenizer, grammar, 128)
    plan = "Plan:\nCamera: orthographic.\nInput: pointer.\nInteraction: edit objects.\nUpdate: render continuously."
    assert tokenizer.decode(row["input_ids"]) == plan
    assert row["labels"] == [-100, -100, *grammar.encode(plan), grammar.eos]
    targets = row["labels"][2:]
    assert all(token in grammar.allowed(targets[:i]) for i, token in enumerate(targets))
    with pytest.raises(ValueError, match="Invalid constrained plan"):
        grammar.encode(plan.replace("orthographic", "THREE.NotARealApi"))


@pytest.mark.parametrize("finished", [False, True])
def test_constrained_planner_passes_only_complete_plan_to_coding_adapter(finished, caplog):
    tokenizer = CharacterTokenizer()
    grammar = PlanGrammar(tokenizer)
    plan = label_plan("Use an orthographic camera and mouse click.", "")
    tokens = grammar.encode(plan) + [grammar.eos]

    class ConstrainedModel(Model):
        def generate(self, *, input_ids, attention_mask, max_new_tokens, **kwargs):
            assert input_ids.shape == attention_mask.shape
            mask = kwargs.get("prefix_allowed_tokens_fn")
            if mask is None:
                assert self.active_adapters == ["default"]
                expected = (plan if finished else "") + "\n\nHTML:\n"
                assert tokenizer.decode(input_ids[0]) == expected
                return torch.cat((input_ids, input_ids.new_tensor([tokenizer.encode("<html>")])), dim=-1)
            for token in tokens[:max_new_tokens]:
                assert token in mask(0, input_ids[0])
                input_ids = torch.cat((input_ids, input_ids.new_tensor([[token]])), dim=-1)
            return input_ids

    output = reasoning.complete_budgeted_chat(
        ConstrainedModel([]), tokenizer, [], constrained_plan=True,
        thinking_budget=len(tokens) if finished else 8, max_new_tokens=160,
    )
    assert output.endswith("<html>")
    assert ("Plan:" in output) is finished
    assert ("skipping the plan" in caplog.text) is not finished


@pytest.mark.parametrize("module", [eval_threejs, benchmark_threejs])
def test_constrained_plan_flag_requires_positive_budget(module, monkeypatch):
    argv = [
        "command", "--adapter", "coding", "--reasoning-adapter", "reasoning",
        "--num-beams", "1", "--num-candidates", "1", "--constrained-plan",
    ]
    monkeypatch.setattr("sys.argv", [*argv, "--thinking-budget", "0"])
    with pytest.raises(SystemExit):
        module.parse_args()
    monkeypatch.setattr("sys.argv", [*argv, "--thinking-budget", "64"])
    assert module.parse_args().constrained_plan


def test_budgeted_generation_with_real_peft_model():
    torch.manual_seed(4)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=0, pad_token_id=0,
    ))
    config = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, config)
    model.add_adapter("reasoning", config)
    reasoning.activate_adapters(model, train_reasoning=False)
    model.eval()
    result = reasoning.complete_budgeted_chat(
        model, Tokenizer(), [], thinking_budget=2, max_new_tokens=8,
    )
    assert isinstance(result, str)
    assert model.active_adapters == ["default", "reasoning"]
    assert not any(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize(("budget", "maximum"), [(-1, 8), (2, 3), (2, 2)])
def test_invalid_budget_rejected(budget, maximum):
    with pytest.raises(ValueError, match="thinking-budget|max-new-tokens"):
        reasoning.complete_budgeted_chat(
            Model([]), Tokenizer(), [], thinking_budget=budget, max_new_tokens=maximum,
        )


def test_reasoning_chat_budget_flag(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", [
        "reasoning", "chat", "prompt", "--coding-adapter", "coding",
        "--reasoning-adapter", "reasoning", "--thinking-budget", "10",
    ])
    model = Model([])
    monkeypatch.setattr(reasoning, "load_stacked_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(reasoning, "load_tokenizer", lambda _: Tokenizer())
    calls = []
    monkeypatch.setattr(
        reasoning, "complete_budgeted_chat",
        lambda *args, **kwargs: calls.append(kwargs) or "answer",
    )
    reasoning.main()
    assert calls[0]["thinking_budget"] == 10
    assert capsys.readouterr().out.strip() == "answer"


@pytest.mark.parametrize("budget", [None, "10"])
@pytest.mark.parametrize("system", [None, "Custom system."])
def test_reasoning_chat_appends_system_instruction(monkeypatch, budget, system):
    argv = [
        "reasoning", "chat", "prompt", "--coding-adapter", "coding",
        "--reasoning-adapter", "reasoning", "--supplemental-system", "More detail.\nBe specific.",
    ]
    if system is not None:
        argv.extend(["--system", system])
    if budget is not None:
        argv.extend(["--thinking-budget", budget])
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(reasoning, "load_stacked_model", lambda *args, **kwargs: Model([]))
    monkeypatch.setattr(reasoning, "load_tokenizer", lambda _: Tokenizer())
    messages = []

    def complete(model, tokenizer, chat, **kwargs):
        messages.extend(chat)
        return "answer"

    monkeypatch.setattr(reasoning, "complete_chat", complete)
    monkeypatch.setattr(reasoning, "complete_budgeted_chat", complete)
    reasoning.main()
    assert messages == [
        {"role": "system", "content": (system or reasoning.SYSTEM) + "\n\nMore detail.\nBe specific."},
        {"role": "user", "content": "prompt"},
    ]


@pytest.mark.parametrize("module", [eval_threejs, benchmark_threejs])
def test_eval_and_benchmark_budget_require_stacked_single_candidate(module, monkeypatch):
    base = ["command", "--adapter", "coding", "--thinking-budget", "2"]
    monkeypatch.setattr("sys.argv", base)
    with pytest.raises(SystemExit):
        module.parse_args()
    monkeypatch.setattr("sys.argv", base + [
        "--reasoning-adapter", "reasoning", "--num-beams", "1", "--num-candidates", "1",
    ])
    assert module.parse_args().thinking_budget == 2
    monkeypatch.setattr("sys.argv", base + [
        "--reasoning-adapter", "reasoning", "--num-beams", "2", "--num-candidates", "1",
    ])
    with pytest.raises(SystemExit):
        module.parse_args()


def test_benchmark_passes_budget_only_to_stacked_policy(tmp_path, monkeypatch):
    args = type("Args", (), {
        "output_dir": tmp_path, "model_id": "base", "max_new_tokens": 20,
        "temperature": 0.0, "num_beams": 1, "num_candidates": 1, "ascii_only": False,
        "timeout_ms": 100, "settle_ms": 10, "fp16": False, "thinking_budget": 4,
        "reasoning_adapter": "reasoning",
    })()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = tmp_path / ("fine-tune" if len(commands) == 1 else "base")
        output.mkdir()
        (output / "report.json").write_text(json.dumps({}), encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    benchmark_threejs._evaluate("fine-tune", [], tmp_path / "prompts", args)
    benchmark_threejs._evaluate("base", [], tmp_path / "prompts", args)
    assert commands[0][commands[0].index("--thinking-budget") + 1] == "4"
    assert "--thinking-budget" not in commands[1]
