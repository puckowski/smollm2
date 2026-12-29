import json
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, LogitsProcessor
from transformers.generation.beam_search import BeamHypotheses

from smollm2_lora import benchmark_threejs, chat, eval_threejs
from smollm2_lora.beam_patience import patience_beam_search, validate_beam_patience
from smollm2_lora.modeling import complete_chat_candidates


class ControlledScores(LogitsProcessor):
    def __init__(self):
        self.widths = []

    def __call__(self, input_ids, scores):
        self.widths.append(input_ids.shape[0])
        fixed = torch.full_like(scores, -100.0)
        if input_ids.shape[-1] == 1:
            fixed[:, 3] = -0.2
            fixed[:, 4] = -0.4
        else:
            fixed[:, 0] = -0.1
            fixed[:, 5] = -0.2
            fixed[:, 6] = -0.3
        return fixed


def tiny_model():
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=0, pad_token_id=0,
    )).eval()


def run_search(model, target, max_new_tokens=8, num_beams=2):
    scores = ControlledScores()
    with patience_beam_search(model, target):
        result = model.generate(
            torch.tensor([[1]]), num_beams=num_beams, num_return_sequences=2,
            max_new_tokens=max_new_tokens, early_stopping=True, length_penalty=2,
            attention_mask=torch.ones((1, 1), dtype=torch.long),
            logits_processor=[scores],
        )
    return result, scores.widths


@pytest.mark.parametrize("adapted", [False, True])
def test_patience_keeps_active_width_and_finds_later_candidates(adapted, monkeypatch):
    model = tiny_model()
    if adapted:
        model = get_peft_model(model, LoraConfig(
            r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        )).eval()
    completed = []
    original_is_done = BeamHypotheses.is_done

    def record_done(hypotheses, *args, **kwargs):
        done = original_is_done(hypotheses, *args, **kwargs)
        if done:
            completed.append(len(hypotheses))
        return done

    monkeypatch.setattr(BeamHypotheses, "is_done", record_done)
    standard, standard_widths = run_search(model, 2)
    patient, patient_widths = run_search(model, 4)
    assert standard_widths == [2, 2, 2]
    assert patient_widths == [2, 2, 2, 2, 2]
    assert completed == [2, 4]
    assert standard.shape[0] == patient.shape[0] == 2
    assert patient.shape[1] > standard.shape[1]


@pytest.mark.parametrize("factor,target", [(1.0, 4), (1.5, 6), (2.0, 8), (3.0, 12)])
def test_requested_completed_targets(factor, target, monkeypatch):
    observed = []
    original_is_done = BeamHypotheses.is_done

    def record_done(hypotheses, *args, **kwargs):
        done = original_is_done(hypotheses, *args, **kwargs)
        if done:
            observed.append(len(hypotheses))
        return done

    monkeypatch.setattr(BeamHypotheses, "is_done", record_done)
    model = tiny_model()

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            class Encoded(dict):
                def to(self, device):
                    return self
            return Encoded(input_ids=torch.tensor([[1]]), attention_mask=torch.ones((1, 1)))

        def decode(self, tokens, **kwargs):
            return str(tokens.tolist())

    original = model._beam_search
    widths = ControlledScores()

    def controlled(input_ids, beam_scorer, *args, **kwargs):
        kwargs["logits_processor"].append(widths)
        return original(input_ids, beam_scorer, *args, **kwargs)

    model._beam_search = controlled
    results = complete_chat_candidates(
        model, Tokenizer(), [], num_beams=4, num_return_sequences=2,
        beam_patience=factor, max_new_tokens=25, length_penalty=2,
    )
    assert len(results) == 2
    assert observed == [target]
    assert all(width == 4 for width in widths.widths)


def test_patience_respects_max_length_and_restores_override_on_failure():
    model = tiny_model()
    output, widths = run_search(model, 8, max_new_tokens=2)
    assert output.shape == (2, 3)
    assert widths == [2, 2]
    original = model._beam_search
    with pytest.raises(RuntimeError, match="failure"), patience_beam_search(model, 4):
        raise RuntimeError("failure")
    assert model._beam_search == original
    assert "_beam_search" not in model.__dict__


def test_generation_path_rounds_target_and_restores_existing_override():
    model = tiny_model()
    original = model._beam_search
    targets = []

    def existing_override(input_ids, beam_scorer, *args, **kwargs):
        targets.append(beam_scorer._beam_hyps[0].num_beams)
        return original(input_ids, beam_scorer, *args, **kwargs)

    model._beam_search = existing_override

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            class Encoded(dict):
                def to(self, device):
                    return self
            return Encoded(input_ids=torch.tensor([[1]]), attention_mask=torch.ones((1, 1)))

        def decode(self, tokens, **kwargs):
            return str(tokens.tolist())

    results = complete_chat_candidates(
        model, Tokenizer(), [], num_beams=2, num_return_sequences=2,
        beam_patience=1.1, max_new_tokens=2,
    )
    assert len(results) == 2
    assert targets == [3]
    assert model._beam_search is existing_override


@pytest.mark.parametrize("value", [0, 0.9, float("nan"), float("inf")])
def test_invalid_patience(value):
    with pytest.raises(ValueError, match="Beam patience"):
        validate_beam_patience(value, num_beams=2, temperature=0)


def test_cli_validation_and_generation_validation(monkeypatch):
    for parser, prefix in ((chat.parse_args, ["chat", "hello"]),
                           (eval_threejs.parse_args, ["eval"]),
                           (benchmark_threejs.parse_args, ["benchmark", "--adapter", "coding"])):
        monkeypatch.setattr("sys.argv", [*prefix, "--num-beams", "4", "--beam-patience", "1.5"])
        assert parser().beam_patience == 1.5
        monkeypatch.setattr("sys.argv", [*prefix, "--num-beams", "4", "--beam-patience", "nan"])
        with pytest.raises(SystemExit):
            parser()
        monkeypatch.setattr("sys.argv", [*prefix, "--num-beams", "4", "--temperature", "0.5",
                                         "--beam-patience", "2"])
        with pytest.raises(SystemExit):
            parser()
    with pytest.raises(ValueError, match="deterministic"):
        complete_chat_candidates(None, None, [], num_beams=1, beam_patience=2)


def test_benchmark_forwards_patience_to_both_policies(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--num-beams", "4", "--beam-patience", "1.5",
        "--output-dir", str(tmp_path),
    ])
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text(json.dumps({}), encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--base"], tmp_path / "prompts", args)
    assert all(command[command.index("--beam-patience") + 1] == "1.5" for command in commands)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_canonical_stopping_reaches_transformers_beam_scorer(enabled, temperature):
    model = tiny_model()
    model.generation_config.early_stopping = True
    observed = []
    original = model._beam_search

    def record_stopping(input_ids, beam_scorer, *args, **kwargs):
        observed.append(beam_scorer._beam_hyps[0].early_stopping)
        return original(input_ids, beam_scorer, *args, **kwargs)

    model._beam_search = record_stopping

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            class Encoded(dict):
                def to(self, device):
                    return self
            return Encoded(input_ids=torch.tensor([[1]]), attention_mask=torch.ones((1, 1)))

        def decode(self, tokens, **kwargs):
            return str(tokens.tolist())

    complete_chat_candidates(
        model, Tokenizer(), [], num_beams=2, max_new_tokens=2,
        beam_early_stopping_never=enabled, temperature=temperature,
    )
    assert observed == ["never" if enabled else True]


def test_canonical_stopping_cli_validation_and_generation_validation(monkeypatch):
    flag = "--beam-early-stopping-never"
    for parser, prefix in ((chat.parse_args, ["chat", "hello"]),
                           (eval_threejs.parse_args, ["eval"]),
                           (benchmark_threejs.parse_args, ["benchmark", "--adapter", "coding"])):
        monkeypatch.setattr("sys.argv", [*prefix, "--num-beams", "4", flag])
        assert parser().beam_early_stopping_never
        monkeypatch.setattr("sys.argv", [*prefix, "--num-beams", "1", flag])
        with pytest.raises(SystemExit):
            parser()
        monkeypatch.setattr("sys.argv", [*prefix, "--num-beams", "4", flag, "--beam-patience", "1"])
        with pytest.raises(SystemExit):
            parser()
    with pytest.raises(ValueError, match="at least two beams"):
        complete_chat_candidates(None, None, [], beam_early_stopping_never=True)
    with pytest.raises(ValueError, match="beam-patience"):
        complete_chat_candidates(
            None, None, [], num_beams=2, beam_early_stopping_never=True, beam_patience=1,
        )


def test_benchmark_forwards_canonical_stopping_to_both_policies(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--num-beams", "4",
        "--beam-early-stopping-never", "--output-dir", str(tmp_path),
    ])
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text(json.dumps({}), encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--base"], tmp_path / "prompts", args)
    assert all("--beam-early-stopping-never" in command for command in commands)
