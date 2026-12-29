import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from smollm2_lora import benchmark_threejs, chat, eval_threejs
from smollm2_lora.adaptive_branching import adaptive_generate, entropy_width
from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.modeling import complete_chat_candidates


@pytest.mark.parametrize(("entropy", "width"), [
    (0.0, 1), (0.2999, 1), (0.3, 2), (0.7999, 2),
    (0.8, 4), (1.5, 4), (1.5001, 8),
])
def test_entropy_thresholds(entropy, width):
    assert entropy_width(entropy) == width


class BranchModel:
    def __init__(self):
        self.batches = []

    def __call__(self, input_ids, **kwargs):
        self.batches.append(input_ids.shape[0])
        logits = torch.full((len(input_ids), 1, 5), -torch.inf)
        if input_ids.shape[1] == 1:
            logits[:, 0, 1] = 0
            logits[:, 0, 2] = -0.1
        else:
            for row, tokens in enumerate(input_ids):
                if tokens[-1] == 1:
                    logits[row, 0, 0] = 0
                    logits[row, 0, 3] = 0
                else:
                    logits[row, 0, 0] = 0
        return SimpleNamespace(logits=logits, past_key_values=None)


def generate(model, **kwargs):
    return adaptive_generate(
        model, torch.tensor([[4]]), torch.ones(1, 1, dtype=torch.long),
        max_new_tokens=kwargs.get("max_new_tokens", 2),
        eos_token_ids=kwargs.get("eos_token_ids", [0]),
        repetition_penalty=1.0, no_repeat_ngram_size=kwargs.get("no_repeat_ngram_size", 0),
        suppress_tokens=kwargs.get("suppress_tokens", []),
    )


def test_branching_finds_better_continuation_and_stops_at_eos():
    model = BranchModel()
    assert generate(model).tolist() == [[4, 2, 0]]
    assert model.batches == [1, 2]


@pytest.mark.parametrize(("probabilities", "width"), [
    ([0.999] + [0.001 / 7] * 7, 1),
    ([0.94] + [0.06 / 7] * 7, 2),
    ([0.7] + [0.3 / 7] * 7, 4),
    ([0.125] * 8, 8),
])
def test_actual_distribution_controls_live_width(probabilities, width):
    class Model:
        def __init__(self):
            self.batches = []

        def __call__(self, input_ids, **kwargs):
            self.batches.append(len(input_ids))
            logits = torch.tensor(probabilities).log().view(1, 1, -1).expand(len(input_ids), -1, -1)
            return SimpleNamespace(logits=logits, past_key_values=None)

    model = Model()
    generate(model, eos_token_ids=[])
    assert model.batches == [1, width]


def test_suppression_and_ngram_constraints_apply():
    assert generate(BranchModel(), suppress_tokens=[2]).tolist() == [[4, 1, 0]]
    with pytest.raises(ValueError, match="no allowed next token"):
        generate(BranchModel(), suppress_tokens=[1, 2])


def test_ngram_blocks_repeated_token():
    class Model:
        def __call__(self, input_ids, **kwargs):
            logits = torch.tensor([[[0.0, 10.0, 1.0, -100.0, -100.0]]]).expand(
                len(input_ids), -1, -1
            )
            return SimpleNamespace(logits=logits, past_key_values=None)

    assert generate(Model(), no_repeat_ngram_size=1, eos_token_ids=[]).tolist() == [[4, 1, 2]]


def test_real_model_cache_and_padded_prompt():
    torch.manual_seed(1)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=0, pad_token_id=0,
    )).eval()

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            class Encoded(dict):
                def to(self, device):
                    return self
            return Encoded(input_ids=torch.tensor([[0, 1, 2]]),
                           attention_mask=torch.tensor([[0, 1, 1]]))

        def decode(self, tokens, **kwargs):
            return str(tokens.tolist())

    result = complete_chat_candidates(
        model, Tokenizer(), [], max_new_tokens=3, entropy_adaptive_branching=True,
        no_repeat_ngram_size=2, repetition_penalty=1.1,
    )
    assert len(result) == 1
    ids = torch.tensor([[0, 1, 2]])
    mask = torch.tensor([[0, 1, 1]])

    class NoCache:
        def __call__(self, **kwargs):
            kwargs["use_cache"] = False
            return model(**kwargs)

    options = {
        "max_new_tokens": 5, "eos_token_ids": [], "repetition_penalty": 1.1,
        "no_repeat_ngram_size": 2, "suppress_tokens": [],
    }
    torch.testing.assert_close(
        adaptive_generate(model, ids, mask, **options),
        adaptive_generate(NoCache(), ids, mask, **options),
    )


@pytest.mark.parametrize("module,argv", [
    (chat, ["chat", "prompt"]),
    (eval_threejs, ["eval", "--num-beams", "1", "--num-candidates", "1"]),
    (benchmark_threejs, ["benchmark", "--adapter", "coding"]),
])
def test_cli_flag_and_validation(monkeypatch, module, argv):
    monkeypatch.setattr("sys.argv", argv + ["--entropy-adaptive-branching"])
    assert module.parse_args().entropy_adaptive_branching
    monkeypatch.setattr("sys.argv", argv + ["--entropy-adaptive-branching", "--temperature", "0.5"])
    with pytest.raises(SystemExit):
        module.parse_args()


@pytest.mark.parametrize("extra", [
    ["--num-beams", "2"], ["--num-candidates", "2"], ["--adapter-contrastive"],
    ["--multi-token-lookahead"], ["--length-penalty", "1"],
    ["--thinking-budget", "10", "--reasoning-adapter", "reasoning"],
])
def test_benchmark_rejects_incompatible_modes(monkeypatch, extra):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--entropy-adaptive-branching", *extra,
    ])
    with pytest.raises(SystemExit):
        benchmark_threejs.parse_args()


def test_benchmark_forwards_flag_only_to_fine_tune(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--output-dir", str(tmp_path),
        "--entropy-adaptive-branching",
    ])
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--base"], tmp_path / "prompts", args)
    assert "--entropy-adaptive-branching" in commands[0]
    assert "--entropy-adaptive-branching" not in commands[1]


def test_evaluation_forwards_and_records_flag(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--num-beams", "1",
        "--num-candidates", "1", "--entropy-adaptive-branching",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    calls = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: calls.append(kwargs) or ["<html></html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            return RewardBreakdown(
                reward=0, loads=0, visual=0, behavior=0, requirements=0,
                compatibility=0, quality=0,
            )

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert calls[0]["entropy_adaptive_branching"] is True
    assert report["settings"]["entropy_adaptive_branching"] is True
