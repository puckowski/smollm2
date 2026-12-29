import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from smollm2_lora import benchmark_threejs, chat, eval_threejs
from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.lookahead import MultiTokenLookaheadProcessor
from smollm2_lora.modeling import complete_chat_candidates


class RolloutModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids, **kwargs):
        self.calls += 1
        logits = torch.zeros(input_ids.shape[0], 1, 5)
        logits[input_ids[:, 2] == 3, 0, 0] = 30
        return SimpleNamespace(logits=logits, past_key_values=None)


def processor(model, max_length=10, eos=None, suppress=None):
    return MultiTokenLookaheadProcessor(
        model, torch.ones(1, 2, dtype=torch.long), max_length, eos or [],
        1.0, 0, suppress or [],
    )


def test_uncertain_position_can_choose_second_best_future():
    model = RolloutModel()
    scores = torch.tensor([[-torch.inf, -torch.inf, 0.0, -0.1, -0.2]])
    result = processor(model)(torch.tensor([[0, 1]]), scores)
    assert result.argmax(-1).item() == 3
    assert torch.isneginf(result[0, [0, 1, 2, 4]]).all()
    assert model.calls == 7


def test_confident_or_final_position_does_not_run_rollout():
    model = RolloutModel()
    scores = torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(processor(model)(torch.tensor([[0, 1]]), scores), scores)
    scores = torch.zeros(1, 5)
    torch.testing.assert_close(processor(model, max_length=3)(torch.tensor([[0, 1]]), scores), scores)
    assert model.calls == 0


def test_entropy_trigger_uses_nats(monkeypatch):
    p = processor(RolloutModel())
    depths = []
    monkeypatch.setattr(p, "_rollout", lambda ids, candidates, depth: (
        depths.append(depth) or torch.zeros(len(candidates))
    ))
    ids = torch.tensor([[0, 1]])
    p(ids, torch.tensor([[0.75, 0.2, 0.05]]).log())
    assert not depths
    p(ids, torch.tensor([[0.7, 0.2, 0.1]]).log())
    assert depths == [7]


def test_eos_and_suppressed_rollout_tokens():
    class Model:
        def __call__(self, input_ids, **kwargs):
            logits = torch.full((input_ids.shape[0], 1, 5), -100.0)
            logits[:, 0, 4] = 100
            logits[:, 0, 0] = 10
            return SimpleNamespace(logits=logits, past_key_values=None)

    p = processor(Model(), eos=[0], suppress=[4])
    futures = p._rollout(torch.tensor([[0, 1]]), torch.tensor([0, 2]), 5)
    torch.testing.assert_close(futures, torch.tensor([0.0, 0.0]))


def test_rollout_respects_no_repeat_ngram():
    class Model:
        def __call__(self, input_ids, **kwargs):
            logits = torch.full((input_ids.shape[0], 1, 5), -100.0)
            logits[:, 0, 2] = 100
            logits[:, 0, 3] = 10
            return SimpleNamespace(logits=logits, past_key_values=None)

    p = MultiTokenLookaheadProcessor(
        Model(), torch.ones(1, 2, dtype=torch.long), 5, [], 1.0, 1, [],
    )
    # Token 2 already occurs in the prefix; token 3 must be selected instead.
    torch.testing.assert_close(
        p._rollout(torch.tensor([[1, 2]]), torch.tensor([4]), 1), torch.tensor([0.0])
    )


def test_real_model_generation_supports_lookahead_and_padding():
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
        model, Tokenizer(), [], max_new_tokens=3, multi_token_lookahead=True,
        no_repeat_ngram_size=2, repetition_penalty=1.1,
    )
    assert len(result) == 1


@pytest.mark.parametrize("module,argv", [
    (chat, ["chat", "prompt"]),
    (eval_threejs, ["eval", "--num-beams", "1", "--num-candidates", "1"]),
    (benchmark_threejs, ["benchmark", "--adapter", "coding"]),
])
def test_cli_validates_lookahead_modes(monkeypatch, module, argv):
    monkeypatch.setattr("sys.argv", argv + ["--multi-token-lookahead"])
    assert module.parse_args().multi_token_lookahead
    monkeypatch.setattr("sys.argv", argv + ["--multi-token-lookahead", "--temperature", "0.5"])
    with pytest.raises(SystemExit):
        module.parse_args()


@pytest.mark.parametrize("extra", [
    ["--num-beams", "2"],
    ["--num-candidates", "2"],
    ["--adapter-contrastive"],
    ["--thinking-budget", "10", "--reasoning-adapter", "reasoning"],
])
def test_benchmark_rejects_incompatible_modes(monkeypatch, extra):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--multi-token-lookahead", *extra,
    ])
    with pytest.raises(SystemExit):
        benchmark_threejs.parse_args()


def test_benchmark_forwards_lookahead_only_to_fine_tune(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--output-dir", str(tmp_path),
        "--multi-token-lookahead",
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
    assert "--multi-token-lookahead" in commands[0]
    assert "--multi-token-lookahead" not in commands[1]


def test_evaluation_forwards_and_records_lookahead(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--num-beams", "1",
        "--num-candidates", "1", "--multi-token-lookahead",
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
    assert calls[0]["multi_token_lookahead"] is True
    assert report["settings"]["multi_token_lookahead"] is True
