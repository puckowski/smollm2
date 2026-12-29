import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, LogitsProcessor

from smollm2_lora.modeling import (
    AdapterContrastiveProcessor,
    ReasoningTemperatureProcessor,
    complete_chat_candidates,
    set_lora_strength,
)
from smollm2_lora.verifier_beam import BeamVerifier, VerifierBeamProcessor


class Tokenizer:
    eos_token_id = 0

    def apply_chat_template(self, *args, **kwargs):
        class Encoded(dict):
            def to(self, device):
                return self

        return Encoded(input_ids=torch.tensor([[1, 2]]))

    def decode(self, tokens, skip_special_tokens=True):
        return "".join({3: "Plan: test\n", 4: "HTML:", 5: "<html>", 6: "```html\n"}.get(int(t), "")
                       for t in tokens)


@pytest.mark.parametrize("use_rslora", [False, True])
def test_lora_strength_scales_delta_and_preserves_other_adapters(use_rslora):
    base = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False))
    model = get_peft_model(base, LoraConfig(
        r=2, lora_alpha=4, target_modules=["0"], init_lora_weights=False,
        use_rslora=use_rslora,
    )).eval()
    model.add_adapter("reasoning", LoraConfig(
        r=2, lora_alpha=3, target_modules=["0"], init_lora_weights=False,
    ))
    model.base_model.set_adapter(["default", "reasoning"])
    inputs = torch.randn(2, 4)
    with torch.inference_mode():
        original = model(inputs)
        set_lora_strength(model, 0)
        without_coding = model(inputs)
        set_lora_strength(model, 0.5)
        half = model(inputs)
        set_lora_strength(model, 2)
        double = model(inputs)
        set_lora_strength(model, 1)
        restored = model(inputs)
    torch.testing.assert_close(half, without_coding + 0.5 * (original - without_coding))
    torch.testing.assert_close(double, without_coding + 2 * (original - without_coding))
    torch.testing.assert_close(restored, original)
    assert not torch.allclose(original, without_coding)


def test_lora_strength_rejects_unsupported_adapter():
    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3)),
        LoraConfig(r=2, target_modules=["0"], bias="all"),
    )
    with pytest.raises(ValueError, match="trained bias"):
        set_lora_strength(model, 0.5)


def test_processor_switches_each_candidate_independently():
    processor = ReasoningTemperatureProcessor(Tokenizer(), 2, 0.5, 0.0)
    scores = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    result = processor(torch.tensor([[1, 2, 3, 4], [1, 2, 3, 3]]), scores)
    torch.testing.assert_close(result[0], torch.tensor([-float("inf"), -float("inf"), 3.0]))
    torch.testing.assert_close(result[1], torch.tensor([2.0, 4.0, 6.0]))


def test_processor_uses_code_temperature_for_direct_html():
    processor = ReasoningTemperatureProcessor(Tokenizer(), 2, 0.0, 0.5)
    result = processor(torch.tensor([[1, 2, 5]]), torch.tensor([[1.0, 2.0, 3.0]]))
    torch.testing.assert_close(result[0], torch.tensor([2.0, 4.0, 6.0]))


def test_processor_switches_after_code_fence_not_prompt():
    processor = ReasoningTemperatureProcessor(Tokenizer(), 2, 0.5, 1.0)
    scores = torch.tensor([[1.0, 2.0, 3.0]])
    torch.testing.assert_close(
        processor(torch.tensor([[4, 5, 3]]), scores.clone())[0], scores[0] / 0.5
    )
    torch.testing.assert_close(
        processor(torch.tensor([[4, 5, 3, 6]]), scores.clone())[0], scores[0]
    )


def test_omitting_reasoning_temperature_keeps_existing_generation():
    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            assert kwargs["do_sample"]
            assert kwargs["temperature"] == 0.7
            assert "logits_processor" not in kwargs
            return torch.tensor([[1, 2, 3]])

    assert complete_chat_candidates(
        Model(), Tokenizer(), [], temperature=0.7
    ) == ["Plan: test"]


def test_repetition_penalty_reaches_transformers_generation(monkeypatch):
    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=None, pad_token_id=0,
    )).eval()
    generate = model.generate
    scores = []

    def capture_scores(**kwargs):
        result = generate(**kwargs, output_scores=True, return_dict_in_generate=True)
        scores.append(result.scores[0][0])
        return result.sequences

    monkeypatch.setattr(model, "generate", capture_scores)
    for penalty in (1.0, 0.95):
        complete_chat_candidates(
            model, Tokenizer(), [], max_new_tokens=1, repetition_penalty=penalty,
        )
    expected = scores[0][1] * 0.95 if scores[0][1] < 0 else scores[0][1] / 0.95
    torch.testing.assert_close(scores[1][1], expected)
    torch.testing.assert_close(scores[1][3], scores[0][3])


def test_low_temperature_four_beams_use_transformers_sampling(monkeypatch):
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=None, pad_token_id=0,
    )).eval()
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    generate = model.generate
    calls = []

    def checked_generate(**kwargs):
        calls.append(kwargs)
        return generate(**kwargs)

    class NumericTokenizer(Tokenizer):
        def decode(self, tokens, skip_special_tokens=True):
            return ",".join(str(int(token)) for token in tokens)

    monkeypatch.setattr(model, "generate", checked_generate)
    outputs = []
    for seed in (1, 2, 1):
        torch.manual_seed(seed)
        outputs.append(complete_chat_candidates(
            model, NumericTokenizer(), [], max_new_tokens=5,
            temperature=0.1, num_beams=4, num_return_sequences=1,
        ))
    assert all(call["do_sample"] and call["num_beams"] == 4
               and call["temperature"] == 0.1 for call in calls)
    assert outputs[0] == outputs[2]
    assert outputs[0] != outputs[1]


def test_reasoning_prefix_is_conditioned_on_and_preserves_exact_whitespace():
    prefix = "Plan: select the cube.\n\nHTML:\n"

    class PrefixTokenizer(Tokenizer):
        all_special_ids = (0,)

        def apply_chat_template(self, *args, **kwargs):
            encoded = super().apply_chat_template(*args, **kwargs)
            encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
            return encoded

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [3, 4] if text == prefix else [0]

        def decode(self, tokens, **kwargs):
            return prefix if tokens.tolist() == [3, 4] else "  <html>"

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            ids = kwargs["input_ids"]
            assert ids.tolist() == [[1, 2, 3, 4]]
            assert kwargs["attention_mask"].tolist() == [[1, 1, 1, 1]]
            assert kwargs["max_new_tokens"] == 5
            assert kwargs["logits_processor"][0](ids, torch.tensor([[2.0, 1.0]])).tolist() == [
                [2.0, -torch.inf],
            ]
            return torch.tensor([[1, 2, 3, 4, 5]])

    assert complete_chat_candidates(
        Model(), PrefixTokenizer(), [], reasoning_prefix=prefix,
        max_new_tokens=5, temperature=0, reasoning_temperature=0.7,
    ) == [prefix + "  <html>"]
    with pytest.raises(ValueError, match="no special tokens"):
        complete_chat_candidates(Model(), PrefixTokenizer(), [], reasoning_prefix="<eos>")


@pytest.mark.parametrize("reasoning,code", [(0.8, 0.0), (0.0, 0.8), (0.8, 0.4)])
def test_separate_temperatures_generate_multiple_candidates(reasoning, code):
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=0, pad_token_id=0,
    )).eval()
    result = complete_chat_candidates(
        model, Tokenizer(), [{"role": "user", "content": "test"}],
        max_new_tokens=3, temperature=code, reasoning_temperature=reasoning,
        num_return_sequences=2,
    )
    assert len(result) == 2


def test_separate_temperatures_reject_beams_and_invalid_values():
    with pytest.raises(ValueError, match="num_beams=1"):
        complete_chat_candidates(None, None, [], temperature=0.0,
                                 reasoning_temperature=0.7, num_beams=2)
    with pytest.raises(ValueError, match="finite and non-negative"):
        complete_chat_candidates(None, None, [], reasoning_temperature=float("nan"))


def test_adapter_contrastive_matches_uncached_base_with_mask_and_keeps_suppression():
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    )).eval()
    prefixes = [torch.tensor([[0, 2, 3]]), torch.tensor([[0, 2, 3, 4]])]
    masks = [torch.tensor([[0, 1, 1]]), torch.tensor([[0, 1, 1, 1]])]
    with torch.inference_mode():
        references = [
            base(
                ids, attention_mask=mask, use_cache=False,
                position_ids=(mask.cumsum(-1) - 1).masked_fill(mask == 0, 1),
            ).logits[:, -1]
            for ids, mask in zip(prefixes, masks, strict=True)
        ]
        adapted = get_peft_model(base, LoraConfig(
            r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
            init_lora_weights=False,
        )).eval()
        processor = AdapterContrastiveProcessor(adapted, masks[0])
        expert = torch.tensor([[0.0, -2.0, -3.0, -torch.inf, -4.0, -5.0, -6.0, -7.0]])
        for ids, logits in zip(prefixes, references, strict=True):
            actual = processor(ids, expert)
            torch.testing.assert_close(actual[:, :2], expert[:, :2] - 0.5 * logits[:, :2])
            assert torch.isneginf(actual[:, 2:]).all()
        result = complete_chat_candidates(
            adapted, Tokenizer(), [], max_new_tokens=3, adapter_contrastive=True,
        )
        assert len(result) == 1


def test_verifier_changes_which_prefix_survives_beam_search():
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=0, pad_token_id=0,
    )).eval()
    tokens = {3: "plain", 4: "other", 5: "<html>", 6: "</html>"}

    class BeamTokenizer:
        def batch_decode(self, sequences, **kwargs):
            return ["".join(tokens.get(token, "") for token in row) for row in sequences]

    class ControlledScores(LogitsProcessor):
        def __call__(self, input_ids, scores):
            fixed = torch.full_like(scores, -torch.inf)
            if input_ids.shape[-1] == 1:
                fixed[:, 3:6] = scores.new_tensor([-0.90, -1.00, -1.03])
            else:
                fixed[:, 6] = -0.1
                fixed[:, 7] = -2
            return fixed

    verified = []

    def score_page(html):
        verified.append(html)
        return 1.0

    verifier = BeamVerifier(2, score_page)
    processor = VerifierBeamProcessor(BeamTokenizer(), 1, verifier)
    options = {"num_beams": 2, "max_new_tokens": 2, "length_penalty": 0, "early_stopping": "never"}
    prompt = torch.tensor([[1]])
    assert model.generate(prompt, logits_processor=[ControlledScores()], **options).tolist() == [
        [1, 3, 6]
    ]
    assert model.generate(
        prompt, logits_processor=[ControlledScores(), processor], **options,
    ).tolist() == [[1, 5, 6]]
    assert verifier.score("<html></html>```") == 1.0
    assert verified == ["<html></html>"]


def test_threejs_verifier_scores_partial_structure_and_completed_browser_result():
    verified = []

    def score_page(html):
        verified.append(html)
        return 0.8

    verifier = BeamVerifier(2, score_page, threejs_structure=True)
    prefix = "<html><script>const scene = new THREE.Scene();"
    assert verifier.score("new THREE.Scene() " + prefix) == pytest.approx(0.5 / 6)
    assert verifier.score("new THREE.Scene() <html>") == 0
    page = prefix + "new PerspectiveCamera();</script></html>"
    assert verifier.score(page + "new Mesh()") == pytest.approx(0.5 * 2 / 6 + 0.4)
    assert verifier.score(page + " trailing text") == pytest.approx(0.5 * 2 / 6 + 0.4)
    assert verified == [page]
    assert verifier.score("<html></html><script>new THREE.Scene()") == 0.4
    full = (
        "<html><script>new Scene();new OrthographicCamera();new WebGLRenderer();"
        "new Mesh();renderer.setAnimationLoop(animate);"
        "window.addEventListener('resize', resize);</script></html>"
    )
    assert verifier.score(full) == pytest.approx(0.9)
    assert BeamVerifier(2, score_page).score("<html><script>") == pytest.approx(0.1)


def test_threejs_verifier_changes_beam_proposal_scores():
    class BeamTokenizer:
        def batch_decode(self, sequences, **kwargs):
            tokens = {1: "<html><script>", 2: "new THREE.Scene()", 3: "plain"}
            return ["".join(tokens.get(token, "") for token in row) for row in sequences]

    verifier = BeamVerifier(2, lambda _: 0, threejs_structure=True)
    processor = VerifierBeamProcessor(BeamTokenizer(), 0, verifier)
    scores = torch.tensor([[-float("inf"), -float("inf"), -1.05, -1.0]])
    adjusted = processor(torch.tensor([[1]]), scores)
    assert adjusted[0, 2] > adjusted[0, 3]


def test_reasoning_chat_forwards_temperatures(monkeypatch, capsys):
    from smollm2_lora import reasoning

    class Model:
        def eval(self):
            pass

    calls = []
    monkeypatch.setattr("sys.argv", [
        "reasoning", "chat", "prompt", "--coding-adapter", "coding",
        "--reasoning-adapter", "reasoning", "--temperature", "0.2",
        "--reasoning-temperature", "0.7",
    ])
    monkeypatch.setattr(reasoning, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(reasoning, "load_stacked_model", lambda *args, **kwargs: Model())
    monkeypatch.setattr(
        reasoning, "complete_chat", lambda *args, **kwargs: calls.append(kwargs) or "answer"
    )
    reasoning.main()
    assert calls[0]["temperature"] == 0.2
    assert calls[0]["reasoning_temperature"] == 0.7
    assert capsys.readouterr().out.strip() == "answer"
