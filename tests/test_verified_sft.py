import json
from pathlib import Path

import pytest
import torch

from smollm2_lora import modeling, verified_sft
from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.verified_sft_cache import VerifiedSFTScoreCache
from smollm2_lora.verified_sft_data import audit_verified_sft_records


def result(*, syntax_failure=False, runtime_exception=False, errors=(), **overrides):
	values = {
		"reward": 0,
		"loads": 0,
		"visual": 0,
		"behavior": 0,
		"requirements": 0,
		"compatibility": 0,
		"quality": 0,
		"syntax_failure": syntax_failure,
		"runtime_exception": runtime_exception,
		"errors": errors,
	}
	values.update(overrides)
	return RewardBreakdown(
		**values,
	)


def record(prompt: str, completion: str) -> dict:
	return {"messages": [
		{"role": "system", "content": "Write HTML."},
		{"role": "user", "content": prompt},
		{"role": "assistant", "content": completion},
	]}


def test_audit_filters_syntax_and_runtime_failures() -> None:
	records = [record("clean", "ok"), record("syntax", "bad"), record("runtime", "boom")]
	progress = []
	outcomes = {
		"ok": result(),
		"bad": result(syntax_failure=True, errors=("SyntaxError",)),
		"boom": result(runtime_exception=True, errors=("ReferenceError",)),
	}

	clean, report = audit_verified_sft_records(
		records,
		lambda completion, prompt: outcomes[completion],
		lambda checked, clean_count, rejected: progress.append(
			(checked, clean_count, rejected)
		),
	)

	assert clean == records[:1]
	assert report["metric"] == "syntax_runtime_error_rate"
	assert report["error_loss"] == pytest.approx(2 / 3)
	assert report["syntax_errors"] == 1
	assert report["runtime_errors"] == 1
	assert [failure["index"] for failure in report["failures"]] == [1, 2]
	assert progress == [(1, 1, 0), (2, 1, 1), (3, 1, 2)]


def test_benchmark_profile_filters_clean_but_low_quality_targets() -> None:
	records = [record("strong", "strong"), record("blank", "blank")]
	strong = result(
		reward=0.8,
		loads=1,
		visual=1,
		behavior=1,
		requirements=1,
		compatibility=1,
		quality=1,
		complete_document=True,
		has_javascript=True,
		valid_imports=True,
		scene_created=True,
		camera_created=True,
		renderer_created=True,
		blank_canvas=False,
		missing_core_behavior=False,
	)
	blank = result(
		reward=0.3,
		complete_document=True,
		has_javascript=True,
		valid_imports=True,
		scene_created=True,
		camera_created=True,
		renderer_created=True,
		blank_canvas=True,
	)

	clean, report = audit_verified_sft_records(
		records,
		lambda completion, prompt: {"strong": strong, "blank": blank}[completion],
		quality_profile="benchmark",
	)

	assert clean == records[:1]
	assert report["metric"] == "benchmark_quality_rejection_rate"
	assert report["quality_profile"] == "benchmark"
	assert report["rejection_counts"]["blank_canvas"] == 1
	assert report["rejection_counts"]["low_browser_reward"] == 1


def test_score_cache_reuses_browser_result_across_thresholds(tmp_path: Path) -> None:
	cache_path = tmp_path / "scores.sqlite3"
	records = [record("task", "target")]
	calls = []
	scored = result(
		reward=0.8,
		loads=1,
		requirements=1,
		quality=1,
		complete_document=True,
		has_javascript=True,
		valid_imports=True,
		scene_created=True,
		camera_created=True,
		renderer_created=True,
		blank_canvas=False,
		missing_core_behavior=False,
	)

	def score(completion, prompt):
		calls.append((completion, prompt))
		return scored

	first_cache = VerifiedSFTScoreCache(cache_path, score, {"timeout_ms": 8000})
	first_clean, _ = audit_verified_sft_records(
		records,
		first_cache.score,
		quality_profile="benchmark",
		min_browser_reward=0.7,
	)
	first_cache.close()

	second_cache = VerifiedSFTScoreCache(cache_path, score, {"timeout_ms": 8000})
	second_clean, second_report = audit_verified_sft_records(
		records,
		second_cache.score,
		quality_profile="benchmark",
		min_browser_reward=0.9,
	)

	assert first_clean == records
	assert second_clean == []
	assert second_report["rejection_counts"]["low_browser_reward"] == 1
	assert calls == [("target", "task")]
	assert second_cache.hits == 1
	assert second_cache.misses == 0
	second_cache.close()


def test_score_cache_retries_browser_hard_timeouts(tmp_path: Path) -> None:
	cache_path = tmp_path / "scores.sqlite3"
	timeout = result(runtime_exception=True, errors=("browser: hard timeout after 25000 ms",))
	verified = result()
	outcomes = iter((timeout, verified))
	cache = VerifiedSFTScoreCache(cache_path, lambda *_: next(outcomes), {})

	assert cache.score("target", "task") == timeout
	assert cache.score("target", "task") == verified
	assert cache.misses == 2
	cache.close()

	reopened = VerifiedSFTScoreCache(
		cache_path,
		lambda *_: pytest.fail("A successfully verified result should be cached"),
		{},
	)
	assert reopened.score("target", "task") == verified
	assert reopened.hits == 1
	reopened.close()


def test_preflight_writes_artifacts_without_loading_model(monkeypatch, tmp_path: Path) -> None:
	source = tmp_path / "train.jsonl"
	source.write_text(json.dumps(record("task", "clean")) + "\n", encoding="utf-8")
	output = tmp_path / "output"

	class StubScorer:
		def __init__(self, **kwargs):
			pass

		def score(self, completion, prompt):
			return result()

		def close(self):
			pass

	monkeypatch.setattr("sys.argv", [
		"verified-sft", "--data", str(source), "--output-dir", str(output),
		"--preflight-only",
	])
	monkeypatch.setattr(verified_sft, "IsolatedBrowserRewardScorer", StubScorer)
	monkeypatch.setattr(
		verified_sft,
		"load_base_model",
		lambda *args, **kwargs: pytest.fail("Preflight must not load a model"),
	)

	verified_sft.main()

	verified = (output / "verified_sft_train.jsonl").read_text(encoding="utf-8")
	report = json.loads((output / "verified_sft_report.json").read_text(encoding="utf-8"))
	assert json.loads(verified) == record("task", "clean")
	assert report["error_loss"] == 0
	assert report["clean_records"] == 1


def test_completion_only_loss_uses_assistant_response_collator(monkeypatch, tmp_path: Path) -> None:
	source = tmp_path / "train.jsonl"
	source.write_text(json.dumps(record("task", "clean")) + "\n", encoding="utf-8")
	output = tmp_path / "output"
	collator_args = {}
	trainer_args = {}

	class StubTokenizer:
		def save_pretrained(self, output_dir):
			pass

	class StubScorer:
		def __init__(self, **kwargs):
			pass

		def score(self, completion, prompt):
			return result()

		def close(self):
			pass

	class StubTrainer:
		def __init__(self, **kwargs):
			trainer_args.update(kwargs)

		def train(self):
			pass

		def save_model(self, output_dir):
			pass

	monkeypatch.setattr("sys.argv", [
		"verified-sft", "--data", str(source), "--output-dir", str(output),
		"--completion-only-loss",
	])
	monkeypatch.setattr(verified_sft, "IsolatedBrowserRewardScorer", StubScorer)
	tokenizer = StubTokenizer()
	monkeypatch.setattr(verified_sft, "load_tokenizer", lambda model_id: tokenizer)
	monkeypatch.setattr(verified_sft, "load_base_model", lambda *args, **kwargs: object())
	monkeypatch.setattr(
		verified_sft, "prepare_model_for_kbit_training", lambda model, **kwargs: model,
	)
	monkeypatch.setattr(verified_sft, "LoraConfig", lambda **kwargs: kwargs)
	monkeypatch.setattr(verified_sft, "SFTConfig", lambda **kwargs: kwargs)
	monkeypatch.setattr(verified_sft, "SFTTrainer", StubTrainer)
	monkeypatch.setattr(verified_sft, "compute_dtype", lambda: torch.float32)
	monkeypatch.setattr(
		verified_sft,
		"DataCollatorForCompletionOnlyLM",
		lambda **kwargs: collator_args.update(kwargs) or "completion-collator",
	)

	verified_sft.main()

	assert collator_args == {
		"response_template": "<|im_start|>assistant\n",
		"tokenizer": tokenizer,
	}
	assert trainer_args["data_collator"] == "completion-collator"


@pytest.mark.parametrize("base_fp16", [False, True])
def test_base_model_precision_selection(monkeypatch, base_fp16: bool) -> None:
	calls = {}
	model = type("Model", (), {"config": type("Config", (), {})()})()
	monkeypatch.setattr(modeling, "require_cuda", lambda: None)
	monkeypatch.setattr(modeling, "compute_dtype", lambda **kwargs: torch.bfloat16)
	monkeypatch.setattr(modeling, "quantization_config", lambda **kwargs: "4bit")
	monkeypatch.setattr(
		modeling.AutoModelForCausalLM, "from_pretrained",
		lambda model_id, **kwargs: calls.update(kwargs) or model,
	)

	assert modeling.load_base_model("model", training=True, base_fp16=base_fp16) is model
	assert calls["quantization_config"] == (None if base_fp16 else "4bit")
	assert calls["torch_dtype"] == (torch.float16 if base_fp16 else torch.bfloat16)
	assert model.config.use_cache is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP16 mixed-precision training requires CUDA")
def test_fp16_base_training_and_adapter_continuation(monkeypatch, tmp_path: Path) -> None:
	from tokenizers import Tokenizer
	from tokenizers.models import WordLevel
	from tokenizers.pre_tokenizers import Whitespace
	from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

	source = tmp_path / "train.jsonl"
	source.write_text(json.dumps(record("task", "answer")) + "\n", encoding="utf-8")
	backend = Tokenizer(WordLevel(
		{"[UNK]": 0, "[EOS]": 1, "task": 2, "answer": 3, "Write": 4, "HTML": 5},
		unk_token="[UNK]",
	))
	backend.pre_tokenizer = Whitespace()
	tokenizer = PreTrainedTokenizerFast(
		tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]",
	)
	tokenizer.chat_template = (
		"{% for message in messages %}{{ message['content'] }} "
		"{% endfor %}{{ eos_token }}"
	)

	class StubScorer:
		def __init__(self, **kwargs):
			pass

		def score(self, completion, prompt):
			return result()

		def close(self):
			pass

	class CheckingTrainer(verified_sft.SFTTrainer):
		def train(self, *args, **kwargs):
			parameters = dict(self.model.named_parameters())
			base = {name: p for name, p in parameters.items() if "lora_" not in name}
			adapter = {name: p for name, p in parameters.items() if "lora_" in name}
			assert base and adapter
			assert all(p.dtype == torch.float16 and not p.requires_grad for p in base.values())
			assert all(p.dtype == torch.float32 and p.requires_grad for p in adapter.values())
			before = {name: p.detach().clone() for name, p in adapter.items()}
			result = super().train(*args, **kwargs)
			assert any(not torch.equal(p, before[name]) for name, p in adapter.items())
			assert all(p.dtype == torch.float16 for p in base.values())
			return result

	model_path = tmp_path / "tiny-model"
	LlamaForCausalLM(LlamaConfig(
		vocab_size=6, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
		num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
	)).save_pretrained(model_path)

	def load_tiny_model(model_id, *, training, base_fp16):
		assert training and base_fp16
		return modeling.load_base_model(str(model_path), training=training, base_fp16=base_fp16)

	monkeypatch.setattr(verified_sft, "IsolatedBrowserRewardScorer", StubScorer)
	monkeypatch.setattr(verified_sft, "load_tokenizer", lambda model_id: tokenizer)
	monkeypatch.setattr(verified_sft, "load_base_model", load_tiny_model)
	monkeypatch.setattr(
		verified_sft, "prepare_model_for_kbit_training",
		lambda *args, **kwargs: pytest.fail("FP16 weights must not be cast to FP32"),
	)
	monkeypatch.setattr(verified_sft, "SFTTrainer", CheckingTrainer)
	first_output = tmp_path / "first"
	for output, init_adapter in [(first_output, None), (tmp_path / "continued", first_output)]:
		argv = [
			"verified-sft", "--data", str(source), "--output-dir", str(output),
			"--base-fp16", "--max-steps", "1", "--batch-size", "1",
			"--gradient-accumulation-steps", "1", "--max-seq-length", "32",
		]
		if init_adapter is not None:
			argv += ["--init-adapter", str(init_adapter)]
		monkeypatch.setattr("sys.argv", argv)
		verified_sft.main()
		assert (output / "adapter_model.safetensors").is_file()


def test_verified_sft_loop_arguments_validation(monkeypatch) -> None:
	monkeypatch.setattr("sys.argv", ["verified-sft", "--loop-passes", "0"])
	with pytest.raises(SystemExit):
		verified_sft.parse_args()

	monkeypatch.setattr("sys.argv", ["verified-sft", "--loop-layers", "10", "14"])
	with pytest.raises(SystemExit):
		verified_sft.parse_args()

	monkeypatch.setattr(
		"sys.argv",
		["verified-sft", "--loop-passes", "2", "--loop-layers", "10", "14"],
	)
	args = verified_sft.parse_args()
	assert args.loop_passes == 2
	assert args.loop_layers == [10, 14]


def test_training_decoder_loop_matches_inference_and_preserves_adapter_keys(
	tmp_path: Path,
) -> None:
	from copy import deepcopy

	from peft import LoraConfig, PeftModel, get_peft_model
	from safetensors.torch import load_file
	from transformers import LlamaConfig, LlamaForCausalLM

	from smollm2_lora.looped_inference import (
		enable_decoder_loop,
		enable_training_decoder_loop,
	)

	torch.manual_seed(0)
	base = LlamaForCausalLM(LlamaConfig(
		vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
		num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
	))
	base.config.use_cache = False
	peft_config = LoraConfig(
		r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
		init_lora_weights=False,
	)
	train_model = get_peft_model(base, peft_config)
	infer_model = deepcopy(train_model).eval()

	assert enable_training_decoder_loop(train_model, 2, (1, 3)) == (1, 3)
	assert enable_decoder_loop(infer_model, 2, (1, 3)) == (1, 3)

	tokens = torch.tensor([[2, 3, 4, 5, 6]])
	with torch.no_grad():
		train_model.eval()
		train_logits = train_model(tokens, use_cache=False).logits
		infer_logits = infer_model(tokens, use_cache=False).logits
		torch.testing.assert_close(train_logits, infer_logits, atol=1e-6, rtol=1e-5)
		with pytest.raises(ValueError, match="use_cache=False"):
			train_model(tokens, use_cache=True)

	train_model.train()
	train_model.gradient_checkpointing_enable(
		gradient_checkpointing_kwargs={"use_reentrant": False}
	)
	train_model.enable_input_require_grads()
	loss_ckpt = train_model(input_ids=tokens, labels=tokens, use_cache=False).loss
	loss_ckpt.backward()
	grads_ckpt = {
		name: p.grad.detach().clone()
		for name, p in train_model.named_parameters()
		if p.requires_grad
	}

	train_model.zero_grad()
	train_model.gradient_checkpointing_disable()
	loss_plain = train_model(input_ids=tokens, labels=tokens, use_cache=False).loss
	loss_plain.backward()
	for name, p in train_model.named_parameters():
		if p.requires_grad:
			torch.testing.assert_close(grads_ckpt[name], p.grad, atol=1e-6, rtol=1e-5)

	decoder = train_model.get_base_model().model
	assert len(decoder.layers) == 4
	assert decoder.config.num_hidden_layers == 4
	adapter_dir = tmp_path / "looped-adapter"
	train_model.save_pretrained(adapter_dir)
	saved_keys = set(load_file(adapter_dir / "adapter_model.safetensors").keys())
	assert not any(".layers.4." in key or ".layers.5." in key for key in saved_keys)
	fresh_base = LlamaForCausalLM(base.config)
	reloaded = PeftModel.from_pretrained(fresh_base, str(adapter_dir))
	assert len(reloaded.get_base_model().model.layers) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Verified SFT training test requires CUDA")
def test_verified_sft_looped_training_with_init_adapter_and_kl(
	monkeypatch, tmp_path: Path,
) -> None:
	from peft import PeftModel
	from safetensors.torch import load_file
	from tokenizers import Tokenizer
	from tokenizers.models import WordLevel
	from tokenizers.pre_tokenizers import Whitespace
	from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

	source = tmp_path / "train.jsonl"
	source.write_text(json.dumps(record("task", "answer")) + "\n", encoding="utf-8")
	backend = Tokenizer(WordLevel(
		{"[UNK]": 0, "[EOS]": 1, "task": 2, "answer": 3, "Write": 4, "HTML": 5},
		unk_token="[UNK]",
	))
	backend.pre_tokenizer = Whitespace()
	tokenizer = PreTrainedTokenizerFast(
		tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]",
	)
	tokenizer.chat_template = (
		"{% for message in messages %}{{ message['content'] }} "
		"{% endfor %}{{ eos_token }}"
	)

	class StubScorer:
		def __init__(self, **kwargs):
			pass

		def score(self, completion, prompt):
			return result()

		def close(self):
			pass

	model_path = tmp_path / "tiny-model"
	LlamaForCausalLM(LlamaConfig(
		vocab_size=6, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
		num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
	)).save_pretrained(model_path)

	def load_tiny_model(model_id, *, training, base_fp16=False, base_bf16=False):
		return modeling.load_base_model(
			str(model_path), training=training, base_fp16=base_fp16, base_bf16=base_bf16,
		)

	monkeypatch.setattr(verified_sft, "IsolatedBrowserRewardScorer", StubScorer)
	monkeypatch.setattr(verified_sft, "load_tokenizer", lambda model_id: tokenizer)
	monkeypatch.setattr(verified_sft, "load_base_model", load_tiny_model)

	first_output = tmp_path / "init-adapter"
	monkeypatch.setattr("sys.argv", [
		"verified-sft", "--data", str(source), "--output-dir", str(first_output),
		"--base-fp16", "--max-steps", "1", "--batch-size", "1",
		"--gradient-accumulation-steps", "1", "--max-seq-length", "32",
	])
	verified_sft.main()

	looped_output = tmp_path / "looped-kl-run"
	monkeypatch.setattr("sys.argv", [
		"verified-sft", "--data", str(source), "--output-dir", str(looped_output),
		"--init-adapter", str(first_output), "--base-fp16",
		"--sft-kl-coef", "0.15", "--loop-passes", "2", "--loop-layers", "1", "3",
		"--max-steps", "1", "--batch-size", "1",
		"--gradient-accumulation-steps", "1", "--max-seq-length", "32",
	])
	verified_sft.main()

	report = json.loads((looped_output / "verified_sft_report.json").read_text(encoding="utf-8"))
	assert report["loop"] == {"passes": 2, "layers": [1, 3]}
	saved_keys = set(load_file(looped_output / "adapter_model.safetensors").keys())
	assert not any(".layers.4." in key or ".layers.5." in key for key in saved_keys)
	reloaded = PeftModel.from_pretrained(
		LlamaForCausalLM.from_pretrained(model_path), str(looped_output),
	)
	assert len(reloaded.get_base_model().model.layers) == 4
