import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from datasets import Dataset

from smollm2_lora import modeling, train


class StubTokenizer:
    eos_token_id = 1

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) + 2 for char in text]}

    def save_pretrained(self, output_dir: str) -> None:
        self.output_dir = output_dir


class StubTrainer:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.state = Namespace(best_model_checkpoint=None)

    def evaluate(self):
        return {"eval_loss": 0.7}

    def train(self) -> None:
        pass

    def save_model(self, output_dir: str) -> None:
        self.output_dir = output_dir


@pytest.mark.parametrize("completion_only,use_kl", [(False, False), (True, False), (True, True)])
def test_sft_completion_only_loss(monkeypatch, tmp_path: Path, completion_only, use_kl) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    backend = Tokenizer(models.BPE({char: index for index, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>")
    data_path = tmp_path / "train.jsonl"
    data_path.write_text("{}\n", encoding="utf-8")
    argv = ["train", "--data", str(data_path), "--output-dir", str(tmp_path / "output")]
    if completion_only:
        argv.append("--completion-only-loss")
    if use_kl:
        argv += ["--sft-kl-coef", "0.1"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(train, "load_tokenizer", lambda model_id: tokenizer)
    monkeypatch.setattr(tokenizer, "save_pretrained", lambda output_dir: None)
    monkeypatch.setattr(train, "load_base_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(train, "prepare_model_for_kbit_training", lambda model, **kwargs: model)
    monkeypatch.setattr(train, "load_dataset", lambda *args, **kwargs: [{"messages": []}])
    monkeypatch.setattr(train, "SFTConfig", lambda **kwargs: kwargs)
    calls = []

    def make_trainer(**kwargs):
        calls.append(kwargs)
        return StubTrainer(**kwargs)

    monkeypatch.setattr(train, "SFTTrainer", make_trainer)
    monkeypatch.setattr(train, "KLSFTTrainer", make_trainer)
    train.main()

    collator = calls[0].get("data_collator")
    if not completion_only:
        assert collator is None
        return
    prefix = (
        "<|im_start|>system\nrules<|im_end|>\n"
        "<|im_start|>user\nquestion<|im_end|>\n"
        "<|im_start|>assistant\nold answer<|im_end|>\n"
        "<|im_start|>user\nnew question<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    completion = "final answer<|im_end|>"
    ids = tokenizer(prefix + completion)["input_ids"]
    labels = collator([{"input_ids": ids}])["labels"][0].tolist()
    prefix_length = len(tokenizer(prefix)["input_ids"])
    assert labels[:prefix_length] == [-100] * prefix_length
    assert labels[prefix_length:] == ids[prefix_length:]


@pytest.mark.parametrize("mode", ["--dpo", "--rlvr-browser"])
def test_completion_only_loss_rejects_non_sft_modes(monkeypatch, capsys, mode):
    monkeypatch.setattr("sys.argv", ["train", "--completion-only-loss", mode])
    with pytest.raises(SystemExit):
        train.parse_args()
    assert "--completion-only-loss is only supported for SFT" in capsys.readouterr().err


def test_sft_continues_init_adapter(monkeypatch, tmp_path: Path) -> None:
    data_path = tmp_path / "train.jsonl"
    data_path.write_text("{}\n", encoding="utf-8")
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    output_dir = tmp_path / "output"
    args = Namespace(
        model_id="base-model",
        data=str(data_path),
        output_dir=str(output_dir),
        epochs=1.0,
        max_steps=1,
        learning_rate=2e-4,
        max_seq_length=128,
        batch_size=1,
        gradient_accumulation_steps=1,
        seed=42,
        base_fp16=False,
        rlvr_browser=False,
        dpo=False,
        init_adapter=str(adapter_path),
    )
    continued_model = object()
    trainer_calls = []
    adapter_calls = []

    monkeypatch.setattr(train, "parse_args", lambda: args)
    monkeypatch.setattr(train, "set_seed", lambda seed: None)
    monkeypatch.setattr(train, "load_tokenizer", lambda model_id: StubTokenizer())
    monkeypatch.setattr(train, "load_base_model", lambda model_id, training: object())
    monkeypatch.setattr(train, "prepare_model_for_kbit_training", lambda model, **kwargs: model)
    monkeypatch.setattr(train, "load_dataset", lambda *args, **kwargs: [{"messages": []}])
    monkeypatch.setattr(train, "compute_dtype", lambda: torch.float16)
    monkeypatch.setattr(train, "SFTConfig", lambda **kwargs: kwargs)

    def load_adapter(model, path: str, *, is_trainable: bool):
        adapter_calls.append((path, is_trainable))
        return continued_model

    def make_trainer(**kwargs):
        trainer_calls.append(kwargs)
        return StubTrainer(**kwargs)

    monkeypatch.setattr(train.PeftModel, "from_pretrained", load_adapter)
    monkeypatch.setattr(train, "SFTTrainer", make_trainer)

    train.main()

    assert adapter_calls == [(str(adapter_path), True)]
    assert trainer_calls[0]["model"] is continued_model
    assert trainer_calls[0]["peft_config"] is None


def test_dpo_continues_init_adapter(monkeypatch, tmp_path: Path) -> None:
    data_path = tmp_path / "preferences.jsonl"
    data_path.write_text("{}\n", encoding="utf-8")
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    output_dir = tmp_path / "output"
    args = Namespace(
        model_id="base-model",
        data=str(data_path),
        output_dir=str(output_dir),
        epochs=1.0,
        max_steps=1,
        learning_rate=2e-4,
        dpo_learning_rate=5e-7,
        dpo_beta=0.1,
        dpo_rpo_alpha=0.2,
        dpo_eval_fraction=0.5,
        dpo_eval_data=None,
        dpo_save_steps=10,
        dpo_preflight_only=False,
        max_seq_length=128,
        max_prompt_length=64,
        batch_size=1,
        gradient_accumulation_steps=1,
        seed=42,
        base_fp16=False,
        rlvr_browser=False,
        dpo=True,
        init_adapter=str(adapter_path),
    )

    class ContinuedModel:
        def __init__(self) -> None:
            self.loaded_adapters = []
            self.active_adapter = None

        def load_adapter(self, path: str, *, adapter_name: str, is_trainable: bool) -> None:
            self.loaded_adapters.append((path, adapter_name, is_trainable))

        def set_adapter(self, adapter_name: str) -> None:
            self.active_adapter = adapter_name

    continued_model = ContinuedModel()
    trainer_calls = []
    adapter_calls = []

    preferences = Dataset.from_list([
        {"prompt": "task one", "chosen": "good", "rejected": "bad"},
        {"prompt": "task two", "chosen": "good", "rejected": "bad"},
    ])

    monkeypatch.setattr(train, "parse_args", lambda: args)
    monkeypatch.setattr(train, "set_seed", lambda seed: None)
    monkeypatch.setattr(train, "load_tokenizer", lambda model_id: StubTokenizer())
    monkeypatch.setattr(train, "load_base_model", lambda model_id, training: object())
    monkeypatch.setattr(train, "prepare_model_for_kbit_training", lambda model, **kwargs: model)
    monkeypatch.setattr(train, "load_dataset", lambda *args, **kwargs: preferences)
    monkeypatch.setattr(train, "compute_dtype", lambda: torch.float16)
    monkeypatch.setattr(train, "DPOConfig", lambda **kwargs: kwargs)

    def load_adapter(model, path: str, *, is_trainable: bool):
        adapter_calls.append((path, is_trainable))
        return continued_model

    def make_trainer(**kwargs):
        trainer_calls.append(kwargs)
        return StubTrainer(**kwargs)

    monkeypatch.setattr(train.PeftModel, "from_pretrained", load_adapter)
    monkeypatch.setattr(train, "DPOTrainer", make_trainer)

    train.main()

    assert adapter_calls == [(str(adapter_path), True)]
    assert trainer_calls[0]["model"] is continued_model
    assert trainer_calls[0]["peft_config"] is None
    assert trainer_calls[0]["args"]["beta"] == 0.1
    assert trainer_calls[0]["args"]["rpo_alpha"] == 0.2
    assert trainer_calls[0]["args"]["max_length"] == 128
    assert trainer_calls[0]["args"]["truncation_mode"] == "keep_start"
    assert trainer_calls[0]["args"]["eval_strategy"] == "steps"
    assert trainer_calls[0]["args"]["save_strategy"] == "steps"
    assert trainer_calls[0]["args"]["load_best_model_at_end"] is True
    assert len(trainer_calls[0]["eval_dataset"]) == 1
    assert trainer_calls[0]["args"]["model_adapter_name"] == "default"
    assert trainer_calls[0]["args"]["ref_adapter_name"] == "reference"
    assert continued_model.loaded_adapters == [
        (str(adapter_path), "reference", False),
    ]
    assert continued_model.active_adapter == "default"


def test_validate_preference_dataset_reports_missing_columns() -> None:
    class Dataset:
        column_names = ("messages",)

    try:
        train.validate_preference_dataset(Dataset())
    except ValueError as error:
        assert str(error) == (
            "DPO data must contain prompt, chosen, and rejected columns; "
            "missing: chosen, prompt, rejected."
        )
    else:
        raise AssertionError("Expected preference dataset validation to fail")


@pytest.mark.parametrize("dpo, expected", [(True, (2048, 256, 1)), (False, (1024, 128, 10))])
def test_mode_specific_defaults(monkeypatch, dpo, expected):
    monkeypatch.setattr("sys.argv", ["train"] + (["--dpo"] if dpo else []))
    args = train.parse_args()
    assert (args.max_seq_length, args.max_prompt_length, args.epochs) == expected
    assert args.base_fp16 is False


@pytest.mark.parametrize("mode", ["--dpo", "--rlvr-browser"])
def test_base_fp16_rejects_non_sft_modes(monkeypatch, capsys, mode):
    monkeypatch.setattr("sys.argv", ["train", "--base-fp16", mode])
    with pytest.raises(SystemExit):
        train.parse_args()
    assert "--base-fp16 is only supported for SFT" in capsys.readouterr().err


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP16 mixed-precision training requires CUDA")
@pytest.mark.parametrize("use_kl", [False, True])
def test_sft_fp16_base_training_and_continuation(monkeypatch, tmp_path: Path, use_kl) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    data_path = tmp_path / "train.jsonl"
    data_path.write_text(json.dumps({"messages": [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "answer"},
    ]}) + "\n", encoding="utf-8")
    backend = Tokenizer(WordLevel(
        {"[UNK]": 0, "[EOS]": 1, "task": 2, "answer": 3}, unk_token="[UNK]",
    ))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} "
        "{% endfor %}{{ eos_token }}"
    )
    model_path = tmp_path / "tiny-model"
    LlamaForCausalLM(LlamaConfig(
        vocab_size=4, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )).save_pretrained(model_path)

    class CheckTraining:
        def train(self, *args, **kwargs):
            parameters = dict(self.model.named_parameters())
            base = {name: p for name, p in parameters.items() if "lora_" not in name}
            adapter = {name: p for name, p in parameters.items()
                       if "lora_" in name and p.requires_grad}
            assert base and adapter
            assert all(p.dtype == torch.float16 and not p.requires_grad for p in base.values())
            assert all(p.dtype == torch.float32 for p in adapter.values())
            before = {name: p.detach().clone() for name, p in adapter.items()}
            assert self.args.fp16 and not self.args.bf16
            result = super().train(*args, **kwargs)
            assert any(not torch.equal(p, before[name]) for name, p in adapter.items())
            assert all(p.dtype == torch.float16 for p in base.values())
            return result

    class CheckingTrainer(CheckTraining, train.SFTTrainer):
        pass

    class CheckingKLTrainer(CheckTraining, train.KLSFTTrainer):
        pass

    def load_tiny_model(model_id, *, training, base_fp16):
        assert training and base_fp16
        return modeling.load_base_model(str(model_path), training=training, base_fp16=base_fp16)

    monkeypatch.setattr(train, "load_tokenizer", lambda model_id: tokenizer)
    monkeypatch.setattr(train, "load_base_model", load_tiny_model)
    monkeypatch.setattr(
        train, "prepare_model_for_kbit_training",
        lambda *args, **kwargs: pytest.fail("FP16 weights must not be cast to FP32"),
    )
    monkeypatch.setattr(train, "SFTTrainer", CheckingTrainer)
    monkeypatch.setattr(train, "KLSFTTrainer", CheckingKLTrainer)
    first_output = tmp_path / "first"
    for output, init_adapter in [(first_output, None), (tmp_path / "continued", first_output)]:
        argv = [
            "train", "--data", str(data_path), "--output-dir", str(output),
            "--base-fp16", "--max-steps", "10", "--batch-size", "1",
            "--gradient-accumulation-steps", "1", "--max-seq-length", "32",
        ]
        if init_adapter is not None:
            argv += ["--init-adapter", str(init_adapter)]
        if use_kl:
            argv += ["--sft-kl-coef", "0.1"]
        monkeypatch.setattr("sys.argv", argv)
        train.main()
        assert (output / "adapter_model.safetensors").is_file()


def test_new_adapter_defaults_to_larger_lora() -> None:
    assert train.lora_dimensions(Namespace(lora_rank=None, lora_alpha=None)) == (32, 64)


@pytest.mark.parametrize("rank, alpha", [(0, 64), (32, 0), (-1, 64)])
def test_lora_dimensions_must_be_positive(rank: int, alpha: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        train.lora_dimensions(Namespace(lora_rank=rank, lora_alpha=alpha))


def test_existing_adapter_cannot_be_resized(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        '{"r": 16, "lora_alpha": 32}', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Cannot resize an existing LoRA adapter"):
        train.validate_continuation_dimensions(
            Namespace(lora_rank=32, lora_alpha=64), adapter
        )

    train.validate_continuation_dimensions(
        Namespace(lora_rank=16, lora_alpha=32), adapter
    )


@pytest.mark.parametrize("limit, fails", [(2048, False), (8, True)])
def test_dpo_preflight_does_not_load_model(monkeypatch, tmp_path, limit, fails):
    source = tmp_path / "preferences.jsonl"
    source.write_text('{"prompt":"task", "chosen":"long good answer", "rejected":"bad"}\n')
    output = tmp_path / "audit"
    monkeypatch.setattr("sys.argv", [
        "train", "--dpo", "--dpo-preflight-only", "--data", str(source),
        "--output-dir", str(output), "--dpo-eval-fraction", "0", "--max-seq-length", str(limit),
    ])
    monkeypatch.setattr(train, "load_tokenizer", lambda _: StubTokenizer())
    def forbidden(*args, **kwargs):
        raise AssertionError("Preflight must not load a model")
    monkeypatch.setattr(train, "load_base_model", forbidden)
    if fails:
        with pytest.raises(ValueError, match="Refusing DPO truncation"):
            train.main()
    else:
        train.main()
    assert (output / "dpo_data_audit.json").is_file()