from argparse import Namespace
from pathlib import Path

import pytest
import torch
from datasets import Dataset

from smollm2_lora import train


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