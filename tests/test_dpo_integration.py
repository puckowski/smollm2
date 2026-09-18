"""Exercise the pinned TRL/PEFT path on a tiny random CPU model, without downloads."""

import math

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import DPOConfig, DPOTrainer

from smollm2_lora.dpo_data import audit_preferences, require_untruncated


def test_real_rpo_training_keeps_reference_frozen_and_reloads_best(tmp_path):
    torch.manual_seed(42)
    backend = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "task": 2,
                                 "good": 3, "bad": 4, "other": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                        eos_token="[EOS]", pad_token="[EOS]")
    model = get_peft_model(GPT2LMHeadModel(GPT2Config(
        vocab_size=6, n_layer=1, n_head=2, n_embd=16, n_positions=64,
        bos_token_id=1, eos_token_id=1, pad_token_id=1,
    )), LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM"))
    initial_path = tmp_path / "initial"
    model.save_pretrained(initial_path)
    model.load_adapter(str(initial_path), adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    before = {name: param.detach().clone() for name, param in model.named_parameters()
              if "lora_" in name}
    data = Dataset.from_list([
        {"prompt": "task", "chosen": "good good", "rejected": "bad"},
        {"prompt": "other", "chosen": "good", "rejected": "bad bad"},
    ])
    require_untruncated(audit_preferences(data, tokenizer, max_length=32, max_prompt_length=8))
    trainer = DPOTrainer(model=model, processing_class=tokenizer,
                         train_dataset=data.select([0]), eval_dataset=data.select([1]), args=DPOConfig(
        output_dir=str(tmp_path / "run"), use_cpu=True, bf16=False, fp16=False,
        max_steps=2, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        learning_rate=1e-3, optim="adamw_torch", gradient_checkpointing=False,
        max_length=32, max_prompt_length=8, truncation_mode="keep_start", rpo_alpha=0.2,
        model_adapter_name="default", ref_adapter_name="reference",
        eval_strategy="steps", save_strategy="steps", eval_steps=1, save_steps=1,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", disable_tqdm=True, dataset_num_proc=1,
    ))
    assert math.isfinite(trainer.evaluate()["eval_loss"])
    trainer.train()
    metrics = trainer.evaluate()
    assert math.isfinite(metrics["eval_loss"])
    assert math.isfinite(metrics["eval_nll_loss"])
    assert trainer.state.best_model_checkpoint is not None
    after = dict(model.named_parameters())
    assert all(torch.equal(param, after[name]) for name, param in before.items() if ".reference." in name)
    assert any(not torch.equal(param, after[name]) for name, param in before.items() if ".default." in name)