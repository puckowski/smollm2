import string

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    DataCollatorForSeq2Seq,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)
from trl import SFTConfig, SFTTrainer

from smollm2_lora.reasoning import tokenize_plan_record


@pytest.fixture
def tokenizer():
    vocab = {"[UNK]": 0, "[PAD]": 1}
    vocab.update({character: index + 2 for index, character in enumerate(string.printable)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '[' + message['role'] + ']' + message['content'] }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '[assistant]' }}{% endif %}"
    )
    return tokenizer


def record(plan="Plan: Use a Group.", html="<!doctype html>"):
    return {"messages": [
        {"role": "system", "content": "Make a technical plan."},
        {"role": "user", "content": "Make a scene."},
        {"role": "assistant", "content": f"{plan}\n\nHTML:\n{html}"},
    ]}


def test_plan_only_masks_prompt_and_excludes_html(tokenizer):
    row = tokenize_plan_record(record(), tokenizer)
    expected = tokenizer("Plan: Use a Group.\n\nHTML:\n", add_special_tokens=False)["input_ids"]
    first = next(i for i, label in enumerate(row["labels"]) if label != -100)
    assert row["labels"][:first] == [-100] * first
    assert row["labels"][first:] == expected
    assert row["input_ids"][first:] == expected
    assert len(row["input_ids"]) == len(row["attention_mask"]) == len(row["labels"])
    assert tokenize_plan_record(record(html="different HTML"), tokenizer) == row


@pytest.mark.parametrize("answer", ["No plan", "Plan: \n\nHTML:\n<html>", "Plan: X\n\nHTML:\nX\n\nHTML:\nY"])
def test_plan_only_rejects_malformed_answers(tokenizer, answer):
    example = record()
    example["messages"][-1]["content"] = answer
    with pytest.raises(ValueError, match="Plan-only"):
        tokenize_plan_record(example, tokenizer)


def test_plan_only_collator_and_trainer_preserve_labels(tokenizer, tmp_path):
    rows = [
        tokenize_plan_record(record(), tokenizer),
        tokenize_plan_record(record("Plan: Make a longer Group plan."), tokenizer),
    ]
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_positions=512, n_embd=16, n_layer=1, n_head=2,
        pad_token_id=tokenizer.pad_token_id,
    ))
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(tmp_path), per_device_train_batch_size=2, max_steps=1,
            report_to="none", save_strategy="no", use_cpu=True,
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        data_collator=collator,
    )
    batch = next(iter(trainer.get_train_dataloader()))
    actual = []
    for labels, mask in zip(batch["labels"].tolist(), batch["attention_mask"].tolist(), strict=True):
        length = sum(mask)
        actual.append(labels[:length])
        assert all(label == -100 for label in labels[length:])
    assert sorted(actual) == sorted(row["labels"] for row in rows)
    assert torch.isfinite(trainer.compute_loss(model, batch))
