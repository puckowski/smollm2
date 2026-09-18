import pytest
from datasets import Dataset

from smollm2_lora.dpo_data import (
    audit_preferences,
    prompt_key,
    require_untruncated,
    split_preferences,
)


class Tokenizer:
    eos_token_id = 1

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) + 2 for char in text]}

    def apply_chat_template(self, messages, *, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}<eos>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def dataset(*prompts):
    return Dataset.from_list([{"prompt": p, "chosen": "yes", "rejected": "no"} for p in prompts])


def test_audit_accounts_for_chat_template_and_completion_eos():
    records = Dataset.from_list([{
        "prompt": [{"role": "user", "content": "hi"}],
        "chosen": [{"role": "assistant", "content": "yes"}],
        "rejected": [{"role": "assistant", "content": "no"}],
    }])
    audit = audit_preferences(records, Tokenizer(), max_length=100, max_prompt_length=50)
    assert audit["prompt_tokens"]["max"] == len("<user>hi<eos><assistant>")
    assert audit["chosen_tokens"]["max"] == len("yes<eos>") + 1
    require_untruncated(audit)


def test_long_rejection_cannot_silently_erase_short_chosen():
    records = Dataset.from_list([{"prompt": "task", "chosen": "good", "rejected": "x" * 1568}])
    audit = audit_preferences(records, Tokenizer(), max_length=1024, max_prompt_length=128)
    assert audit["sequence_overflows"] == 1
    with pytest.raises(ValueError, match="--max-seq-length >= 1573"):
        require_untruncated(audit)
    require_untruncated(audit_preferences(records, Tokenizer(), max_length=2048, max_prompt_length=128))


def test_prompt_truncation_is_independently_forbidden():
    audit = audit_preferences(dataset("long prompt"), Tokenizer(), max_length=100, max_prompt_length=4)
    assert audit["sequence_overflows"] == 0
    with pytest.raises(ValueError, match="1 prompt"):
        require_untruncated(audit)


def test_grouped_split_is_reproducible_and_prompt_disjoint():
    data = dataset("TASK a", " task  A ", "task b", "task c")
    train, val = split_preferences(data, eval_fraction=0.5, seed=42)
    train2, val2 = split_preferences(data, eval_fraction=0.5, seed=42)
    assert list(train) == list(train2) and list(val) == list(val2)
    assert len(train) + len(val) == len(data)
    assert not ({prompt_key(row["prompt"]) for row in train}
                & {prompt_key(row["prompt"]) for row in val})


def test_system_message_variants_share_prompt_key():
    assert prompt_key([{"role": "system", "content": "one"}, {"role": "user", "content": "task"}]) == prompt_key(
        [{"role": "system", "content": "two"}, {"role": "user", "content": "TASK"}])


def test_explicit_validation_rejects_overlap():
    with pytest.raises(ValueError, match="overlapping"):
        split_preferences(dataset("one"), eval_fraction=0, seed=42, eval_dataset=dataset(" ONE "))


def test_small_dataset_requires_explicit_no_validation():
    with pytest.raises(ValueError, match="two unique prompts"):
        split_preferences(dataset("one"), eval_fraction=0.1, seed=42)
    train, val = split_preferences(dataset("one"), eval_fraction=0, seed=42)
    assert len(train) == 1 and val is None


@pytest.mark.parametrize("record", [
    {"prompt": "hi", "chosen": "", "rejected": "no"},
    {"prompt": "hi", "chosen": "same", "rejected": "same"},
    {"prompt": [], "chosen": [], "rejected": []},
    {"prompt": "hi", "chosen": None, "rejected": "no"},
])
def test_rejects_invalid_preference_rows(record):
    with pytest.raises(ValueError, match="DPO row 1"):
        audit_preferences(Dataset.from_list([record]), Tokenizer(), max_length=100, max_prompt_length=50)