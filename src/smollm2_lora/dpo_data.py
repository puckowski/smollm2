"""CPU-only validation for the exact preference sequences consumed by TRL."""

import hashlib
import json
import math
import random
import re
from collections import Counter

from trl import DPOTrainer
from trl.data_utils import maybe_apply_chat_template, maybe_extract_prompt

from smollm2_lora.browser_reward import extract_html


def validate_preference_dataset(dataset) -> None:
    missing = {"prompt", "chosen", "rejected"}.difference(dataset.column_names)
    if missing:
        raise ValueError(
            "DPO data must contain prompt, chosen, and rejected columns; "
            f"missing: {', '.join(sorted(missing))}."
        )
    if len(dataset) == 0:
        raise ValueError("DPO data must contain at least one preference pair.")


def _validate_record(record: dict, index: int) -> dict:
    values = {}
    for key in ("prompt", "chosen", "rejected"):
        value = record[key]
        if isinstance(value, str):
            valid = bool(value.strip())
        else:
            valid = isinstance(value, list) and bool(value) and all(
                isinstance(message, dict) and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str) and message["content"].strip()
                for message in value
            )
        if not valid:
            raise ValueError(f"DPO row {index}: {key} must be nonempty text or messages.")
        values[key] = value
    if len({type(value) for value in values.values()}) != 1:
        raise ValueError(f"DPO row {index}: do not mix text and message-list formats.")
    if values["chosen"] == values["rejected"]:
        raise ValueError(f"DPO row {index}: chosen and rejected must differ.")
    return values


def prompt_key(prompt) -> str:
    """Group repeated tasks even if whitespace, case, or the system message differ."""
    if isinstance(prompt, list):
        texts = [m["content"] for m in prompt if m["role"] == "user"]
        if not texts:
            texts = [m["content"] for m in prompt]
        prompt = "\n".join(texts)
    normalized = " ".join(prompt.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audit_preferences(dataset, tokenizer, *, max_length: int, max_prompt_length: int) -> dict:
    """Measure chat templates + EOS exactly as TRL does, without truncating anything."""
    validate_preference_dataset(dataset)
    if max_length < 1 or max_prompt_length < 1:
        raise ValueError("DPO sequence and prompt limits must be positive.")
    prompt_lengths, chosen_lengths, rejected_lengths = [], [], []
    counts: Counter[str] = Counter()
    seen = set()
    for index, record in enumerate(dataset, 1):
        values = _validate_record(record, index)
        formatted = maybe_apply_chat_template(maybe_extract_prompt(values), tokenizer)
        tokens = DPOTrainer.tokenize_row(formatted, tokenizer, None, None, False)
        p, c, r = (len(tokens[f"{key}_input_ids"]) for key in ("prompt", "chosen", "rejected"))
        if tokens["chosen_input_ids"] == tokens["rejected_input_ids"]:
            raise ValueError(f"DPO row {index}: chosen and rejected tokenize identically.")
        prompt_lengths.append(p)
        chosen_lengths.append(c)
        rejected_lengths.append(r)
        counts["prompt_overflows"] += p > max_prompt_length
        counts["sequence_overflows"] += p + max(c, r) > max_length
        identity = json.dumps(values, sort_keys=True, ensure_ascii=True)
        counts["duplicate_pairs"] += identity in seen
        seen.add(identity)
        chosen = values["chosen"]
        text = chosen if isinstance(chosen, str) else "\n".join(m["content"] for m in chosen)
        html = extract_html(text)
        if "<script" in html.lower():
            counts["html_chosen"] += 1
            counts["incomplete_html_chosen"] += not all(
                re.search(pattern, html, re.IGNORECASE)
                for pattern in (r"<!doctype\s+html", r"</script\s*>", r"</body\s*>", r"</html\s*>")
            )
    def describe(lengths):
        ordered = sorted(lengths)
        return {"min": min(ordered), "max": max(ordered),
                "p95": ordered[math.ceil(len(ordered) * 0.95) - 1]}
    totals = [p + max(c, r) for p, c, r in zip(prompt_lengths, chosen_lengths, rejected_lengths)]
    return {
        "pairs": len(dataset), "unique_prompts": len({prompt_key(r["prompt"]) for r in dataset}),
        "limits": {"max_length": max_length, "max_prompt_length": max_prompt_length},
        "prompt_tokens": describe(prompt_lengths), "chosen_tokens": describe(chosen_lengths),
        "rejected_tokens": describe(rejected_lengths), "sequence_tokens": describe(totals),
        **counts,
    }


def require_untruncated(audit: dict) -> None:
    if audit["prompt_overflows"] or audit["sequence_overflows"]:
        raise ValueError(
            "Refusing DPO truncation: "
            f"{audit['sequence_overflows']} pair(s) exceed --max-seq-length and "
            f"{audit['prompt_overflows']} prompt(s) exceed --max-prompt-length. "
            f"Use --max-seq-length >= {audit['sequence_tokens']['max']} and "
            f"--max-prompt-length >= {audit['prompt_tokens']['max']}, "
            "or filter/regenerate whole pairs. Never train on truncated preferences."
        )


def split_preferences(dataset, *, eval_fraction: float, seed: int, eval_dataset=None):
    """Split by task, never by answer; explicit validation must be task-disjoint."""
    if not 0 <= eval_fraction < 1:
        raise ValueError("--dpo-eval-fraction must be in [0, 1).")
    train_keys = {prompt_key(record["prompt"]) for record in dataset}
    if eval_dataset is not None:
        eval_keys = {prompt_key(record["prompt"]) for record in eval_dataset}
        if train_keys & eval_keys:
            raise ValueError("DPO training and validation contain overlapping prompts.")
        return dataset, eval_dataset
    if eval_fraction == 0:
        return dataset, None
    if len(train_keys) < 2:
        raise ValueError("Validation needs at least two unique prompts; use --dpo-eval-fraction 0 for a smoke test.")
    keys = sorted(train_keys)
    random.Random(seed).shuffle(keys)
    count = min(len(keys) - 1, max(1, math.ceil(len(keys) * eval_fraction)))
    held_out = set(keys[:count])
    train_indices, eval_indices = [], []
    for index, record in enumerate(dataset):
        (eval_indices if prompt_key(record["prompt"]) in held_out else train_indices).append(index)
    return dataset.select(train_indices), dataset.select(eval_indices)