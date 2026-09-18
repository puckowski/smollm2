from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from smollm2_lora import DEFAULT_MODEL_ID


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required. Install a CUDA-enabled PyTorch build and verify nvidia-smi."
        )


def compute_dtype(*, fp16: bool = False) -> torch.dtype:
    if fp16:
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def quantization_config(*, fp16: bool = False) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype(fp16=fp16),
    )


def load_tokenizer(model_id: str = DEFAULT_MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    training: bool = False,
    fp16: bool = False,
):
    require_cuda()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config(fp16=fp16),
        device_map={"": 0},
        torch_dtype=compute_dtype(fp16=fp16),
        attn_implementation="sdpa",
    )
    model.config.use_cache = not training
    return model


def load_model_with_adapter(
    adapter_path: str | Path,
    model_id: str = DEFAULT_MODEL_ID,
    *,
    fp16: bool = False,
):
    model = load_base_model(model_id, fp16=fp16)
    return PeftModel.from_pretrained(model, str(adapter_path))


def load_merged_model(model_path: str | Path, *, fp16: bool = False):
    return load_base_model(str(model_path), fp16=fp16)


def non_ascii_token_ids(tokenizer) -> list[int]:
    return [
        token_id
        for token_id in range(len(tokenizer))
        if not tokenizer.decode([token_id], skip_special_tokens=False).isascii()
    ]


@torch.inference_mode()
def complete_chat_candidates(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    num_beams: int = 1,
    num_return_sequences: int = 1,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    ascii_only: bool = False,
) -> list[str]:
    if num_beams < 1 or num_return_sequences < 1:
        raise ValueError("num_beams and num_return_sequences must be positive.")
    if temperature <= 0 and num_return_sequences > num_beams:
        raise ValueError(
            "Deterministic generation requires num_return_sequences <= num_beams."
        )
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    do_sample = temperature > 0
    generation_args = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature if do_sample else None,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if no_repeat_ngram_size > 0:
        generation_args["no_repeat_ngram_size"] = no_repeat_ngram_size
    if ascii_only:
        generation_args["suppress_tokens"] = non_ascii_token_ids(tokenizer)
    generated = model.generate(**generation_args)
    prompt_length = encoded["input_ids"].shape[-1]
    return [
        tokenizer.decode(tokens[prompt_length:], skip_special_tokens=True).strip()
        for tokens in generated
    ]


def complete_chat(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    **generation_args,
) -> str:
    return complete_chat_candidates(
        model,
        tokenizer,
        messages,
        **generation_args,
    )[0]
