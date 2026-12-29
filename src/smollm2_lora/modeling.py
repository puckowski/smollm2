import math
import re
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel
from peft.tuners.lora.layer import LoraLayer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForCausalLM,
    LogitsProcessor,
)

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.adaptive_branching import adaptive_generate
from smollm2_lora.beam_patience import (
    patience_beam_search,
    validate_beam_early_stopping_never,
    validate_beam_patience,
)
from smollm2_lora.lookahead import MultiTokenLookaheadProcessor
from smollm2_lora.verifier_beam import BeamVerifier, VerifierBeamProcessor


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required. Install a CUDA-enabled PyTorch build and verify nvidia-smi."
        )


def repetition_penalty_value(value: str) -> float:
    try:
        penalty = float(value)
    except ValueError as exc:
        raise ArgumentTypeError("Repetition penalty must be finite and greater than zero.") from exc
    if not math.isfinite(penalty) or penalty <= 0:
        raise ArgumentTypeError("Repetition penalty must be finite and greater than zero.")
    return penalty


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
    base_fp16: bool = False,
    base_bf16: bool = False,
):
    require_cuda()
    if base_fp16 and base_bf16:
        raise ValueError("Cannot enable both base_fp16 and base_bf16.")
    unquantized = base_fp16 or base_bf16
    if base_fp16:
        dtype = torch.float16
    elif base_bf16:
        dtype = torch.bfloat16
    else:
        dtype = compute_dtype(fp16=fp16)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=None if unquantized else quantization_config(fp16=fp16),
        device_map={"": 0},
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.config.use_cache = not training
    return model


def load_model_with_adapter(
    adapter_path: str | Path,
    model_id: str = DEFAULT_MODEL_ID,
    *,
    fp16: bool = False,
    base_fp16: bool = False,
):
    model = load_base_model(model_id, fp16=fp16, base_fp16=base_fp16)
    return PeftModel.from_pretrained(model, str(adapter_path))


def load_merged_model(
    model_path: str | Path, *, fp16: bool = False, base_fp16: bool = False,
):
    return load_base_model(str(model_path), fp16=fp16, base_fp16=base_fp16)


def lora_strength(value: str) -> float:
    try:
        strength = float(value)
    except ValueError as exc:
        raise ArgumentTypeError("LoRA strength must be a finite number.") from exc
    if not math.isfinite(strength):
        raise ArgumentTypeError("LoRA strength must be a finite number.")
    return strength


def set_lora_strength(model: PeftModel, strength: float, adapter: str = "default") -> None:
    if not math.isfinite(strength):
        raise ValueError("LoRA strength must be a finite number.")
    config = model.peft_config[adapter]
    if not isinstance(config, LoraConfig) or config.use_dora or config.bias != "none" or config.modules_to_save:
        raise ValueError(
            "Changing LoRA strength requires a LoRA adapter without DoRA, trained bias, "
            "or modules_to_save."
        )
    layers = [module for module in model.modules()
              if isinstance(module, LoraLayer) and adapter in module.scaling]
    if not layers:
        raise ValueError(f"No LoRA layers found for adapter {adapter!r}.")
    if any(module.merged for module in layers):
        raise ValueError("LoRA strength cannot be changed on merged adapters.")
    for module in layers:
        rank = module.r[adapter]
        denominator = math.sqrt(rank) if config.use_rslora else rank
        module.scaling[adapter] = strength * module.lora_alpha[adapter] / denominator


def non_ascii_token_ids(tokenizer) -> list[int]:
    return [
        token_id
        for token_id in range(len(tokenizer))
        if not tokenizer.decode([token_id], skip_special_tokens=False).isascii()
    ]


def append_system_instruction(system: str, supplement: str | None) -> str:
    if not supplement:
        return system
    return f"{system}\n\n{supplement}" if system else supplement


def is_code_started(text: str) -> bool:
    return bool(
        re.search(r"(?m)^HTML:", text)
        or re.search(r"(?m)^```(?:html)?[ \t]*\r?$", text)
        or text.lstrip().lower().startswith(("<!doctype html", "<html"))
    )


class ReasoningTemperatureProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_length: int, reasoning_temperature: float,
                 code_temperature: float) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.reasoning_temperature = reasoning_temperature
        self.code_temperature = code_temperature
        self.code_rows: set[int] = set()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for index, tokens in enumerate(input_ids):
            if index not in self.code_rows:
                text = self.tokenizer.decode(
                    tokens[self.prompt_length:], skip_special_tokens=True
                )
                if is_code_started(text):
                    self.code_rows.add(index)
            temperature = (self.code_temperature if index in self.code_rows
                           else self.reasoning_temperature)
            if temperature == 0:
                best = scores[index].argmax()
                best_score = scores[index, best].clone()
                scores[index].fill_(-float("inf"))
                scores[index, best] = best_score
            else:
                scores[index] /= temperature
        return scores


def validate_reasoning_temperature(
    temperature: float, reasoning_temperature: float | None, num_beams: int
) -> None:
    if reasoning_temperature is None:
        return
    if (not math.isfinite(reasoning_temperature) or reasoning_temperature < 0
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("Reasoning and code temperatures must be finite and non-negative.")
    if reasoning_temperature != temperature and num_beams != 1:
        raise ValueError("Separate reasoning and code temperatures require num_beams=1.")


def _validate_contrastive_decoding(
    temperature: float, reasoning_temperature: float | None, beams: int, candidates: int,
) -> None:
    if temperature != 0 or reasoning_temperature not in (None, 0) or beams != 1 or candidates != 1:
        raise ValueError(
            "--adapter-contrastive requires greedy decoding "
            "(--temperature 0 --num-beams 1 --num-candidates 1)."
        )


def validate_contrastive_arguments(parser: ArgumentParser, args: Namespace) -> None:
    if not args.adapter_contrastive:
        return
    if args.reasoning_adapter or getattr(args, "base", False) or getattr(args, "model_path", None):
        parser.error("--adapter-contrastive requires a single unmerged LoRA adapter.")
    try:
        _validate_contrastive_decoding(
            args.temperature, args.reasoning_temperature, args.num_beams, args.num_candidates,
        )
    except ValueError as exc:
        parser.error(str(exc))


THREEJS_HTML_PREFIX = (
    '<!doctype html><html lang="en">'
    '<body style="margin:0;overflow:hidden;background:#87ceeb">'
    '<div style="position:fixed;z-index:1;padding:12px;color:white;background:#0008;'
    'font:16px monospace">Three.js scene</div>'
    '<script type="importmap">{"imports":{"three":'
    '"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"}}</script>'
    "<script type=\"module\">import*as THREE from'three';"
)


def add_threejs_html_prefix_argument(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--threejs-html-prefix",
        action="store_true",
        help="Start inference with the standard Three.js HTML and importmap prefix.",
    )


def resolve_response_prefix(args: Namespace) -> str | None:
    if getattr(args, "threejs_html_prefix", False):
        return THREEJS_HTML_PREFIX
    return getattr(args, "reasoning_prefix", None)


def validate_reasoning_prefix_arguments(parser: ArgumentParser, args: Namespace) -> None:
    threejs_html_prefix = getattr(args, "threejs_html_prefix", False)
    reasoning_prefix = getattr(args, "reasoning_prefix", None)
    if threejs_html_prefix and reasoning_prefix is not None:
        parser.error("--threejs-html-prefix cannot be combined with --reasoning-prefix.")
    if reasoning_prefix is not None:
        if not reasoning_prefix:
            parser.error("--reasoning-prefix must not be empty.")
        if getattr(args, "thinking_budget", None) is not None:
            parser.error("--reasoning-prefix continues one response and cannot be combined with --thinking-budget.")
    if threejs_html_prefix and getattr(args, "thinking_budget", None) is not None:
        parser.error("--threejs-html-prefix continues one response and cannot be combined with --thinking-budget.")


class AdapterContrastiveProcessor(LogitsProcessor):
    def __init__(self, model: PeftModel, attention_mask: torch.Tensor) -> None:
        if (not isinstance(model, PeftModel)
                or not isinstance(model.active_peft_config, LoraConfig)
                or not isinstance(model.get_base_model(), LlamaForCausalLM)):
            raise TypeError("Adapter-contrastive decoding requires a LoRA-wrapped Llama model.")
        if model.training:
            raise ValueError("Adapter-contrastive decoding requires model.eval().")
        self.model = model
        self.prompt_mask = attention_mask
        self.base_cache = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        # The base reference follows the same generated prefix with its own cache.
        new_tokens = input_ids.shape[-1] - self.prompt_mask.shape[-1]
        mask = torch.nn.functional.pad(self.prompt_mask, (0, new_tokens), value=1)
        positions = (mask.long().cumsum(dim=-1) - 1).masked_fill(mask == 0, 1)
        if self.base_cache is not None:
            input_ids = input_ids[:, -1:]
            positions = positions[:, -1:]
        reference = self.model(
            input_ids=input_ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=self.base_cache,
            use_cache=True,
            num_logits_to_keep=1,
            adapter_names=["__base__"],
        )
        self.base_cache = reference.past_key_values
        # Keep only already-allowed tokens with at least 10% of the best adapter probability.
        plausible = torch.isfinite(scores) & (scores >= scores.amax(dim=-1, keepdim=True) + math.log(0.1))
        adjusted = scores.float() - 0.5 * reference.logits[:, -1].float()
        return adjusted.masked_fill(~plausible, -torch.inf)


@torch.inference_mode()
def complete_chat_candidates(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    reasoning_temperature: float | None = None,
    num_beams: int = 1,
    num_return_sequences: int = 1,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    ascii_only: bool = False,
    adapter_contrastive: bool = False,
    beam_verifier: BeamVerifier | None = None,
    length_penalty: float | None = None,
    reasoning_prefix: str | None = None,
    multi_token_lookahead: bool = False,
    entropy_adaptive_branching: bool = False,
    beam_patience: float | None = None,
    beam_early_stopping_never: bool = False,
) -> list[str]:
    if num_beams < 1 or num_return_sequences < 1:
        raise ValueError("num_beams and num_return_sequences must be positive.")
    validate_beam_early_stopping_never(
        beam_early_stopping_never, num_beams=num_beams, beam_patience=beam_patience,
    )
    separate_temperatures = (
        reasoning_temperature is not None and reasoning_temperature != temperature
    )
    validate_reasoning_temperature(temperature, reasoning_temperature, num_beams)
    validate_beam_patience(
        beam_patience, num_beams=num_beams, temperature=temperature,
        reasoning_temperature=reasoning_temperature,
        incompatible=(adapter_contrastive or beam_verifier is not None
                      or multi_token_lookahead or entropy_adaptive_branching),
    )
    if entropy_adaptive_branching and (
        temperature != 0 or reasoning_temperature not in (None, 0)
        or num_beams != 1 or num_return_sequences != 1 or adapter_contrastive
        or beam_verifier is not None or multi_token_lookahead or length_penalty is not None
    ):
        raise ValueError("Adaptive branching requires single-candidate deterministic decoding.")
    if multi_token_lookahead and (
        temperature != 0 or reasoning_temperature not in (None, 0)
        or num_beams != 1 or num_return_sequences != 1
        or adapter_contrastive or beam_verifier is not None
    ):
        raise ValueError("Multi-token lookahead requires single-candidate greedy decoding.")
    if adapter_contrastive:
        _validate_contrastive_decoding(
            temperature, reasoning_temperature, num_beams, num_return_sequences,
        )
    do_sample = temperature > 0 or (
        separate_temperatures and reasoning_temperature is not None and reasoning_temperature > 0
    )
    if not do_sample and num_return_sequences > num_beams:
        raise ValueError(
            "Deterministic generation requires num_return_sequences <= num_beams."
        )
    if beam_verifier is not None:
        if (temperature != 0 or separate_temperatures or num_beams < 2
                or num_return_sequences != 1 or adapter_contrastive):
            raise ValueError("Verifier guidance requires deterministic single-result beam search.")
        if length_penalty not in (None, 0):
            raise ValueError("Verifier guidance requires length_penalty=0.")
        length_penalty = 0.0
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    response_start = encoded["input_ids"].shape[-1]
    if reasoning_prefix is not None:
        prefix_ids = tokenizer.encode(reasoning_prefix, add_special_tokens=False)
        if not prefix_ids or set(prefix_ids).intersection(tokenizer.all_special_ids):
            raise ValueError("--reasoning-prefix must contain text and no special tokens.")
        encoded["input_ids"] = torch.cat((
            encoded["input_ids"], encoded["input_ids"].new_tensor([prefix_ids]),
        ), dim=-1)
        if "attention_mask" in encoded:
            mask = encoded["attention_mask"]
            encoded["attention_mask"] = torch.cat((mask, mask.new_ones((1, len(prefix_ids)))), dim=-1)
    generation_args = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": 1.0 if separate_temperatures else temperature if do_sample else None,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if length_penalty is not None:
        generation_args["length_penalty"] = length_penalty
    if beam_early_stopping_never or beam_verifier is not None:
        generation_args["early_stopping"] = "never"
    if beam_verifier is not None:
        generation_args["renormalize_logits"] = False
        generation_args["logits_processor"] = [
            VerifierBeamProcessor(tokenizer, response_start, beam_verifier)
        ]
    if separate_temperatures and reasoning_temperature is not None:
        generation_args["logits_processor"] = [
            ReasoningTemperatureProcessor(
                tokenizer, response_start, reasoning_temperature, temperature
            )
        ]
    if adapter_contrastive:
        mask = encoded.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(encoded["input_ids"])
        generation_args["logits_processor"] = [AdapterContrastiveProcessor(model, mask)]
    if no_repeat_ngram_size > 0:
        generation_args["no_repeat_ngram_size"] = no_repeat_ngram_size
    suppressed = non_ascii_token_ids(tokenizer) if ascii_only else []
    if ascii_only:
        generation_args["suppress_tokens"] = suppressed
    if multi_token_lookahead:
        mask = encoded.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(encoded["input_ids"])
        eos = getattr(model.generation_config, "eos_token_id", None)
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        generation_args["logits_processor"] = [MultiTokenLookaheadProcessor(
            model, mask, encoded["input_ids"].shape[-1] + max_new_tokens,
            eos_ids, repetition_penalty, no_repeat_ngram_size, suppressed,
        )]
    if entropy_adaptive_branching:
        mask = encoded.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(encoded["input_ids"])
        eos = getattr(model.generation_config, "eos_token_id", None)
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        generated = adaptive_generate(
            model, encoded["input_ids"], mask, max_new_tokens=max_new_tokens,
            eos_token_ids=eos_ids, repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size, suppress_tokens=suppressed,
        )
    elif beam_patience is not None:
        generation_args["early_stopping"] = True
        generation_args["num_beam_groups"] = 1
        with patience_beam_search(model, math.ceil(num_beams * beam_patience)):
            generated = model.generate(**generation_args)
    else:
        generated = model.generate(**generation_args)
    prompt_length = encoded["input_ids"].shape[-1]
    if reasoning_prefix is not None:
        return [
            reasoning_prefix + tokenizer.decode(
                tokens[prompt_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            for tokens in generated
        ]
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
