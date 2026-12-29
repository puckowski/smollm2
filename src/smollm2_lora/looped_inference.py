from __future__ import annotations

import argparse
from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


def add_loop_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--loop-passes", type=int, default=1,
                        help="Total passes through the decoder block (1 leaves execution unchanged).")
    parser.add_argument("--loop-layers", type=int, nargs=2, metavar=("START", "END"),
                        help="Zero-based, half-open decoder range (default: middle four layers).")


def validate_loop_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.loop_passes < 1:
        parser.error("--loop-passes must be positive.")
    if args.loop_layers is not None:
        if args.loop_passes == 1:
            parser.error("--loop-layers requires --loop-passes greater than 1.")
        start, end = args.loop_layers
        if not 0 <= start < end:
            parser.error("--loop-layers must satisfy 0 <= START < END.")


def _resolve_decoder_loop(
    model: nn.Module, passes: int, layers: tuple[int, int] | None = None,
) -> tuple[nn.Module, int, int]:
    from peft import PeftModel
    from transformers import LlamaForCausalLM

    if passes < 2:
        raise ValueError("Enabling a decoder loop requires at least two passes.")
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    if not isinstance(base, LlamaForCausalLM):
        raise TypeError("Decoder looping requires a Llama causal LM (such as SmolLM2).")
    decoder = base.model
    if getattr(decoder, "_looped_inference", False):
        raise ValueError("Decoder looping is already enabled on this model.")
    depth = len(decoder.layers)
    width = min(depth, 4)
    middle = (depth - width) // 2
    start, end = layers if layers is not None else (middle, middle + width)
    if not 0 <= start < end <= depth:
        raise ValueError(f"Loop layers must satisfy 0 <= START < END <= {depth}.")
    return decoder, start, end


def enable_decoder_loop(
    model: nn.Module, passes: int, layers: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Replay a half-open range of loaded Llama layers without copying their weights."""
    from torch import nn

    decoder, start, end = _resolve_decoder_loop(model, passes, layers)
    prefix = list(decoder.layers[:start])
    block = list(decoder.layers[start:end])
    suffix = list(decoder.layers[end:])
    schedule = nn.ModuleList([*prefix, *block])
    for source in block * (passes - 1) + suffix:
        # Copy module shells, not parameters or quantized state. Each virtual layer needs
        # a distinct attention index so decoding never appends twice to the same KV slot.
        layer = copy(source)
        layer._modules = source._modules.copy()
        attention = copy(source.self_attn)
        attention.layer_idx = len(schedule)
        layer.self_attn = attention
        schedule.append(layer)
    decoder.layers = schedule
    decoder.config.num_hidden_layers = len(schedule)
    decoder._looped_inference = True
    return start, end


def enable_training_decoder_loop(
    model: nn.Module, passes: int, layers: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Replay a half-open range of Llama layers during training without mutating ModuleList keys."""
    decoder, start, end = _resolve_decoder_loop(model, passes, layers)
    original_forward = decoder.forward

    def looped_forward(*args, **kwargs):
        use_cache = kwargs.get("use_cache")
        if use_cache is None:
            use_cache = decoder.config.use_cache
        if use_cache and not (decoder.gradient_checkpointing and decoder.training):
            raise ValueError("Training decoder loop requires use_cache=False.")
        raw_layers = list(decoder.layers)
        schedule = [
            *raw_layers[:start],
            *(raw_layers[start:end] * passes),
            *raw_layers[end:],
        ]
        saved_num_layers = decoder.config.num_hidden_layers
        # Shadow layers on __dict__ only during forward so _modules/state_dict keep canonical
        # layer indices for PEFT wrapping, checkpointing, and safetensors adapter saving.
        decoder.__dict__["layers"] = schedule
        decoder.config.num_hidden_layers = len(schedule)
        try:
            return original_forward(*args, **kwargs)
        finally:
            decoder.__dict__.pop("layers", None)
            decoder.config.num_hidden_layers = saved_num_layers

    decoder.forward = looped_forward
    decoder._looped_inference = True
    return start, end
