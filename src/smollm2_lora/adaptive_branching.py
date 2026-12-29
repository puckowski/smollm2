import argparse

import torch
from transformers import NoRepeatNGramLogitsProcessor, RepetitionPenaltyLogitsProcessor


def add_adaptive_branching_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--entropy-adaptive-branching", action="store_true",
        help="Use experimental entropy-guided adaptive beam search.",
    )


def validate_adaptive_branching_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.entropy_adaptive_branching:
        return
    if (args.temperature != 0 or getattr(args, "reasoning_temperature", None) not in (None, 0)
            or args.num_beams != 1 or getattr(args, "num_candidates", 1) != 1
            or getattr(args, "adapter_contrastive", False)
            or getattr(args, "multi_token_lookahead", False)
            or getattr(args, "verifier_guided_beam_search", None) is not None
            or getattr(args, "length_penalty", None) is not None
            or getattr(args, "thinking_budget", None) is not None):
        parser.error(
            "--entropy-adaptive-branching requires temperature 0, one beam and one candidate; "
            "it cannot be combined with other decoding strategies, length penalty, or thinking budget."
        )


def entropy_width(entropy: float) -> int:
    if entropy < 0.3:
        return 1
    if entropy < 0.8:
        return 2
    if entropy <= 1.5:
        return 4
    return 8


@torch.inference_mode()
def adaptive_generate(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, max_new_tokens: int,
    eos_token_ids: list[int], repetition_penalty: float, no_repeat_ngram_size: int,
    suppress_tokens: list[int],
) -> torch.Tensor:
    """Search with a width determined by the best live beam's next-token entropy."""
    if input_ids.shape[0] != 1 or attention_mask.shape != input_ids.shape:
        raise ValueError("Adaptive branching requires one prompt and a matching attention mask.")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    repetition = (
        RepetitionPenaltyLogitsProcessor(repetition_penalty) if repetition_penalty != 1 else None
    )
    no_repeat = (
        NoRepeatNGramLogitsProcessor(no_repeat_ngram_size) if no_repeat_ngram_size > 0 else None
    )
    scores = torch.zeros(1, device=input_ids.device, dtype=torch.float32)
    completed: tuple[float, torch.Tensor] | None = None
    cache = None
    for step in range(max_new_tokens):
        positions = (attention_mask.long().cumsum(dim=-1) - 1).masked_fill(attention_mask == 0, 1)
        output = model(
            input_ids=input_ids if cache is None else input_ids[:, -1:],
            attention_mask=attention_mask,
            position_ids=positions if cache is None else positions[:, -1:],
            past_key_values=cache, use_cache=True, num_logits_to_keep=1,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :].float()
        if repetition is not None:
            logits = repetition(input_ids, logits)
        if no_repeat is not None:
            logits = no_repeat(input_ids, logits)
        if suppress_tokens:
            logits[:, suppress_tokens] = -torch.inf
        if torch.isnan(logits).any() or torch.isposinf(logits).any():
            raise ValueError("Adaptive branching received invalid next-token logits.")
        if not torch.isfinite(logits).any(dim=-1).all():
            raise ValueError("Adaptive branching has no allowed next token for a live beam.")
        log_probs = logits.log_softmax(dim=-1)
        best = scores.argmax()
        entropy = torch.special.entr(log_probs[best].exp()).sum().item()
        width = entropy_width(entropy)
        candidate_scores = scores[:, None] + log_probs
        count = min(width, int(torch.isfinite(candidate_scores).sum().item()))
        values, indices = candidate_scores.flatten().topk(count)
        parents = torch.div(indices, logits.shape[-1], rounding_mode="floor")
        tokens = indices % logits.shape[-1]
        sequences = torch.cat((input_ids[parents], tokens[:, None]), dim=-1)
        finished = torch.zeros(count, dtype=torch.bool, device=input_ids.device)
        for eos in eos_token_ids:
            finished |= tokens == eos
        for index in finished.nonzero(as_tuple=True)[0].tolist():
            candidate = (values[index].item() / (step + 1), sequences[index])
            if completed is None or candidate[0] > completed[0]:
                completed = candidate
        live = ~finished
        if step == max_new_tokens - 1:
            for index in live.nonzero(as_tuple=True)[0].tolist():
                candidate = (values[index].item() / (step + 1), sequences[index])
                if completed is None or candidate[0] > completed[0]:
                    completed = candidate
            break
        if not live.any():
            break
        input_ids = sequences[live]
        scores = values[live]
        attention_mask = torch.cat(
            (attention_mask[parents[live]], attention_mask.new_ones((int(live.sum()), 1))), dim=-1
        )
        if cache is not None:
            selected = parents[live]
            if hasattr(cache, "reorder_cache"):
                cache.reorder_cache(selected)
            else:
                cache = model._reorder_cache(cache, selected)
    if completed is None:
        raise RuntimeError("Adaptive branching produced no candidate.")
    return completed[1].unsqueeze(0)
