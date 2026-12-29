import argparse
import math

import torch
from transformers import NoRepeatNGramLogitsProcessor, RepetitionPenaltyLogitsProcessor


def add_lookahead_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--multi-token-lookahead", action="store_true",
        help="Rerank uncertain greedy tokens using short sampled continuations.",
    )


def validate_lookahead_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.multi_token_lookahead:
        return
    if (args.temperature != 0 or getattr(args, "reasoning_temperature", None) not in (None, 0)
            or args.num_beams != 1 or getattr(args, "num_candidates", 1) != 1
            or getattr(args, "adapter_contrastive", False)
            or getattr(args, "verifier_guided_beam_search", None) is not None
            or getattr(args, "thinking_budget", None) is not None):
        parser.error(
            "--multi-token-lookahead requires greedy decoding with one beam and one candidate; "
            "it cannot be combined with adapter contrastive, verifier guidance, or thinking budget."
        )


class MultiTokenLookaheadProcessor:
    """Rerank the top three tokens using the mean log-probability of sampled futures."""

    def __init__(
        self, model, attention_mask: torch.Tensor, max_length: int, eos_token_ids: list[int],
        repetition_penalty: float, no_repeat_ngram_size: int, suppress_tokens: list[int],
    ) -> None:
        self.model = model
        self.prompt_mask = attention_mask
        self.max_length = max_length
        self.eos_token_ids = eos_token_ids
        self.repetition = (
            RepetitionPenaltyLogitsProcessor(repetition_penalty) if repetition_penalty != 1 else None
        )
        self.no_repeat = (
            NoRepeatNGramLogitsProcessor(no_repeat_ngram_size) if no_repeat_ngram_size > 0 else None
        )
        self.suppress_tokens = suppress_tokens

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        remaining = self.max_length - input_ids.shape[-1] - 1
        if remaining <= 0:
            return scores
        log_probs = scores[0].float().log_softmax(dim=-1)
        entropy = torch.special.entr(log_probs.exp()).sum()
        if entropy < 0.8:
            return scores
        count = min(3, int(torch.isfinite(log_probs).sum()))
        if count < 2:
            return scores
        candidate_scores, candidates = log_probs.topk(count)
        futures = self._rollout(input_ids, candidates, min(8, remaining))
        winner = candidates[(candidate_scores + 0.5 * futures).argmax()]
        result = torch.full_like(scores, -math.inf)
        result[0, winner] = scores[0, winner]
        return result

    def _rollout(self, input_ids: torch.Tensor, candidates: torch.Tensor, depth: int) -> torch.Tensor:
        count = candidates.shape[0]
        tokens = torch.cat((input_ids.expand(count, -1), candidates[:, None]), dim=-1)
        extra = tokens.shape[-1] - self.prompt_mask.shape[-1]
        mask = torch.nn.functional.pad(self.prompt_mask, (0, extra), value=1).expand(count, -1)
        finished = torch.zeros(count, dtype=torch.bool, device=tokens.device)
        for eos in self.eos_token_ids:
            finished |= candidates == eos
        total = torch.zeros(count, dtype=torch.float32, device=tokens.device)
        lengths = torch.zeros_like(total)
        cache = None
        for _ in range(depth):
            if finished.all():
                break
            positions = (mask.long().cumsum(dim=-1) - 1).masked_fill(mask == 0, 1)
            model_tokens = tokens if cache is None else tokens[:, -1:]
            if cache is not None:
                positions = positions[:, -1:]
            output = self.model(
                input_ids=model_tokens, attention_mask=mask, position_ids=positions,
                past_key_values=cache, use_cache=True, num_logits_to_keep=1,
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :].float()
            if self.repetition is not None:
                logits = self.repetition(tokens, logits)
            if self.no_repeat is not None:
                logits = self.no_repeat(tokens, logits)
            if self.suppress_tokens:
                logits[:, self.suppress_tokens] = -torch.inf
            if not torch.isfinite(logits[~finished]).any(dim=-1).all():
                raise ValueError("Lookahead rollout has no allowed next token.")
            # Finished rows are ignored, but still need a valid distribution for sampling.
            logits[finished] = 0
            log_probs = logits.log_softmax(dim=-1)
            next_tokens = torch.multinomial(torch.softmax(logits / 0.1, dim=-1), 1).squeeze(-1)
            active = ~finished
            total[active] += log_probs[active, next_tokens[active]]
            lengths[active] += 1
            for eos in self.eos_token_ids:
                finished |= next_tokens == eos
            tokens = torch.cat((tokens, next_tokens[:, None]), dim=-1)
            mask = torch.cat((mask, mask.new_ones((count, 1))), dim=-1)
        return total / lengths.clamp_min(1)
