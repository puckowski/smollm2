from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace
    from collections.abc import Callable

    import torch
    from transformers import PreTrainedTokenizerBase


_MILESTONES = (
    re.compile(r"<html(?:\s[^<>]*)?>", re.IGNORECASE),
    re.compile(r"<script(?:\s[^<>]*)?>", re.IGNORECASE),
    re.compile(r"</script\s*>", re.IGNORECASE),
)
_HTML_END = re.compile(r"</html\s*>", re.IGNORECASE)
_DOCTYPE = re.compile(r"<!doctype\s+html\s*>\s*$", re.IGNORECASE)
_THREEJS_FEATURES = tuple(re.compile(pattern) for pattern in (
    r"\bnew\s+(?:THREE\.)?Scene\s*\(",
    r"\bnew\s+(?:THREE\.)?(?:Perspective|Orthographic)Camera\s*\(",
    r"\bnew\s+(?:THREE\.)?WebGLRenderer\s*\(",
    r"\bnew\s+(?:THREE\.)?Mesh\s*\(",
    r"\b(?:requestAnimationFrame|setAnimationLoop)\s*\(",
    r"\b(?:addEventListener\s*\(\s*['\"]resize['\"]|onresize\s*=)",
))


def add_verifier_beam_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--verifier-guided-beam-search", nargs="?", const=2.0, type=float, metavar="WEIGHT",
        help="Guide beam pruning with a verifier (default weight when passed: 2.0).",
    )
    parser.add_argument(
        "--verifier-threejs-structure", action="store_true",
        help="Use incremental Three.js structure and completed-page browser scoring.",
    )
    parser.add_argument(
        "--length-penalty", type=float,
        help="Beam length penalty (model default unless verifier guidance is enabled).",
    )


def validate_verifier_beam_arguments(parser: ArgumentParser, args: Namespace) -> None:
    if args.length_penalty is not None and not math.isfinite(args.length_penalty):
        parser.error("--length-penalty must be finite.")
    weight = args.verifier_guided_beam_search
    if weight is None:
        if args.verifier_threejs_structure:
            parser.error("--verifier-threejs-structure requires --verifier-guided-beam-search.")
        return
    if not math.isfinite(weight) or weight <= 0:
        parser.error("--verifier-guided-beam-search requires a finite positive weight.")
    if (args.temperature != 0 or args.reasoning_temperature not in (None, 0)
            or args.num_beams < 2 or args.num_candidates != 1):
        parser.error(
            "--verifier-guided-beam-search requires --temperature 0, at least two beams, "
            "and --num-candidates 1."
        )
    if args.length_penalty not in (None, 0):
        parser.error("--verifier-guided-beam-search requires --length-penalty 0.")
    args.length_penalty = 0.0


def completed_page(text: str) -> str | None:
    start = _MILESTONES[0].search(text)
    if start is None:
        return None
    end = _HTML_END.search(text, start.end())
    if end is None:
        return None
    doctype = _DOCTYPE.search(text, 0, start.start())
    return text[doctype.start() if doctype else start.start():end.end()]


class BeamVerifier:
    def __init__(
        self, weight: float, score_page: Callable[[str], float], *, threejs_structure: bool = False,
    ) -> None:
        self.weight = weight
        self.score_page = score_page
        self.threejs_structure = threejs_structure
        self.completed_scores: dict[str, float] = {}

    def score(self, text: str) -> float:
        page = completed_page(text)
        if self.threejs_structure:
            content = page if page is not None else text
            html = _MILESTONES[0].search(content)
            script = _MILESTONES[1].search(content, html.end()) if html else None
            code = content[script.end():] if script else ""
            structure = sum(bool(pattern.search(code)) for pattern in _THREEJS_FEATURES)
            score = 0.5 * structure / len(_THREEJS_FEATURES)
            if page is None:
                return score
            if page not in self.completed_scores:
                self.completed_scores[page] = self.score_page(page)
            return score + 0.5 * self.completed_scores[page]
        if page is not None:
            if page not in self.completed_scores:
                self.completed_scores[page] = self.score_page(page)
            return self.completed_scores[page]
        position = 0
        progress = 0
        for pattern in _MILESTONES:
            match = pattern.search(text, position)
            if match is None:
                break
            progress += 1
            position = match.end()
        return progress * 0.05


class VerifierBeamProcessor:
    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, prompt_length: int, verifier: BeamVerifier,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.verifier = verifier

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        proposals_per_beam = min(4 * input_ids.shape[0], scores.shape[-1])
        values, tokens = scores.topk(proposals_per_beam, dim=-1)
        prefixes = input_ids[:, self.prompt_length:].tolist()
        rows, columns = values.isfinite().nonzero(as_tuple=True)
        locations = list(zip(rows.tolist(), tokens[rows, columns].tolist(), strict=True))
        decoded = self.tokenizer.batch_decode(
            prefixes + [prefixes[row] + [token] for row, token in locations],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        size = len(prefixes)
        parent_scores = [self.verifier.score(text) for text in decoded[:size]]
        # Add only the change in V, so cumulative beam scores count V once.
        deltas = [
            self.verifier.score(text) - parent_scores[row]
            for (row, _), text in zip(locations, decoded[size:], strict=True)
        ]
        values[rows, columns] += self.verifier.weight * values.new_tensor(deltas)
        return scores.new_full(scores.shape, -math.inf).scatter_(1, tokens, values)
