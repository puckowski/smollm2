import argparse
import math
from contextlib import contextmanager

from peft import PeftModel


def add_beam_patience_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--beam-patience", type=float, metavar="FACTOR",
        help="Stop after ceil(num_beams * FACTOR) completed beams (FACTOR >= 1).",
    )
    parser.add_argument(
        "--beam-early-stopping-never", action="store_true",
        help="Use canonical beam-search stopping instead of the model's default heuristic.",
    )


def validate_beam_early_stopping_never(
    enabled: bool, *, num_beams: int, beam_patience: float | None,
) -> None:
    if enabled and num_beams < 2:
        raise ValueError("--beam-early-stopping-never requires at least two beams.")
    if enabled and beam_patience is not None:
        raise ValueError("--beam-early-stopping-never cannot be combined with --beam-patience.")


def validate_beam_patience(
    patience: float | None, *, num_beams: int, temperature: float,
    reasoning_temperature: float | None = None, incompatible: bool = False,
) -> None:
    if patience is None:
        return
    if not math.isfinite(patience) or patience < 1:
        raise ValueError("Beam patience must be finite and at least 1.")
    if not math.isfinite(patience * num_beams):
        raise ValueError("Beam patience target is too large.")
    if (num_beams < 2 or temperature != 0 or reasoning_temperature not in (None, 0)
            or incompatible):
        raise ValueError(
            "Beam patience requires deterministic beam search with at least two beams "
            "and cannot be combined with other decoding strategies."
        )


def validate_beam_patience_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        validate_beam_early_stopping_never(
            args.beam_early_stopping_never, num_beams=args.num_beams,
            beam_patience=args.beam_patience,
        )
        validate_beam_patience(
            args.beam_patience, num_beams=args.num_beams, temperature=args.temperature,
            reasoning_temperature=getattr(args, "reasoning_temperature", None),
            incompatible=(
                getattr(args, "adapter_contrastive", False)
                or getattr(args, "multi_token_lookahead", False)
                or getattr(args, "entropy_adaptive_branching", False)
                or getattr(args, "verifier_guided_beam_search", None) is not None
                or getattr(args, "thinking_budget", None) is not None
            ),
        )
    except ValueError as exc:
        parser.error(str(exc))


@contextmanager
def patience_beam_search(model, target: int):
    # PEFT delegates generate() to its underlying Transformers model.
    generator = model.get_base_model() if isinstance(model, PeftModel) else model
    original = generator._beam_search
    previous = generator.__dict__.get("_beam_search")
    had_override = "_beam_search" in generator.__dict__
    called = False

    def beam_search(input_ids, beam_scorer, *args, **kwargs):
        nonlocal called
        called = True
        for hypotheses in beam_scorer._beam_hyps:
            hypotheses.num_beams = target
            hypotheses.early_stopping = True
        return original(input_ids, beam_scorer, *args, **kwargs)

    generator._beam_search = beam_search
    try:
        yield
        if not called:
            raise ValueError("Beam patience requires standard Transformers beam search.")
    finally:
        if had_override:
            generator._beam_search = previous
        else:
            del generator._beam_search
