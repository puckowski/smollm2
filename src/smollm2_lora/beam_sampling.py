import argparse


def add_beam_sampling_arguments(parser: argparse.ArgumentParser, *, default_beams: int) -> None:
    temperatures = parser.add_mutually_exclusive_group()
    temperatures.add_argument("--temperature", type=float, default=0.0)
    temperatures.add_argument(
        "--low-temperature-beam-sampling", action="store_true",
        help="Sample with four beams at temperature 0.1.",
    )
    parser.add_argument("--num-beams", type=int, default=None)
    parser.set_defaults(default_beams=default_beams)


def resolve_beam_sampling_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace,
) -> None:
    if args.low_temperature_beam_sampling:
        if args.num_beams not in (None, 4):
            parser.error("--low-temperature-beam-sampling requires --num-beams 4.")
        if not 1 <= getattr(args, "num_candidates", 1) <= 4:
            parser.error("--low-temperature-beam-sampling requires one to four candidates.")
        args.num_beams = 4
        args.temperature = 0.1
        reasoning_temperature = getattr(args, "reasoning_temperature", None)
        if reasoning_temperature not in (None, args.temperature):
            parser.error("--low-temperature-beam-sampling cannot use a different reasoning temperature.")
    elif args.num_beams is None:
        args.num_beams = args.default_beams
    del args.default_beams
