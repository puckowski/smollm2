"""Shared scene-plan vocabulary for weak labels, training, and token masking."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace
    from collections.abc import Sequence

    from torch import Tensor
    from transformers import PreTrainedTokenizerBase


# Each rule gives the plan label, prompt evidence, and reference-HTML evidence.
FIELDS = {
    "Camera": (
        ("orthographic", r"\b(orthographic|isometric)\b", r"OrthographicCamera"),
        ("perspective", r"\b(perspective|first.person|third.person)\b", r"PerspectiveCamera"),
        ("unspecified", "", ""),
    ),
    "Input": (
        ("keyboard and pointer", r"\b(keyboard and mouse|mouse and keyboard|pointer lock|wasd and mouse)\b",
         r"\A(?=.*(?:keydown|keyup))(?=.*(?:pointerdown|pointermove|mousedown|mousemove))"),
        ("touch", r"\b(touch|joystick|pinch)\b", r"touchstart|touchmove"),
        ("keyboard", r"\b(wasd|keyboard|arrow keys)\b", r"keydown|keyup"),
        ("pointer", r"\b(click|mouse|pointer|drag|wheel|hover)\b", r"pointerdown|mousedown|Raycaster"),
        ("none specified", "", ""),
    ),
    "Interaction": (
        ("edit objects", r"\b(placing|place|remove|delete|build|edit)\b", r"placeBlock|removeBlock"),
        ("move camera", r"\b(orbit|zoom|pan|camera controls|camera modes|pointer lock)\b",
         r"OrbitControls|PointerLockControls"),
        ("select objects", r"\b(pick|select|highlight|raycast|hover)\b", r"Raycaster|intersectObjects"),
        ("move player", r"\b(move|walk|drive|jump|wasd)\b", r"player\.position"),
        ("none specified", "", ""),
    ),
    "Update": (
        ("track collisions", r"\b(collisions?|obstacles?|platforms?)\b", r"intersectsBox|collision"),
        ("simulate motion", r"\b(simulat\w*|particles?|physics|flocking|waves?)\b", r"velocity|acceleration"),
        ("animate objects", r"\b(animat\w*|rotate|rotating|spin)\b", r"\.rotation\.[xyz]\s*[+\-]?="),
        ("render on change", r"\b(static|on demand|on change)\b", ""),
        ("render continuously", "", ""),
    ),
}

PLAN_INSTRUCTION = (
    "For the plan, start with Plan: and choose one value for each field in this order:\n"
    + "\n".join(f"{name}: {' / '.join(rule[0] for rule in rules)}" for name, rules in FIELDS.items())
    + "\nEnd each field with a period. Write only these fields, without code or API names."
)


def add_constrained_plan_argument(parser: ArgumentParser) -> None:
    parser.add_argument("--constrained-plan", action="store_true",
                        help="Restrict the reasoning phase to a fixed scene-plan vocabulary.")


def validate_constrained_plan_argument(parser: ArgumentParser, args: Namespace) -> None:
    if args.constrained_plan and (args.thinking_budget is None or args.thinking_budget <= 0):
        parser.error("--constrained-plan requires a positive --thinking-budget.")


def planner_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if not messages or messages[0]["role"] != "system":
        return [{"role": "system", "content": PLAN_INSTRUCTION}, *messages]
    return [{**messages[0], "content": messages[0]["content"] + "\n\n" + PLAN_INSTRUCTION},
            *messages[1:]]


def label_plan(prompt: str, html: str) -> str:
    lines = ["Plan:"]
    for name, rules in FIELDS.items():
        label = next(
            (value for value, pattern, _ in rules
             if pattern and re.search(pattern, prompt, re.IGNORECASE)),
            None,
        )
        if label is None:
            label = next(
                (value for value, _, pattern in rules
                 if pattern and re.search(pattern, html, re.IGNORECASE | re.DOTALL)),
                rules[-1][0],
            )
        lines.append(f"{name}: {label}.")
    return "\n".join(lines)


class PlanGrammar:
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("Constrained planning requires a tokenizer EOS token.")
        self.eos = eos
        special_ids = set(tokenizer.all_special_ids)
        self.lines = [("Plan:",)] + [
            tuple(f"{name}: {value}." for value, _, _ in rules) for name, rules in FIELDS.items()
        ]
        self.stages: list[dict[tuple[int, ...], str]] = []
        for index, choices in enumerate(self.lines):
            encoded = {}
            for line in choices:
                text = ("\n" if index else "") + line
                ids = tuple(tokenizer.encode(text, add_special_tokens=False))
                if (not ids or set(ids) & special_ids
                        or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text):
                    raise ValueError(f"Tokenizer cannot represent constrained plan line: {line}")
                encoded[ids] = line
            if any(a != b and b[:len(a)] == a for a in encoded for b in encoded):
                raise ValueError("Tokenizer produced ambiguous constrained plan prefixes.")
            self.stages.append(encoded)

    def encode(self, plan: str) -> list[int]:
        lines = plan.splitlines()
        if len(lines) != len(self.stages):
            raise ValueError("Expected a complete constrained plan with one value per field.")
        encoded = []
        for stage, line in zip(self.stages, lines, strict=True):
            ids = next((ids for ids, option in stage.items() if option == line), None)
            if ids is None:
                raise ValueError(f"Invalid constrained plan line: {line}")
            encoded.extend(ids)
        return encoded

    def allowed(self, tokens: Sequence[int]) -> list[int]:
        rest = tuple(tokens)
        for stage in self.stages:
            complete = next((ids for ids in stage if rest[:len(ids)] == ids), None)
            if complete is not None:
                rest = rest[len(complete):]
                continue
            allowed = sorted({ids[len(rest)] for ids in stage if ids[:len(rest)] == rest})
            if not allowed:
                raise ValueError("Generated plan prefix does not match the constrained grammar.")
            return allowed
        if rest:
            raise ValueError("Unexpected tokens after the constrained plan.")
        return [self.eos]

    def prefix_allowed(self, prompt_length: int, input_ids: Tensor) -> list[int]:
        return self.allowed(input_ids[prompt_length:].tolist())
