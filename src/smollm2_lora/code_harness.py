import argparse
from collections.abc import Callable
from pathlib import Path

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.modeling import (
    complete_chat,
    load_merged_model,
    load_model_with_adapter,
    load_tokenizer,
)

CONTEXT_LINES = 15
SYSTEM_PROMPT = """You edit one index.html file using one command per response.

Commands:
GREP text to find

EDIT_CODE
<SEARCH>
exact existing code
</SEARCH>
<REPLACE>
replacement code
</REPLACE>

DONE

GREP returns matching lines with 15 lines before and after. EDIT_CODE only works when SEARCH
matches exactly once. Use GREP before editing so SEARCH is exact. After a successful edit, use
more commands if needed, then respond with DONE. Output only a command, with no Markdown fences
or explanation."""


def grep_context(text: str, query: str, context_lines: int = CONTEXT_LINES) -> str:
    if not query.strip():
        return "ERROR: GREP needs text to find."

    lines = text.splitlines()
    matches = [index for index, line in enumerate(lines) if query.lower() in line.lower()]
    if not matches:
        return f"NO MATCHES: {query}"

    ranges: list[tuple[int, int]] = []
    for match in matches:
        start = max(0, match - context_lines)
        end = min(len(lines), match + context_lines + 1)
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))

    output = []
    for range_index, (start, end) in enumerate(ranges):
        if range_index:
            output.append("---")
        output.extend(f"{index + 1:04d}: {lines[index]}" for index in range(start, end))
    return "\n".join(output)


def parse_edit(command: str) -> tuple[str, str]:
    search_start = command.find("<SEARCH>")
    search_end = command.find("</SEARCH>")
    replace_start = command.find("<REPLACE>")
    replace_end = command.find("</REPLACE>")
    if not (0 <= search_start < search_end < replace_start < replace_end):
        raise ValueError("EDIT_CODE needs ordered SEARCH and REPLACE blocks.")

    search = command[search_start + len("<SEARCH>"):search_end].strip("\r\n")
    replacement = command[replace_start + len("<REPLACE>"):replace_end].strip("\r\n")
    if not search:
        raise ValueError("SEARCH cannot be empty.")
    return search, replacement


def execute_command(file_path: Path, command: str) -> tuple[bool, str]:
    command = command.strip()
    if command.startswith("```") and command.endswith("```"):
        command = command.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    if command == "DONE":
        return True, "DONE"
    if command.startswith("GREP "):
        return False, grep_context(file_path.read_text(encoding="utf-8"), command[5:].strip())
    if command.startswith("EDIT_CODE"):
        try:
            search, replacement = parse_edit(command)
        except ValueError as error:
            return False, f"ERROR: {error}"
        current = file_path.read_text(encoding="utf-8")
        count = current.count(search)
        if count != 1:
            return False, f"ERROR: SEARCH matched {count} times; it must match exactly once."
        file_path.write_text(current.replace(search, replacement, 1), encoding="utf-8")
        return False, "EDIT APPLIED"
    return False, "ERROR: Use GREP, EDIT_CODE, or DONE. Output only one command."


def run_harness(
    file_path: Path,
    prompt: str,
    generate: Callable[[list[dict[str, str]]], str],
    *,
    max_steps: int = 10,
) -> str:
    if not file_path.is_file():
        raise FileNotFoundError(f"HTML file not found: {file_path}")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task: {prompt}\nFile: {file_path.name} ({len(file_path.read_text(encoding='utf-8').splitlines())} lines). "
                "Start with a GREP command to inspect the relevant code."
            ),
        },
    ]
    for step in range(1, max_steps + 1):
        command = generate(messages).strip()
        print(f"[{step}/{max_steps}] MODEL ACTION\n{command}", flush=True)
        finished, result = execute_command(file_path, command)
        print(f"[{step}/{max_steps}] HARNESS RESULT\n{result}", flush=True)
        if finished:
            return "DONE"
        messages.extend([
            {"role": "assistant", "content": command},
            {"role": "user", "content": f"TOOL RESULT\n{result}"},
        ])
    return f"Stopped after {max_steps} steps without DONE."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Let a SmolLM2 adapter edit one HTML file.")
    parser.add_argument("prompt", help="Requested change to the HTML file.")
    parser.add_argument("--file", type=Path, default=Path("index.html"))
    parser.add_argument("--adapter", default="outputs/smollm2-support-lora")
    parser.add_argument("--model-path", help="Path to a standalone merged model directory.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--ascii-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer_source = args.model_path or args.model_id
    tokenizer = load_tokenizer(tokenizer_source)
    model = load_merged_model(args.model_path) if args.model_path else load_model_with_adapter(
        args.adapter, args.model_id
    )

    def generate(messages: list[dict[str, str]]) -> str:
        return complete_chat(
            model,
            tokenizer,
            messages,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            ascii_only=args.ascii_only,
        )

    print(run_harness(args.file.resolve(), args.prompt, generate, max_steps=args.max_steps))


if __name__ == "__main__":
    main()