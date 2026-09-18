import argparse
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[1]
DEFAULT_DATA = ROOT / "data" / "train-three.jsonl"
SYSTEM_MESSAGE = (
    "You are a concise Three.js coding assistant. Return one complete standalone index.html "
    "using Three.js 0.180.0 ES modules. Keep the example focused, interactive, readable, and "
    "responsive. Use no external assets unless requested."
)
EXPECTED_ROLES = ["system", "user", "assistant"]
PRETTIER_VERSION = "3.9.6"


def load_records(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages", [])
        if [message.get("role") for message in messages] != EXPECTED_ROLES:
            raise ValueError(f"{path}:{line_number}: expected system/user/assistant messages")
        if not all(isinstance(message.get("content"), str) for message in messages):
            raise ValueError(f"{path}:{line_number}: message content must be strings")
        records.append(record)
    return records


def normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.split())


def complete_document(html: str) -> bool:
    lowered = html.lower()
    return all(tag in lowered for tag in ("<!doctype html>", "</script>", "</body>", "</html>"))


def normalize_document(html: str) -> str:
    html = html.replace("\r\n", "\n").replace("\r", "\n").strip()
    lowered = html.lower()
    if "<!doctype html>" in lowered and "</script>" in lowered:
        if "<html" not in lowered and "<body" not in lowered:
            doctype_end = lowered.index("<!doctype html>") + len("<!doctype html>")
            html = html[:doctype_end] + '\n<html lang="en">\n<body>' + html[doctype_end:]
            lowered = html.lower()
        if "<body" in lowered and "</body>" not in lowered:
            html += "\n</body>"
        if "<html" in lowered and "</html>" not in lowered:
            html += "\n</html>"
    return html + "\n"


def answer_quality(html: str) -> tuple[int, int, int]:
    core_markers = ("new THREE.Scene", "Camera(", "new THREE.WebGLRenderer", "setAnimationLoop")
    return (
        int(complete_document(html)),
        sum(marker in html for marker in core_markers),
        int("updateProjectionMatrix" in html and "setSize" in html),
    )


def standardize_records(records: list[dict]) -> tuple[list[dict], dict]:
    selected: dict[str, tuple[tuple[int, int, int], int, dict]] = {}
    for index, record in enumerate(records):
        prompt = normalize_prompt(record["messages"][1]["content"])
        answer = record["messages"][2]["content"]
        candidate = (answer_quality(answer), -index, record)
        if prompt not in selected or candidate[:2] > selected[prompt][:2]:
            selected[prompt] = candidate

    standardized = []
    for _, _, record in sorted(selected.values(), key=lambda item: -item[1]):
        prompt = normalize_prompt(record["messages"][1]["content"])
        answer = normalize_document(record["messages"][2]["content"])
        standardized.append({
            "messages": [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        })

    report = {
        "input_records": len(records),
        "output_records": len(standardized),
        "duplicates_removed": len(records) - len(standardized),
        "incomplete_before": sum(not complete_document(r["messages"][2]["content"]) for r in records),
        "incomplete_after": sum(not complete_document(r["messages"][2]["content"]) for r in standardized),
        "system_prompts_before": len(Counter(r["messages"][0]["content"] for r in records)),
        "system_prompts_after": 1,
    }
    return standardized, report


def format_answers(records: list[dict]) -> None:
    npx = shutil.which("npx.cmd") or shutil.which("npx")
    if npx is None:
        raise RuntimeError("npx is required to run the pinned Prettier formatter")
    with tempfile.TemporaryDirectory(prefix="threejs-training-") as temporary_directory:
        directory = Path(temporary_directory)
        paths = []
        for index, record in enumerate(records):
            path = directory / f"{index:04d}.html"
            path.write_text(record["messages"][2]["content"], encoding="ascii", newline="\n")
            paths.append(path)
        result = subprocess.run(
            [npx, "--yes", f"prettier@{PRETTIER_VERSION}", "--write", "."],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            details = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"Prettier failed with exit code {result.returncode}:\n{details}")
        for record, path in zip(records, paths, strict=True):
            record["messages"][2]["content"] = normalize_document(path.read_text(encoding="ascii"))


def serialize_records(records: list[dict]) -> str:
    return "".join(
        json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
        for record in records
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standardize the Three.js conversational corpus.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--check", action="store_true", help="Report drift without rewriting the file.")
    parser.add_argument("--skip-format", action="store_true", help="Skip pinned Prettier formatting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.data)
    standardized, report = standardize_records(records)
    if not args.skip_format:
        format_answers(standardized)
    output = serialize_records(standardized)
    current = args.data.read_text(encoding="utf-8")
    report["changed"] = output != current
    print(json.dumps(report, indent=2))
    if args.check:
        raise SystemExit(int(report["changed"]))
    args.data.write_text(output, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()