import json
from pathlib import Path

from smollm2_lora.code_harness import (
    SYSTEM_PROMPT,
    execute_command,
    grep_context,
    parse_edit,
    run_harness,
)


def test_grep_returns_fifteen_lines_before_and_after() -> None:
    text = "\n".join(f"line {number}" for number in range(1, 41))

    result = grep_context(text, "line 21")

    assert result.splitlines()[0] == "0006: line 6"
    assert result.splitlines()[-1] == "0036: line 36"


def test_edit_code_requires_one_exact_match(tmp_path: Path) -> None:
    html = tmp_path / "index.html"
    html.write_text("<h1>Old</h1>\n<p>Keep</p>\n", encoding="utf-8")

    finished, result = execute_command(
        html,
        "EDIT_CODE\n<SEARCH>\n<h1>Old</h1>\n</SEARCH>\n"
        "<REPLACE>\n<h1>New</h1>\n</REPLACE>",
    )

    assert not finished
    assert result == "EDIT APPLIED"
    assert html.read_text(encoding="utf-8") == "<h1>New</h1>\n<p>Keep</p>\n"


def test_harness_runs_grep_edit_done_sequence(tmp_path: Path) -> None:
    html = tmp_path / "index.html"
    html.write_text("<button>Start</button>\n", encoding="utf-8")
    responses = iter([
        "GREP <button>",
        (
            "EDIT_CODE\n<SEARCH>\n<button>Start</button>\n</SEARCH>\n"
            "<REPLACE>\n<button>Play</button>\n</REPLACE>"
        ),
        "DONE",
    ])

    result = run_harness(html, "Rename the button", lambda messages: next(responses))

    assert result == "DONE"
    assert html.read_text(encoding="utf-8") == "<button>Play</button>\n"


def test_harness_prints_full_model_action_and_result(tmp_path: Path, capsys) -> None:
    html = tmp_path / "index.html"
    html.write_text("<main>House</main>\n", encoding="utf-8")
    response = '<?xml version="1.0"?>\n<action>inspect roof</action>'

    run_harness(html, "Fix the roof", lambda messages: response, max_steps=1)

    output = capsys.readouterr().out
    assert "[1/1] MODEL ACTION\n" + response in output
    assert "[1/1] HARNESS RESULT\nERROR: Use GREP, EDIT_CODE, or DONE." in output


def test_training_data_matches_harness_protocol() -> None:
    data_path = Path(__file__).parents[1] / "data" / "code-harness_train.jsonl"
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]

    assert len(records) >= 25
    for record in records:
        messages = record["messages"]
        assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert messages[2]["content"].startswith("GREP ")
        assert messages[-1] == {"role": "assistant", "content": "DONE"}
        for index, message in enumerate(messages[1:], start=1):
            assert message["role"] == ("user" if index % 2 else "assistant")
            if message["role"] == "assistant" and message["content"].startswith("EDIT_CODE"):
                parse_edit(message["content"])