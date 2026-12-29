from data.clean_train_three import clean_records


def record(prompt: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "A per-record system prompt."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def test_clean_records_removes_held_out_prompts_and_duplicates() -> None:
    html = "<!doctype html><html><body><script>ok()</script></body></html>"
    held_out = {
        "default_eval": ["create a standalone three js scene showing camera perspective"],
        "development": [],
        "frozen_benchmark": [],
    }
    sources = [
        (
            "curated",
            [
                record("Create a standalone Three.js scene showing camera perspective.", html),
                record("Create a standalone Three.js scene with a rotating cube.", html),
            ],
        ),
        (
            "verified",
            [
                record("Create a standalone Three.js scene with a rotating cube.", html),
                record(
                    "Create a standalone Three.js interactive scene with moving spheres.",
                    html.replace("ok()", "move()"),
                ),
            ],
        ),
    ]

    cleaned, audit = clean_records(sources, held_out)

    assert [row["messages"][1]["content"] for row in cleaned] == [
        "Create a standalone Three.js scene with a rotating cube.",
        "Create a standalone Three.js interactive scene with moving spheres.",
    ]
    assert all(row["messages"][0]["content"] != "A per-record system prompt." for row in cleaned)
    assert audit["held_out_prompt_matches"] == {"default_eval": 1}
    assert audit["duplicate_prompts"] == 1
    assert audit["written_records"] == 2
