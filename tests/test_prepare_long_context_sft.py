from data.prepare_threejs_long_context_sft import build_long_context_dataset


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize):
        assert tokenize is True
        completion = next(message["content"] for message in reversed(messages) if message["role"] == "assistant")
        return list(range(len(completion) // 10))


def record(prompt: str, completion: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
    }


def test_long_context_builder_adds_only_complete_disjoint_records() -> None:
    html = "<!doctype html><script></script></body></html>"
    base = [record("already training", html)]
    candidates = [
        record("held-out", html + "x" * 300),
        record("short", html),
        record("long A", html + "x" * 220),
        record("long B", html + "x" * 170),
        record("long A", html + "x" * 210),
        record("incomplete", "<!doctype html><script>")]

    combined, selected = build_long_context_dataset(
        base,
        candidates,
        {"held-out"},
        FakeTokenizer(),
        min_total_tokens=15,
        max_seq_length=40,
        max_examples=2,
    )

    assert len(combined) == len(base) + 2
    assert [prompt for _, _, prompt in selected] == ["long A", "long B"]
    assert all(15 <= token_count <= 40 for _, token_count, _ in selected)
