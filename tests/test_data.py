import json
from pathlib import Path


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_training_data_is_conversational_jsonl() -> None:
    records = load_jsonl("data/train.jsonl")

    assert len(records) >= 16
    for record in records:
        messages = record["messages"]
        assert [message["role"] for message in messages] == ["system", "user", "assistant"]
        assert messages[-1]["content"].startswith("Ticket summary:")
        assert "\nNext step:" in messages[-1]["content"]


def test_web_components_data_is_conversational_jsonl() -> None:
    records = load_jsonl("data/web_components_train.jsonl")

    assert len(records) >= 24
    for record in records:
        messages = record["messages"]
        assert [message["role"] for message in messages] == ["system", "user", "assistant"]
        assert all(message["content"].strip() for message in messages)


def test_threejs_training_data_is_ascii_conversational_jsonl() -> None:
    records = load_jsonl("data/train-three.jsonl")

    assert len(records) >= 323
    assert len({record["messages"][1]["content"] for record in records}) == len(records)
    assert len({record["messages"][0]["content"] for record in records}) == 1
    for record in records:
        messages = record["messages"]
        assert [message["role"] for message in messages] == ["system", "user", "assistant"]
        assert all(isinstance(message["content"], str) for message in messages)
        assert all(message["content"].isascii() for message in messages)
        assert messages[-1]["content"].endswith("\n")
