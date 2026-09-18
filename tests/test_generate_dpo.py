import json
from argparse import Namespace
from pathlib import Path

import pytest

from smollm2_lora import generate_dpo
from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.generate_dpo import (
    load_conversations,
    preference_score,
    select_preference,
)


def result(*, reward: float, javascript_ready: bool = True, **overrides) -> RewardBreakdown:
    values = {
        "reward": reward,
        "loads": float(javascript_ready),
        "visual": reward,
        "behavior": reward,
        "requirements": reward,
        "compatibility": reward,
        "quality": reward,
        "complete_document": javascript_ready,
        "ascii_only": True,
        "has_javascript": javascript_ready,
        "valid_imports": javascript_ready,
        "scene_created": javascript_ready,
        "camera_created": javascript_ready,
        "renderer_created": javascript_ready,
    }
    return RewardBreakdown(**{**values, **overrides})


def test_preference_score_matches_training_reward_weights() -> None:
    scored = result(reward=0.5)

    assert preference_score(scored) == 0.9


def test_select_preference_uses_closest_candidate_beyond_margin() -> None:
    best = result(reward=1.0)
    too_close = result(reward=0.75)
    useful_rejected = result(reward=0.25)
    broken = result(reward=0.0, javascript_ready=False, syntax_failure=True)

    selection = select_preference(
        [
            ("broken", broken),
            ("useful", useful_rejected),
            ("best", best),
            ("close", too_close),
        ],
        min_chosen_score=0.7,
        min_score_margin=0.1,
    )

    assert selection is not None
    assert selection[0][0] == "best"
    assert selection[1][0] == "useful"


def test_select_preference_rejects_duplicate_or_low_quality_candidates() -> None:
    good = result(reward=1.0)
    broken = result(reward=0.0, javascript_ready=False, syntax_failure=True)

    assert (
        select_preference(
            [("same", good), ("same", broken)],
            min_chosen_score=0.7,
            min_score_margin=0.1,
        )
        is None
    )
    assert (
        select_preference(
            [("broken one", broken), ("broken two", broken)],
            min_chosen_score=0.7,
            min_score_margin=0.1,
        )
        is None
    )


def test_load_conversations_validates_and_limits_records(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    valid = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    path.write_text(
        "\n".join(json.dumps(valid) for _ in range(2)) + "\n",
        encoding="utf-8",
    )

    assert load_conversations(path, limit=1) == [valid["messages"]]

    path.write_text(json.dumps({"messages": valid["messages"][:-1]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must end with an assistant"):
        load_conversations(path)


def test_main_writes_conversational_pair_and_granular_report(
    monkeypatch, tmp_path: Path
) -> None:
    data_path = tmp_path / "train.jsonl"
    adapter_path = tmp_path / "adapter"
    output_path = tmp_path / "preferences.jsonl"
    report_path = tmp_path / "report.json"
    adapter_path.mkdir()
    source_record = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "build a game"},
            {"role": "assistant", "content": "source answer"},
        ]
    }
    data_path.write_text(json.dumps(source_record) + "\n", encoding="utf-8")
    args = Namespace(
        data=data_path,
        adapter=adapter_path,
        model_id="base-model",
        output=output_path,
        report=report_path,
        rescore_data=None,
        verification_runs=2,
        num_generations=2,
        limit=None,
        max_new_tokens=128,
        temperature=0.7,
        min_chosen_score=0.7,
        min_score_margin=0.1,
        timeout_ms=100,
        settle_ms=10,
        seed=42,
        overwrite=False,
    )
    results = {"chosen output": result(reward=1.0), "rejected output": result(reward=0.25)}

    class StubScorer:
        def __init__(self, **kwargs) -> None:
            self.closed = False

        def score(self, completion: str, prompt: str) -> RewardBreakdown:
            assert prompt == "build a game"
            return results[completion]

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(generate_dpo, "parse_args", lambda: args)
    monkeypatch.setattr(generate_dpo, "set_seed", lambda seed: None)
    monkeypatch.setattr(generate_dpo, "load_tokenizer", lambda model_id: object())
    monkeypatch.setattr(generate_dpo, "load_model_with_adapter", lambda *args: object())
    monkeypatch.setattr(
        generate_dpo,
        "complete_chat_candidates",
        lambda *args, **kwargs: ["chosen output", "rejected output"],
    )
    monkeypatch.setattr(generate_dpo, "IsolatedBrowserRewardScorer", StubScorer)

    generate_dpo.main()

    record = json.loads(output_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert record["prompt"] == source_record["messages"][:-1]
    assert record["chosen"] == [{"role": "assistant", "content": "chosen output"}]
    assert record["rejected"] == [{"role": "assistant", "content": "rejected output"}]
    assert report["preference_pairs"] == 1
    assert report["samples"][0]["score_margin"] == 0.15
    assert len(report["samples"][0]["verification"]) == 1
    assert report["output_sha256"]


@pytest.mark.parametrize("overrides", [
    {"complete_document": False}, {"quality": 0.75}, {"requirements": 0.5},
    {"visual": 0.9}, {"early_runtime_exception": True}, {"errors": ("network",)},
])
def test_rejects_high_scoring_but_nonpassing_chosen(overrides) -> None:
    assert select_preference(
        [("bad chosen", result(reward=1, **overrides)),
         ("broken", result(reward=0, syntax_failure=True))],
        min_chosen_score=0.7, min_score_margin=0.1,
    ) is None


def test_eligible_chosen_need_not_have_highest_aggregate_score() -> None:
    selected = select_preference(
        [("incomplete", result(reward=1, complete_document=False)),
         ("complete", result(reward=0.75, visual=1, requirements=1, quality=1)),
         ("broken", result(reward=0, syntax_failure=True))],
        min_chosen_score=0.7, min_score_margin=0.1,
    )
    assert selected is not None
    assert selected[0][0] == "complete"


def test_zero_margin_cannot_create_tie_preferences() -> None:
    with pytest.raises(ValueError, match="margin must be positive"):
        select_preference([], min_chosen_score=0.7, min_score_margin=0)


@pytest.mark.parametrize("unstable", [False, True])
def test_rescore_never_loads_model_and_filters_unstable_pairs(
    monkeypatch, tmp_path: Path, unstable: bool,
) -> None:
    source = tmp_path / "old.jsonl"
    output = tmp_path / "strict.jsonl"
    source.write_text(json.dumps({
        "prompt": [{"role": "user", "content": "build a game"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "generate-dpo", "--rescore-data", str(source), "--output", str(output),
    ])
    def forbidden(*args, **kwargs):
        raise AssertionError("Re-scoring must not load a model or tokenizer")
    monkeypatch.setattr(generate_dpo, "load_model_with_adapter", forbidden)
    monkeypatch.setattr(generate_dpo, "load_tokenizer", forbidden)
    class Scorer:
        def __init__(self, **kwargs):
            self.calls = 0
        def score(self, text, prompt):
            self.calls += 1
            return result(reward=1 if text == "good" else 0,
                          syntax_failure=text == "bad" or (unstable and self.calls > 2))
        def close(self):
            pass
    monkeypatch.setattr(generate_dpo, "IsolatedBrowserRewardScorer", Scorer)
    generate_dpo.main()
    report = json.loads((tmp_path / "strict-report.json").read_text())
    assert report["preference_pairs"] == (0 if unstable else 1)
    assert report["mode"] == "rescore"
    assert source.read_text()  # Input was not overwritten.
    if unstable:
        assert report["skip_counts"] == {"unstable_preference": 1}