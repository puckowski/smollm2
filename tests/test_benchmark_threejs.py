import json
from importlib.resources import files
from pathlib import Path

import pytest

from smollm2_lora import benchmark_threejs
from smollm2_lora.benchmark_threejs import compare_reports, load_tasks


def report(rewards: list[float], passes: list[bool]) -> dict:
    samples = [
        {
            "reward": reward,
            "passed": passed,
            "javascript_reward": reward,
        }
        for reward, passed in zip(rewards, passes, strict=True)
    ]
    return {
        "summary": {
            "pass_rate": sum(passes) / len(passes),
            "syntax_error_rate": 0.0,
            "runtime_error_rate": 0.0,
            "mean_browser_reward": sum(rewards) / len(rewards),
            "mean_javascript_reward": sum(rewards) / len(rewards),
        },
        "samples": samples,
    }


def test_load_tasks_validates_unique_ids(tmp_path: Path) -> None:
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "tasks": [
                    {"id": "same", "category": "a", "prompt": "one"},
                    {"id": "same", "category": "b", "prompt": "two"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique"):
        load_tasks(suite_path)


def test_bundled_suite_has_24_balanced_unique_tasks() -> None:
    suite_path = Path(str(files("smollm2_lora").joinpath("threejs_benchmark.json")))
    suite = load_tasks(suite_path)
    tasks = suite["tasks"]
    category_counts = {
        category: sum(task["category"] == category for task in tasks)
        for category in {task["category"] for task in tasks}
    }

    assert suite["version"] == "2.0"
    assert len(tasks) == 24
    assert len({task["id"] for task in tasks}) == 24
    assert set(category_counts.values()) == {4}


def test_compare_reports_builds_paired_and_category_results() -> None:
    suite = {
        "name": "test",
        "tasks": [
            {"id": "a", "category": "interaction", "prompt": "A"},
            {"id": "b", "category": "interaction", "prompt": "B"},
            {"id": "c", "category": "rendering", "prompt": "C"},
        ],
    }
    base = report([0.4, 0.8, 0.5], [False, True, False])
    tuned = report([0.7, 0.6, 0.5], [True, False, False])

    comparison = compare_reports(suite, base, tuned)

    assert comparison["wins"] == {"base": 1, "fine_tune": 1, "ties": 1}
    assert comparison["tasks"][0]["reward_delta"] == pytest.approx(0.3)
    assert comparison["categories"]["interaction"]["task_count"] == 2
    assert comparison["summary"]["delta"]["pass_rate"] == 0.0


def test_compare_reports_rejects_missing_samples() -> None:
    suite = {"tasks": [{"id": "a", "category": "x", "prompt": "A"}]}

    with pytest.raises(ValueError, match="exactly one"):
        compare_reports(suite, report([0.5], [True]), report([0.5, 0.6], [True, True]))


def test_main_evaluates_fine_tune_before_base(tmp_path: Path, monkeypatch) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps({"tasks": [{"id": "a", "category": "x", "prompt": "A"}]}),
        encoding="utf-8",
    )
    args = type(
        "Args",
        (),
        {
            "adapter": adapter,
            "model_id": "base-model",
            "suite": suite_path,
            "output_dir": tmp_path / "output",
            "max_new_tokens": 10,
            "temperature": 0.0,
            "num_beams": 1,
            "num_candidates": 1,
            "ascii_only": True,
        },
    )()
    calls = []

    monkeypatch.setattr(benchmark_threejs, "parse_args", lambda: args)
    monkeypatch.setattr(
        benchmark_threejs,
        "_evaluate",
        lambda name, model_args, prompts_path, parsed_args: calls.append(name)
        or report([1.0], [True]),
    )

    benchmark_threejs.main()

    assert calls == ["fine-tune", "base"]