from pathlib import Path

from smollm2_lora.eval_checkpoints import checkpoint_paths, comparison_rows, select_best


def test_checkpoint_paths_are_numeric_and_sorted(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-16").mkdir()
    (tmp_path / "checkpoint-2").mkdir()
    (tmp_path / "checkpoint-latest").mkdir()

    assert [path.name for path in checkpoint_paths(tmp_path)] == [
        "checkpoint-2",
        "checkpoint-16",
    ]


def test_comparison_rows_include_baseline_deltas() -> None:
    baseline = {
        "pass_rate": 0.5,
        "syntax_error_rate": 0.25,
        "runtime_error_rate": 0.125,
        "mean_browser_reward": 0.7,
        "mean_javascript_reward": 0.8,
    }
    checkpoint = {
        "pass_rate": 0.75,
        "syntax_error_rate": 0.0,
        "runtime_error_rate": 0.125,
        "mean_browser_reward": 0.8,
        "mean_javascript_reward": 0.9,
    }

    rows = comparison_rows({"baseline": baseline, "checkpoint-16": checkpoint})

    assert rows[0]["delta_from_baseline"] == {metric: 0.0 for metric in baseline}
    assert rows[1]["delta_from_baseline"]["pass_rate"] == 0.25
    assert rows[1]["delta_from_baseline"]["syntax_error_rate"] == -0.25


def test_checkpoint_selection_can_keep_sft_baseline():
    baseline = {"name": "baseline", "pass_rate": 0.5, "syntax_error_rate": 0,
                "runtime_error_rate": 0, "mean_browser_reward": 0.8,
                "mean_javascript_reward": 1.0}
    worse = {**baseline, "name": "checkpoint-10", "pass_rate": 0.25}
    tied = {**baseline, "name": "checkpoint-20"}
    assert select_best([worse, tied, baseline])["name"] == "baseline"
    better = {**baseline, "name": "checkpoint-30", "pass_rate": 0.75}
    assert select_best([baseline, better])["name"] == "checkpoint-30"