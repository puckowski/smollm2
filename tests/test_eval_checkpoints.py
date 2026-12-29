import json
from argparse import Namespace
from pathlib import Path

from smollm2_lora import eval_checkpoints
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


def test_checkpoint_evaluation_forwards_decoding_settings(
    monkeypatch, tmp_path: Path
) -> None:
    adapter = tmp_path / "adapter"
    output_dir = tmp_path / "evaluation"
    output_dir.mkdir()
    (output_dir / "report.json").write_text(
        json.dumps({"summary": {"pass_rate": 0.5}}),
        encoding="utf-8",
    )
    args = Namespace(
        model_id="model",
        max_new_tokens=1572,
        temperature=0.0,
        num_beams=4,
        num_candidates=1,
        ascii_only=True,
        timeout_ms=15_000,
        settle_ms=1_000,
        prompts=None,
        include_steered_prompts=False,
    )
    commands = []
    monkeypatch.setattr(
        eval_checkpoints.subprocess,
        "run",
        lambda command, check: commands.append(command),
    )

    summary = eval_checkpoints._evaluate(adapter, output_dir, args)

    assert summary == {"summary": {"pass_rate": 0.5}}
    assert commands[0][commands[0].index("--num-beams") + 1] == "4"
    assert commands[0][commands[0].index("--num-candidates") + 1] == "1"
    args.low_temperature_beam_sampling = True
    args.temperature = 0.1
    eval_checkpoints._evaluate(adapter, output_dir, args)
    assert "--low-temperature-beam-sampling" in commands[1]
    assert "--temperature" not in commands[1]