import pytest

from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.eval_threejs import (
    EVAL_PROMPTS,
    sample_passes,
    select_best_candidate,
    summarize_results,
)


def result(**overrides) -> RewardBreakdown:
    values = {
        "reward": 1.0,
        "loads": 1.0,
        "visual": 1.0,
        "behavior": 1.0,
        "requirements": 1.0,
        "compatibility": 1.0,
        "quality": 1.0,
        "complete_document": True,
        "has_javascript": True,
        "valid_imports": True,
        "scene_created": True,
        "camera_created": True,
        "renderer_created": True,
    }
    return RewardBreakdown(**{**values, **overrides})


def test_eval_prompts_match_training_prompt_templates() -> None:
    expected_templates = (
        "Create a standalone Three.js index.html",
        "Create a standalone interactive Three.js index.html",
        "Create a standalone Three.js Minecraft-style pointer-events example",
        "Create a standalone Three.js mini-game learning example",
    )

    assert len(EVAL_PROMPTS) == 24
    assert all(prompt.startswith(expected_templates) for prompt in EVAL_PROMPTS)


def test_sample_passes_requires_clean_complete_visible_quality_result() -> None:
    assert sample_passes(result())
    assert not sample_passes(result(syntax_failure=True))
    assert not sample_passes(result(runtime_exception=True, errors=("boom",)))
    assert not sample_passes(result(blank_canvas=True, visual=0.0))
    assert not sample_passes(result(requirements=0.5))
    assert not sample_passes(result(quality=0.75))


def test_select_best_candidate_prioritizes_syntax_then_runtime_then_reward() -> None:
    syntax_error = result(reward=1.0, syntax_failure=True)
    runtime_error = result(reward=0.8, runtime_exception=True)
    clean_low_reward = result(reward=0.5)
    clean_high_reward = result(reward=0.7)

    completion, selected = select_best_candidate(
        [
            ("syntax", syntax_error),
            ("runtime", runtime_error),
            ("clean-low", clean_low_reward),
            ("clean-high", clean_high_reward),
        ]
    )

    assert completion == "clean-high"
    assert selected is clean_high_reward


def test_summarize_results_reports_error_and_quality_rates() -> None:
    samples = [
        {
            "passed": True,
            "reward": 1.0,
            "javascript_reward": 1.0,
            "syntax_failure": False,
            "runtime_exception": False,
            "early_runtime_exception": False,
            "blank_canvas": False,
            "missing_core_behavior": False,
            "complete_document": True,
            "ascii_only": True,
        },
        {
            "passed": False,
            "reward": 0.0,
            "javascript_reward": -1.0,
            "syntax_failure": True,
            "runtime_exception": False,
            "early_runtime_exception": True,
            "blank_canvas": True,
            "missing_core_behavior": True,
            "complete_document": False,
            "ascii_only": True,
        },
    ]

    summary = summarize_results(samples)

    assert summary["pass_rate"] == 0.5
    assert summary["syntax_error_rate"] == 0.5
    assert summary["mean_browser_reward"] == 0.5
    assert summary["mean_javascript_reward"] == 0.0
    assert summary["rates"]["complete_document"] == 0.5


def test_summarize_results_rejects_empty_evaluation() -> None:
    with pytest.raises(ValueError, match="At least one"):
        summarize_results([])