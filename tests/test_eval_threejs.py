import json

import pytest

from smollm2_lora import eval_threejs
from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.eval_threejs import (
    EVAL_PROMPTS,
    SYSTEM_PROMPT,
    evaluation_html,
    parse_args,
    sample_passes,
    select_best_candidate,
    summarize_results,
)
from smollm2_lora.reasoning import SYSTEM as REASONING_SYSTEM


def test_evaluation_html_strips_plan_without_changing_normal_or_fenced_output():
    html = "<!doctype html><html></html>"
    assert evaluation_html(f"Plan: Build a scene.\n\nHTML:\n{html}") == html
    assert evaluation_html(html) == html
    assert evaluation_html(f"Plan: Build a scene.\n```html\n{html}\n```") == html
    assert evaluation_html("Plan: no HTML marker") == "Plan: no HTML marker"


@pytest.mark.parametrize("preamble", [
    "Plan: Add lighting. HTML: Create a standalone Three.js city.\n\n",
    "Plan: Add lighting.\n\nHTML: Create a standalone Three.js city.\n\n",
    "Plan: Add lighting. HTML: ",
])
def test_evaluation_html_extracts_document_after_plan_preamble(preamble):
    document = '<!DOCTYPE html><html lang="en"></html>'
    assert evaluation_html(preamble + document) == document


def test_reasoning_adapter_uses_reasoning_system_and_rejects_base(monkeypatch):
    monkeypatch.setattr("sys.argv", ["eval", "--adapter", "coding", "--reasoning-adapter", "reasoning"])
    args = parse_args()
    assert args.system == REASONING_SYSTEM
    assert args.reasoning_adapter == "reasoning"
    monkeypatch.setattr("sys.argv", ["eval"])
    assert parse_args().system == SYSTEM_PROMPT
    monkeypatch.setattr("sys.argv", ["eval", "--base", "--reasoning-adapter", "reasoning"])
    with pytest.raises(SystemExit):
        parse_args()


def test_lora_strength_cli_validation(monkeypatch):
    from smollm2_lora import chat

    monkeypatch.setattr("sys.argv", ["eval"])
    assert parse_args().lora_strength == 1
    monkeypatch.setattr("sys.argv", ["eval", "--lora-strength", "0.5"])
    assert parse_args().lora_strength == 0.5
    for args in (["--base", "--lora-strength", "0"], ["--model-path", "merged", "--lora-strength", "2"],
                 ["--lora-strength", "nan"], ["--lora-strength", "inf"]):
        monkeypatch.setattr("sys.argv", ["eval", *args])
        with pytest.raises(SystemExit):
            parse_args()
    monkeypatch.setattr("sys.argv", ["chat", "hello", "--model-path", "merged", "--lora-strength", "0"])
    with pytest.raises(SystemExit):
        chat.parse_args()


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_chat_applies_nondefault_lora_strength(monkeypatch, strength, capsys):
    from smollm2_lora import chat

    monkeypatch.setattr("sys.argv", ["chat", "hello", "--lora-strength", str(strength)])
    monkeypatch.setattr(chat, "load_tokenizer", lambda *args: None)
    model = object()
    monkeypatch.setattr(chat, "load_model_with_adapter", lambda *args, **kwargs: model)
    calls = []
    monkeypatch.setattr(chat, "set_lora_strength", lambda *args: calls.append(args))
    monkeypatch.setattr(chat, "complete_chat", lambda *args, **kwargs: "answer")
    chat.main()
    assert calls == ([] if strength == 1.0 else [(model, strength)])
    assert capsys.readouterr().out.strip() == "answer"


def test_main_applies_and_records_lora_strength(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--adapter", "coding", "--reasoning-adapter", "reasoning",
        "--lora-strength", "0.5", "--output-dir", str(tmp_path),
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)

    class Model:
        def eval(self):
            return self

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    model = Model()
    calls = []
    monkeypatch.setattr(eval_threejs, "load_stacked_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(eval_threejs, "set_lora_strength", lambda *args: calls.append(args))
    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    monkeypatch.setattr(eval_threejs, "complete_chat_candidates", lambda *args, **kwargs: ["<html>"])
    eval_threejs.main()
    assert calls == [(model, 0.5)]
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["settings"]["lora_strength"] == 0.5


def test_main_forwards_and_records_low_temperature_beam_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--output-dir", str(tmp_path), "--low-temperature-beam-sampling",
        "--num-candidates", "1",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_model_with_adapter", lambda *args, **kwargs: object())

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    calls = []
    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: calls.append(kwargs) or ["<html>"],
    )
    eval_threejs.main()
    settings = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["settings"]
    assert (calls[0]["num_beams"], calls[0]["temperature"],
            calls[0]["num_return_sequences"]) == (4, 0.1, 1)
    assert settings["low_temperature_beam_sampling"]
    assert (settings["num_beams"], settings["temperature"]) == (4, 0.1)


@pytest.mark.parametrize("penalty", [None, 0.95])
def test_main_forwards_and_records_repetition_penalty(tmp_path, monkeypatch, penalty):
    argv = ["eval", "--base", "--output-dir", str(tmp_path)]
    if penalty is not None:
        argv.extend(["--repetition-penalty", str(penalty)])
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: object())

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    calls = []
    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: calls.append(kwargs) or ["<html>"],
    )
    eval_threejs.main()
    settings = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["settings"]
    expected = 1.0 if penalty is None else penalty
    assert calls[0]["repetition_penalty"] == expected
    assert settings["repetition_penalty"] == expected


def test_reasoning_temperature_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["eval", "--num-beams", "1", "--temperature", "0.2",
                                     "--reasoning-temperature", "0.7"])
    args = parse_args()
    assert args.temperature == 0.2
    assert args.reasoning_temperature == 0.7
    monkeypatch.setattr("sys.argv", ["eval", "--reasoning-temperature", "0.7"])
    with pytest.raises(SystemExit):
        parse_args()


def test_base_fp16_parser_forces_fp16_and_rejects_no_fp16(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["eval"])
    args = parse_args()
    assert not args.base_fp16 and args.fp16 is None
    monkeypatch.setattr("sys.argv", ["eval", "--base-fp16"])
    args = parse_args()
    assert args.base_fp16 and args.fp16
    monkeypatch.setattr("sys.argv", ["eval", "--base-fp16", "--no-fp16"])
    with pytest.raises(SystemExit):
        parse_args()
    assert "--base-fp16 cannot be combined with --no-fp16" in capsys.readouterr().err


def test_system_supplement_uses_reasoning_default(monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--reasoning-adapter", "reasoning", "--supplemental-system", "More detail.",
    ])
    assert parse_args().system == REASONING_SYSTEM + "\n\nMore detail."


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


@pytest.mark.parametrize("model_args, loader_name", [
    (["--base"], "load_base_model"),
    (["--model-path", "merged"], "load_merged_model"),
    (["--adapter", "coding"], "load_model_with_adapter"),
    (["--adapter", "coding", "--reasoning-adapter", "reasoning"], "load_stacked_model"),
])
@pytest.mark.parametrize("base_fp16", [False, True])
def test_main_forwards_base_precision_to_every_loader(
    tmp_path, monkeypatch, model_args, loader_name, base_fp16,
):
    argv = ["eval", "--output-dir", str(tmp_path), *model_args]
    if base_fp16:
        argv.append("--base-fp16")
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    calls = []

    class Model:
        def eval(self):
            pass

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            return result()

        def close(self):
            pass

    monkeypatch.setattr(
        eval_threejs, loader_name,
        lambda *args, **kwargs: calls.append(kwargs) or Model(),
    )
    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    monkeypatch.setattr(eval_threejs, "complete_chat_candidates", lambda *args, **kwargs: ["<html>"])
    eval_threejs.main()
    assert calls[0]["base_fp16"] is base_fp16
    assert bool(calls[0]["fp16"]) is base_fp16
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["settings"]["base_fp16"] is base_fp16
    assert report["settings"]["fp16"] is base_fp16


def test_main_forwards_and_records_reasoning_temperature(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--num-beams", "1",
        "--num-candidates", "1", "--temperature", "0", "--reasoning-temperature", "0.7",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    generation = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: generation.append(kwargs) or ["Plan: test\nHTML:\n<html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert generation[0]["reasoning_temperature"] == 0.7
    assert generation[0]["temperature"] == 0.0
    assert report["settings"]["reasoning_temperature"] == 0.7


def test_main_forwards_and_records_beam_patience(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--num-beams", "4",
        "--num-candidates", "1", "--beam-patience", "1.5",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    generation = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: generation.append(kwargs) or ["<html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert generation[0]["beam_patience"] == 1.5
    assert report["settings"]["beam_patience"] == 1.5


def test_main_forwards_and_records_canonical_beam_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--num-beams", "4",
        "--num-candidates", "1", "--beam-early-stopping-never",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    generation = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: generation.append(kwargs) or ["<html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert generation[0]["beam_early_stopping_never"] is True
    assert report["settings"]["beam_early_stopping_never"] is True


def test_threejs_html_prefix_cli_validation_and_forwarding(tmp_path, monkeypatch):
    from smollm2_lora import chat
    from smollm2_lora.modeling import THREEJS_HTML_PREFIX

    assert THREEJS_HTML_PREFIX.startswith('<!doctype html><html lang="en"><body ')
    assert "<head>" not in THREEJS_HTML_PREFIX
    assert "font:16px monospace" in THREEJS_HTML_PREFIX
    assert THREEJS_HTML_PREFIX.endswith("<script type=\"module\">import*as THREE from'three';")
    assert "city block" not in THREEJS_HTML_PREFIX.lower()

    for conflicting in (
        ["--threejs-html-prefix", "--reasoning-prefix", "Plan: "],
        ["--threejs-html-prefix", "--reasoning-adapter", "r",
         "--thinking-budget", "5", "--num-beams", "1", "--num-candidates", "1"],
    ):
        monkeypatch.setattr("sys.argv", ["eval", *conflicting])
        with pytest.raises(SystemExit):
            parse_args()

    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--threejs-html-prefix",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    generation = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: generation.append(kwargs) or [THREEJS_HTML_PREFIX + "</script></body></html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert generation[0]["reasoning_prefix"] == THREEJS_HTML_PREFIX
    assert report["settings"]["threejs_html_prefix"] is True
    assert report["settings"]["reasoning_prefix"] is None

    chat_calls = []
    monkeypatch.setattr("sys.argv", ["chat", "hello", "--threejs-html-prefix"])
    monkeypatch.setattr(chat, "load_tokenizer", lambda *args: None)
    monkeypatch.setattr(chat, "load_model_with_adapter", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        chat, "complete_chat",
        lambda *args, **kwargs: chat_calls.append(kwargs) or THREEJS_HTML_PREFIX,
    )
    chat.main()
    assert chat_calls[0]["reasoning_prefix"] == THREEJS_HTML_PREFIX


def test_threejs_verifier_flag_validation_and_reporting(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["eval", "--verifier-threejs-structure"])
    with pytest.raises(SystemExit):
        parse_args()
    monkeypatch.setattr("sys.argv", [
        "eval", "--base", "--output-dir", str(tmp_path), "--num-beams", "4",
        "--num-candidates", "1", "--verifier-guided-beam-search",
        "--verifier-threejs-structure",
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    generation = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda *args, **kwargs: generation.append(kwargs) or ["<html></html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, *args):
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert generation[0]["beam_verifier"].threejs_structure
    assert report["settings"]["verifier_threejs_structure"] is True


def test_main_forwards_and_records_thinking_budget(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "eval", "--adapter", "coding", "--reasoning-adapter", "reasoning",
        "--thinking-budget", "5", "--num-beams", "1", "--num-candidates", "1",
        "--repetition-penalty", "0.95",
        "--output-dir", str(tmp_path),
    ])
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["prompt"])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)

    class Model:
        def eval(self):
            pass

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            return result()

        def close(self):
            pass

    calls = []
    monkeypatch.setattr(eval_threejs, "load_stacked_model", lambda *args, **kwargs: Model())
    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    monkeypatch.setattr(
        eval_threejs, "complete_budgeted_chat",
        lambda *args, **kwargs: calls.append(kwargs) or "Plan: test\nHTML:\n<html>",
    )
    eval_threejs.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert calls[0]["thinking_budget"] == 5
    assert calls[0]["repetition_penalty"] == 0.95
    assert report["settings"]["thinking_budget"] == 5
    assert report["settings"]["repetition_penalty"] == 0.95


@pytest.mark.parametrize("system", [None, "Custom system."])
def test_main_appends_and_records_system_supplement(tmp_path, monkeypatch, system):
    argv = [
        "eval", "--base", "--output-dir", str(tmp_path),
        "--supplemental-system", "More detail.\nBe specific.",
    ]
    if system is not None:
        argv.extend(["--system", system])
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["Original prompt."])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    messages = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda model, tokenizer, chat, **kwargs: messages.extend(chat) or ["<html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            assert prompt == "Original prompt."
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()
    expected = (system or SYSTEM_PROMPT) + "\n\nMore detail.\nBe specific."
    assert messages[0] == {"role": "system", "content": expected}
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["settings"]["system"] == expected
    assert report["settings"]["supplemental_system"] == "More detail.\nBe specific."


@pytest.mark.parametrize("supplement", [None, "First line.\nSecond line."])
def test_main_appends_user_supplement_without_changing_system_or_scoring(
    tmp_path, monkeypatch, supplement
):
    argv = ["eval", "--base", "--output-dir", str(tmp_path), "--system", "System instruction."]
    if supplement is not None:
        argv.extend(["--supplemental-user", supplement])
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(eval_threejs, "load_prompts", lambda _: ["Original task."])
    monkeypatch.setattr(eval_threejs, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(eval_threejs, "load_base_model", lambda *args, **kwargs: None)
    messages = []
    scored_prompts = []
    monkeypatch.setattr(
        eval_threejs, "complete_chat_candidates",
        lambda model, tokenizer, chat, **kwargs: messages.append(chat) or ["<html>"],
    )

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            scored_prompts.append(prompt)
            return result()

        def close(self):
            pass

    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    eval_threejs.main()

    user_prompt = "Original task."
    if supplement is not None:
        user_prompt += f"\n\n{supplement}"
    assert messages == [[
        {"role": "system", "content": "System instruction."},
        {"role": "user", "content": user_prompt},
    ]]
    assert scored_prompts == ["Original task."]
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["settings"]["system"] == "System instruction."
    assert report["settings"]["supplemental_user"] == supplement
    assert report["samples"][0]["prompt"] == "Original task."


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