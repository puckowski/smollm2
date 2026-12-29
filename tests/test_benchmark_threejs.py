import json
from importlib.resources import files
from pathlib import Path

import pytest
import torch

from smollm2_lora import benchmark_threejs, eval_threejs
from smollm2_lora.benchmark_threejs import compare_reports, load_tasks
from smollm2_lora.browser_reward import RewardBreakdown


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
            "lora_strength": 0.5,
            "reasoning_temperature": 0.7,
            "num_beams": 4,
            "num_candidates": 1,
            "beam_early_stopping_never": True,
            "ascii_only": True,
            "supplemental_user": "Additional guidance.",
            "supplemental_system": "More detail.",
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
    comparison = json.loads((args.output_dir / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["generation"]["lora_strength"] == 0.5
    assert comparison["generation"]["beam_early_stopping_never"] is True
    assert comparison["generation"]["reasoning_temperature"] == 0.7
    assert comparison["generation"]["system"] is None
    assert comparison["generation"]["supplemental_user"] == "Additional guidance."
    assert comparison["generation"]["supplemental_system"] == "More detail."
    assert (args.output_dir / "prompts.txt").read_text(encoding="utf-8") == "A\n"
    assert comparison["tasks"][0]["prompt"] == "A"


def test_parse_reasoning_temperature(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--temperature", "0.2",
        "--reasoning-temperature", "0.7",
    ])
    args = benchmark_threejs.parse_args()
    assert args.temperature == 0.2
    assert args.reasoning_temperature == 0.7


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_repetition_penalty_rejects_invalid_values(monkeypatch, value):
    for parser, prefix in (
        (benchmark_threejs.parse_args, ["benchmark", "--adapter", "coding"]),
        (eval_threejs.parse_args, ["eval"]),
    ):
        monkeypatch.setattr("sys.argv", [*prefix, "--repetition-penalty", value])
        with pytest.raises(SystemExit):
            parser()


def test_repetition_penalty_forwarded_and_recorded(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({
        "tasks": [{"id": "a", "category": "scene", "prompt": "A"}],
    }), encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", str(adapter), "--suite", str(suite),
        "--output-dir", str(output), "--repetition-penalty", "0.95",
    ])
    commands = []

    def run(command, *, check):
        commands.append(command)
        destination = Path(command[command.index("--output-dir") + 1])
        destination.mkdir()
        (destination / "report.json").write_text(json.dumps(report([1.0], [True])), encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    benchmark_threejs.main()
    assert len(commands) == 2
    for command in commands:
        assert command[command.index("--repetition-penalty") + 1] == "0.95"
        monkeypatch.setattr("sys.argv", ["eval", *command[3:]])
        assert eval_threejs.parse_args().repetition_penalty == 0.95
    comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["generation"]["repetition_penalty"] == 0.95


@pytest.mark.parametrize(("module", "argv", "default_beams"), [
    ("chat", ["chat", "hello"], 1),
    ("eval_threejs", ["eval"], 4),
    ("benchmark_threejs", ["benchmark", "--adapter", "coding"], 1),
    ("eval_checkpoints", ["checkpoints", "--run-dir", "run", "--baseline-adapter", "base",
                          "--output-dir", "output"], 4),
])
def test_low_temperature_beam_sampling_cli(monkeypatch, module, argv, default_beams):
    from smollm2_lora import chat, eval_checkpoints

    parser = {
        "chat": chat.parse_args,
        "eval_threejs": eval_threejs.parse_args,
        "benchmark_threejs": benchmark_threejs.parse_args,
        "eval_checkpoints": eval_checkpoints.parse_args,
    }[module]
    monkeypatch.setattr("sys.argv", argv)
    args = parser()
    assert (args.temperature, args.num_beams, args.low_temperature_beam_sampling) == (
        0.0, default_beams, False,
    )
    monkeypatch.setattr("sys.argv", [*argv, "--low-temperature-beam-sampling"])
    args = parser()
    assert (args.temperature, args.num_beams, args.low_temperature_beam_sampling) == (0.1, 4, True)
    for conflicting in (["--num-beams", "2"], ["--temperature", "0.5"]):
        monkeypatch.setattr("sys.argv", [*argv, "--low-temperature-beam-sampling", *conflicting])
        with pytest.raises(SystemExit):
            parser()


@pytest.mark.parametrize("conflict", [
    ["--reasoning-temperature", "0"],
    ["--beam-patience", "1.5"],
    ["--verifier-guided-beam-search"],
    ["--multi-token-lookahead"],
    ["--entropy-adaptive-branching"],
    ["--num-candidates", "5"],
    ["--num-candidates", "0"],
])
def test_low_temperature_beam_sampling_rejects_incompatible_strategies(monkeypatch, conflict):
    monkeypatch.setattr("sys.argv", ["eval", "--low-temperature-beam-sampling", *conflict])
    with pytest.raises(SystemExit):
        eval_threejs.parse_args()


def test_low_temperature_beam_sampling_forwarded_to_both_policies(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--output-dir", str(tmp_path),
        "--low-temperature-beam-sampling",
    ])
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--base"], tmp_path / "prompts", args)
    for command in commands:
        assert "--low-temperature-beam-sampling" in command
        assert "--temperature" not in command
        assert command[command.index("--num-beams") + 1] == "4"
        monkeypatch.setattr("sys.argv", ["eval", *command[3:]])
        parsed = eval_threejs.parse_args()
        assert (parsed.temperature, parsed.num_beams, parsed.low_temperature_beam_sampling) == (
            0.1, 4, True,
        )


def test_benchmark_records_low_temperature_beam_sampling(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({
        "tasks": [{"id": "a", "category": "scene", "prompt": "A"}],
    }), encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", str(adapter), "--suite", str(suite),
        "--output-dir", str(output), "--low-temperature-beam-sampling",
    ])
    monkeypatch.setattr(
        benchmark_threejs, "_evaluate",
        lambda *args: report([1.0], [True]),
    )
    benchmark_threejs.main()
    generation = json.loads((output / "comparison.json").read_text(encoding="utf-8"))["generation"]
    assert generation["low_temperature_beam_sampling"]
    assert (generation["num_beams"], generation["temperature"], generation["num_candidates"]) == (
        4, 0.1, 1,
    )


def test_lora_strength_is_forwarded_only_to_fine_tune(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--lora-strength", "0.5",
        "--output-dir", str(tmp_path),
    ])
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--adapter", "coding"], tmp_path / "prompts", args)
    assert commands[0][commands[0].index("--lora-strength") + 1] == "0.5"
    assert "--lora-strength" not in commands[1]
    monkeypatch.setattr("sys.argv", ["benchmark", "--adapter", "coding", "--lora-strength", "nan"])
    with pytest.raises(SystemExit):
        benchmark_threejs.parse_args()


def test_base_fp16_parser_forces_fp16_and_rejects_no_fp16(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["benchmark", "--adapter", "coding"])
    args = benchmark_threejs.parse_args()
    assert not args.base_fp16
    assert args.fp16 is None
    monkeypatch.setattr("sys.argv", ["benchmark", "--adapter", "coding", "--base-fp16"])
    args = benchmark_threejs.parse_args()
    assert args.base_fp16 and args.fp16
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--base-fp16", "--no-fp16",
    ])
    with pytest.raises(SystemExit):
        benchmark_threejs.parse_args()
    assert "--base-fp16 cannot be combined with --no-fp16" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("system", "reasoning"),
    [
        (None, False),
        ("Custom system.", False),
        (None, True),
        ("Custom system.", True),
    ],
)
def test_comparison_system_is_unchanged_by_user_supplement(system, reasoning) -> None:
    from smollm2_lora.reasoning import SYSTEM

    args = type("Args", (), {
        "system": system,
        "reasoning_adapter": "reasoning" if reasoning else None,
        "supplemental_user": "Additional guidance.",
        "supplemental_system": "More detail.",
    })()
    expected = system if system is not None else (SYSTEM if reasoning else None)
    assert benchmark_threejs.comparison_system(args) == expected


def test_parse_supplemental_user(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--supplemental-user", "Additional guidance.",
    ])
    assert benchmark_threejs.parse_args().supplemental_user == "Additional guidance."


def test_parse_supplemental_system(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--supplemental-system", "More detail.",
    ])
    assert benchmark_threejs.parse_args().supplemental_system == "More detail."


def test_main_compares_stacked_adapter_with_coding_baseline(tmp_path, monkeypatch) -> None:
    coding = tmp_path / "coding"
    reasoning = tmp_path / "reasoning"
    coding.mkdir()
    reasoning.mkdir()
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps({"tasks": [{"id": "a", "category": "x", "prompt": "A"}]}),
        encoding="utf-8",
    )
    args = type("Args", (), {
        "adapter": coding, "reasoning_adapter": reasoning, "baseline_adapter": coding,
        "model_id": "base-model", "suite": suite_path, "output_dir": tmp_path / "output",
        "max_new_tokens": 10, "temperature": 0.0, "num_beams": 1,
        "num_candidates": 1, "ascii_only": True,
    })()
    calls = []
    monkeypatch.setattr(benchmark_threejs, "parse_args", lambda: args)
    monkeypatch.setattr(
        benchmark_threejs, "_evaluate",
        lambda name, model_args, prompts_path, parsed_args: calls.append((name, model_args))
        or report([1.0], [True]),
    )
    benchmark_threejs.main()
    assert calls == [
        ("fine-tune", ["--adapter", str(coding), "--reasoning-adapter", str(reasoning)]),
        ("base", ["--adapter", str(coding)]),
    ]


@pytest.mark.parametrize("base_fp16", [False, True])
def test_evaluate_passes_same_system_to_both_policies(tmp_path, monkeypatch, base_fp16) -> None:
    from smollm2_lora.reasoning import SYSTEM

    args = type("Args", (), {
        "output_dir": tmp_path, "model_id": "base-model", "max_new_tokens": 10,
        "temperature": 0.0, "num_beams": 1, "num_candidates": 1, "ascii_only": True,
        "timeout_ms": 100, "settle_ms": 10, "fp16": base_fp16,
        "reasoning_adapter": tmp_path / "reasoning", "system": None,
        "supplemental_user": "Additional guidance.",
        "supplemental_system": "More detail.",
        "reasoning_temperature": 0.7,
        "base_fp16": base_fp16,
        "loop_passes": 2, "loop_layers": [10, 14],
        "adapter_contrastive": True,
    })()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    benchmark_threejs._evaluate("fine-tune", ["--adapter", "coding"], tmp_path / "prompts", args)
    benchmark_threejs._evaluate("base", ["--adapter", "coding"], tmp_path / "prompts", args)
    assert [command[command.index("--system") + 1] for command in commands] == [SYSTEM, SYSTEM]
    assert [command[command.index("--supplemental-user") + 1] for command in commands] == [
        "Additional guidance.", "Additional guidance.",
    ]
    assert [command[command.index("--supplemental-system") + 1] for command in commands] == [
        "More detail.", "More detail.",
    ]
    assert [command[command.index("--reasoning-temperature") + 1]
            for command in commands] == ["0.7", "0.7"]
    assert all(("--base-fp16" in command) is base_fp16 for command in commands)
    assert all(("--fp16" in command) is base_fp16 for command in commands)
    assert commands[0][commands[0].index("--loop-passes") + 1] == "2"
    start = commands[0].index("--loop-layers") + 1
    assert commands[0][start:start + 2] == ["10", "14"]
    assert "--loop-passes" not in commands[1] and "--loop-layers" not in commands[1]
    assert "--adapter-contrastive" in commands[0] and "--adapter-contrastive" not in commands[1]


def test_adapter_contrastive_cli_requires_single_greedy_candidate(monkeypatch, capsys):
    argv = ["benchmark", "--adapter", "coding", "--adapter-contrastive"]
    monkeypatch.setattr("sys.argv", argv)
    assert benchmark_threejs.parse_args().adapter_contrastive
    monkeypatch.setattr("sys.argv", [*argv, "--num-beams", "4"])
    with pytest.raises(SystemExit):
        benchmark_threejs.parse_args()
    assert "requires greedy decoding" in capsys.readouterr().err


def test_verifier_beam_matches_length_penalty_and_guides_only_fine_tune(tmp_path, monkeypatch):
    reasoning_prefix = "Plan:\n  Start here. "
    argv = [
        "benchmark", "--adapter", "coding", "--num-beams", "4",
        "--output-dir", str(tmp_path), "--verifier-guided-beam-search",
        "--verifier-threejs-structure",
        "--reasoning-prefix", reasoning_prefix,
    ]
    monkeypatch.setattr("sys.argv", argv)
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--adapter", "coding"], tmp_path / "prompts", args)
    flag = "--verifier-guided-beam-search"
    assert commands[0][commands[0].index(flag) + 1] == "2.0"
    assert flag not in commands[1]
    assert "--verifier-threejs-structure" in commands[0]
    assert "--verifier-threejs-structure" not in commands[1]
    assert [cmd[cmd.index("--length-penalty") + 1] for cmd in commands] == ["0.0", "0.0"]
    assert all(f"--reasoning-prefix={reasoning_prefix}" in cmd for cmd in commands)


def test_threejs_html_prefix_forwarded_to_both_policies(tmp_path, monkeypatch):
    for conflicting in (
        ["--threejs-html-prefix", "--reasoning-prefix", "Plan: "],
        ["--threejs-html-prefix", "--reasoning-adapter", "r", "--thinking-budget", "5"],
    ):
        monkeypatch.setattr("sys.argv", ["benchmark", "--adapter", "coding", *conflicting])
        with pytest.raises(SystemExit):
            benchmark_threejs.parse_args()

    monkeypatch.setattr("sys.argv", [
        "benchmark", "--adapter", "coding", "--output-dir", str(tmp_path),
        "--threejs-html-prefix",
    ])
    args = benchmark_threejs.parse_args()
    commands = []

    def run(command, *, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    for policy in ("fine-tune", "base"):
        benchmark_threejs._evaluate(policy, ["--adapter", "coding"], tmp_path / "prompts", args)
    assert all("--threejs-html-prefix" in cmd for cmd in commands)


def test_decoder_loop_shares_lora_and_keeps_cached_logits_correct() -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from smollm2_lora.looped_inference import enable_decoder_loop

    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1,
    ))
    model = get_peft_model(base, LoraConfig(
        r=2, target_modules=["q_proj"], task_type="CAUSAL_LM", init_lora_weights=False,
    )).eval()
    original = list(base.model.layers)
    tokens = torch.tensor([[2, 3, 4, 5]])
    with torch.inference_mode():
        baseline = model(tokens, use_cache=False).logits
        with pytest.raises(ValueError, match="START < END"):
            enable_decoder_loop(model, 2, (1, 5))
        assert enable_decoder_loop(model, 2, (1, 3)) == (1, 3)
        for virtual, index in zip(base.model.layers, [0, 1, 2, 1, 2, 3], strict=True):
            assert virtual.self_attn.q_proj is original[index].self_attn.q_proj
        full = model(tokens, use_cache=False).logits
        assert not torch.allclose(full, baseline)
        prefill = model(tokens[:, :-1], use_cache=True)
        decoded = model(
            tokens[:, -1:], past_key_values=prefill.past_key_values, use_cache=True,
        )
        cache = decoded.past_key_values
        assert len(cache) == 6
        assert [cache.get_seq_length(i) for i in range(len(cache))] == [4] * 6
        torch.testing.assert_close(decoded.logits[:, -1], full[:, -1], atol=1e-6, rtol=1e-5)
        generated = model.generate(
            tokens, max_new_tokens=2, min_new_tokens=2, pad_token_id=0, num_beams=2,
        )
        assert generated.shape == (1, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP16 base loading requires CUDA")
@pytest.mark.parametrize("baseline_adapter", [False, True])
def test_benchmark_loads_real_fp16_weights_for_both_policies(
    tmp_path, monkeypatch, baseline_adapter,
) -> None:
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    model_path = tmp_path / "model"
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=4, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    ))
    model.save_pretrained(model_path)
    backend = Tokenizer(WordLevel(
        {"[UNK]": 0, "[EOS]": 1, "task": 2, "answer": 3}, unk_token="[UNK]",
    ))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]",
    )
    tokenizer.save_pretrained(model_path)
    model = LlamaForCausalLM.from_pretrained(model_path)
    adapter_path = tmp_path / "adapter"
    get_peft_model(model, LoraConfig(
        r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM",
    )).save_pretrained(adapter_path)
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(json.dumps({
        "tasks": [{"id": "test", "category": "test", "prompt": "task"}],
    }), encoding="utf-8")
    output = tmp_path / "output"
    argv = [
        "benchmark", "--adapter", str(adapter_path), "--model-id", str(model_path),
        "--suite", str(suite_path), "--output-dir", str(output), "--base-fp16",
    ]
    if baseline_adapter:
        argv += ["--baseline-adapter", str(adapter_path)]
    monkeypatch.setattr("sys.argv", argv)

    class Scorer:
        def __init__(self, **kwargs):
            pass

        def score(self, html, prompt):
            return RewardBreakdown(
                reward=0, loads=0, visual=0, behavior=0, requirements=0,
                compatibility=0, quality=0,
            )

        def close(self):
            pass

    seen = []

    def complete(model, tokenizer, messages, **kwargs):
        base = [p for name, p in model.named_parameters() if "lora_" not in name]
        assert base and all(p.dtype == torch.float16 and p.is_cuda for p in base)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[2, 3]], device="cuda")).logits
        assert torch.isfinite(logits).all()
        seen.append(len(base))
        return ["<html></html>"]

    def run(command, *, check):
        assert check and "--base-fp16" in command and "--fp16" in command
        with monkeypatch.context() as context:
            context.setattr("sys.argv", [command[2], *command[3:]])
            eval_threejs.main()

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", run)
    monkeypatch.setattr(eval_threejs, "BrowserRewardScorer", Scorer)
    monkeypatch.setattr(eval_threejs, "complete_chat_candidates", complete)
    benchmark_threejs.main()
    assert len(seen) == 2
    comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["generation"]["base_fp16"] is True
    assert comparison["generation"]["fp16"] is True
    for policy in ("base", "fine-tune"):
        report_data = json.loads((output / policy / "report.json").read_text(encoding="utf-8"))
        assert report_data["settings"]["base_fp16"] is True