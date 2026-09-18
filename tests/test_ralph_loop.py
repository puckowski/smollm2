import argparse
import json
from pathlib import Path

from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.eval_checkpoints import select_best
from smollm2_lora.ralph_loop import (
    candidate_rank,
    load_source_prompts,
    server_command,
    teacher_completion,
    teacher_rejection_reasons,
)


def test_server_command_matches_requested_qwen_configuration() -> None:
    args = argparse.Namespace(
        llama_executable="llama",
        teacher_model="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
        teacher_context=32768,
        teacher_gpu_layers=999,
        teacher_port=8080,
    )

    assert server_command(args) == [
        "llama",
        "serve",
        "-hf",
        "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
        "-c",
        "32768",
        "-ngl",
        "999",
        "--port",
        "8080",
    ]


def test_load_source_prompts_removes_existing_answer(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"messages": [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "build it"},
        {"role": "assistant", "content": "old answer"},
    ]}) + "\n", encoding="utf-8")

    prompts = load_source_prompts(source)

    assert prompts == [([
        {"role": "system", "content": "system"},
        {"role": "user", "content": "build it"},
    ], "build it")]


def test_candidate_must_improve_ranking_to_be_promoted() -> None:
    baseline = {
        "pass_rate": 0.25,
        "syntax_error_rate": 0.1,
        "runtime_error_rate": 0.2,
        "mean_browser_reward": 0.5,
        "mean_javascript_reward": 0.7,
    }
    tied = candidate_rank(baseline, "candidate")
    current = candidate_rank(baseline, "current")
    assert select_best([current, tied])["name"] == "current"

    improved = candidate_rank({**baseline, "pass_rate": 0.3}, "candidate")
    assert select_best([current, improved])["name"] == "candidate"


def test_teacher_completion_disables_thinking_and_requests_repair(monkeypatch) -> None:
    captured = {}

    def fake_request(url, payload, timeout):
        captured.update({"url": url, "payload": payload, "timeout": timeout})
        return {
            "choices": [{
                "message": {"content": "<!doctype html><html></html>"},
                "finish_reason": "stop",
            }],
            "usage": {"completion_tokens": 1200},
        }

    monkeypatch.setattr("smollm2_lora.ralph_loop.request_json", fake_request)
    args = argparse.Namespace(
        teacher_model="teacher",
        teacher_temperature=0.3,
        teacher_max_tokens=1568,
        server_timeout_seconds=300,
    )

    completion, metadata = teacher_completion(
        "http://localhost:8080",
        "build it",
        args,
        previous_completion="<html>broken",
        rejection_reasons=["incomplete_document"],
    )

    assert completion.startswith("<!doctype html>")
    assert captured["payload"]["max_tokens"] == 1568
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "cdn.jsdelivr.net/npm/three@0.160.0" in captured["payload"]["messages"][0]["content"]
    assert "bare specifier 'three'" in captured["payload"]["messages"][0]["content"]
    assert "incomplete_document" in captured["payload"]["messages"][-1]["content"]
    assert metadata["finish_reason"] == "stop"
    assert metadata["usage"]["completion_tokens"] == 1200


def test_teacher_gate_accepts_functional_nonperfect_visual_result() -> None:
    result = RewardBreakdown(
        reward=0.9,
        loads=1.0,
        visual=0.9,
        behavior=1.0,
        requirements=0.8,
        compatibility=1.0,
        quality=0.75,
        complete_document=True,
        has_javascript=True,
        valid_imports=True,
        scene_created=True,
        camera_created=True,
        renderer_created=True,
    )

    assert teacher_rejection_reasons(result) == []