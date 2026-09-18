import json
from pathlib import Path

import pytest

from smollm2_lora import verified_sft
from smollm2_lora.browser_reward import RewardBreakdown
from smollm2_lora.verified_sft_data import audit_verified_sft_records


def result(*, syntax_failure=False, runtime_exception=False, errors=(), **overrides):
	values = {
		"reward": 0,
		"loads": 0,
		"visual": 0,
		"behavior": 0,
		"requirements": 0,
		"compatibility": 0,
		"quality": 0,
		"syntax_failure": syntax_failure,
		"runtime_exception": runtime_exception,
		"errors": errors,
	}
	values.update(overrides)
	return RewardBreakdown(
		**values,
	)


def record(prompt: str, completion: str) -> dict:
	return {"messages": [
		{"role": "system", "content": "Write HTML."},
		{"role": "user", "content": prompt},
		{"role": "assistant", "content": completion},
	]}


def test_audit_filters_syntax_and_runtime_failures() -> None:
	records = [record("clean", "ok"), record("syntax", "bad"), record("runtime", "boom")]
	progress = []
	outcomes = {
		"ok": result(),
		"bad": result(syntax_failure=True, errors=("SyntaxError",)),
		"boom": result(runtime_exception=True, errors=("ReferenceError",)),
	}

	clean, report = audit_verified_sft_records(
		records,
		lambda completion, prompt: outcomes[completion],
		lambda checked, clean_count, rejected: progress.append(
			(checked, clean_count, rejected)
		),
	)

	assert clean == records[:1]
	assert report["metric"] == "syntax_runtime_error_rate"
	assert report["error_loss"] == pytest.approx(2 / 3)
	assert report["syntax_errors"] == 1
	assert report["runtime_errors"] == 1
	assert [failure["index"] for failure in report["failures"]] == [1, 2]
	assert progress == [(1, 1, 0), (2, 1, 1), (3, 1, 2)]


def test_benchmark_profile_filters_clean_but_low_quality_targets() -> None:
	records = [record("strong", "strong"), record("blank", "blank")]
	strong = result(
		reward=0.8,
		loads=1,
		visual=1,
		behavior=1,
		requirements=1,
		compatibility=1,
		quality=1,
		complete_document=True,
		has_javascript=True,
		valid_imports=True,
		scene_created=True,
		camera_created=True,
		renderer_created=True,
		blank_canvas=False,
		missing_core_behavior=False,
	)
	blank = result(
		reward=0.3,
		complete_document=True,
		has_javascript=True,
		valid_imports=True,
		scene_created=True,
		camera_created=True,
		renderer_created=True,
		blank_canvas=True,
	)

	clean, report = audit_verified_sft_records(
		records,
		lambda completion, prompt: {"strong": strong, "blank": blank}[completion],
		quality_profile="benchmark",
	)

	assert clean == records[:1]
	assert report["metric"] == "benchmark_quality_rejection_rate"
	assert report["quality_profile"] == "benchmark"
	assert report["rejection_counts"]["blank_canvas"] == 1
	assert report["rejection_counts"]["low_browser_reward"] == 1


def test_preflight_writes_artifacts_without_loading_model(monkeypatch, tmp_path: Path) -> None:
	source = tmp_path / "train.jsonl"
	source.write_text(json.dumps(record("task", "clean")) + "\n", encoding="utf-8")
	output = tmp_path / "output"

	class StubScorer:
		def __init__(self, **kwargs):
			pass

		def score(self, completion, prompt):
			return result()

		def close(self):
			pass

	monkeypatch.setattr("sys.argv", [
		"verified-sft", "--data", str(source), "--output-dir", str(output),
		"--preflight-only",
	])
	monkeypatch.setattr(verified_sft, "IsolatedBrowserRewardScorer", StubScorer)
	monkeypatch.setattr(
		verified_sft,
		"load_base_model",
		lambda *args, **kwargs: pytest.fail("Preflight must not load a model"),
	)

	verified_sft.main()

	verified = (output / "verified_sft_train.jsonl").read_text(encoding="utf-8")
	report = json.loads((output / "verified_sft_report.json").read_text(encoding="utf-8"))
	assert json.loads(verified) == record("task", "clean")
	assert report["error_loss"] == 0
	assert report["clean_records"] == 1
