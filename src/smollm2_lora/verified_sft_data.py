import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from smollm2_lora.browser_reward import RewardBreakdown, javascript_correctness_reward

QUALITY_PROFILES = ("error-free", "benchmark")


def _rejection_reasons(
	result: RewardBreakdown,
	*,
	quality_profile: str,
	min_browser_reward: float,
) -> list[str]:
	reasons = []
	if result.syntax_failure:
		reasons.append("syntax_failure")
	if result.runtime_exception:
		reasons.append("runtime_exception")
	if quality_profile == "benchmark":
		checks = {
			"incomplete_document": not result.complete_document,
			"javascript_not_perfect": javascript_correctness_reward(result) != 1.0,
			"browser_errors": bool(result.errors) or result.early_runtime_exception,
			"blank_canvas": result.blank_canvas,
			"missing_core_behavior": result.missing_core_behavior,
			"partial_requirements": result.requirements != 1.0,
			"partial_quality": result.quality != 1.0,
			"low_browser_reward": result.reward < min_browser_reward,
		}
		reasons.extend(name for name, failed in checks.items() if failed)
	return reasons


def _message_text(record: dict[str, Any], role: str) -> str:
	messages = record.get("messages")
	if not isinstance(messages, list) or not messages:
		raise ValueError("Verified SFT records must contain a non-empty messages list.")
	matching = [
		message.get("content", "")
		for message in messages
		if isinstance(message, dict) and message.get("role") == role
	]
	if not matching or not isinstance(matching[-1], str) or not matching[-1].strip():
		raise ValueError(f"Verified SFT records must contain a non-empty {role} message.")
	return matching[-1]


def audit_verified_sft_records(
	records: Iterable[dict[str, Any]],
	score: Callable[[str, str], RewardBreakdown],
	progress: Callable[[int, int, int], None] | None = None,
	*,
	quality_profile: str = "error-free",
	min_browser_reward: float = 0.7,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
	if quality_profile not in QUALITY_PROFILES:
		raise ValueError(f"Unknown quality profile: {quality_profile}")
	if not 0 <= min_browser_reward <= 1:
		raise ValueError("Minimum browser reward must be between 0 and 1.")
	clean_records: list[dict[str, Any]] = []
	failures: list[dict[str, Any]] = []
	total = 0
	syntax_errors = 0
	runtime_errors = 0
	rejection_counts: dict[str, int] = {}

	for index, record in enumerate(records):
		prompt = _message_text(record, "user")
		completion = _message_text(record, "assistant")
		result = score(completion, prompt)
		total += 1
		reasons = _rejection_reasons(
			result,
			quality_profile=quality_profile,
			min_browser_reward=min_browser_reward,
		)
		error_loss = int(bool(reasons))
		syntax_errors += int(result.syntax_failure)
		runtime_errors += int(result.runtime_exception)
		if error_loss == 0:
			clean_records.append(record)
		else:
			for reason in reasons:
				rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
			failures.append({
				"index": index,
				"error_loss": error_loss,
				"syntax_failure": result.syntax_failure,
				"runtime_exception": result.runtime_exception,
				"reasons": reasons,
				"errors": list(result.errors),
			})
		if progress is not None:
			progress(total, len(clean_records), len(failures))

	if total == 0:
		raise ValueError("Verified SFT data must contain at least one record.")
	report = {
		"metric": (
			"syntax_runtime_error_rate"
			if quality_profile == "error-free"
			else "benchmark_quality_rejection_rate"
		),
		"error_loss": len(failures) / total,
		"quality_profile": quality_profile,
		"min_browser_reward": min_browser_reward,
		"total_records": total,
		"clean_records": len(clean_records),
		"rejected_records": len(failures),
		"syntax_errors": syntax_errors,
		"runtime_errors": runtime_errors,
		"rejection_counts": rejection_counts,
		"failures": failures,
	}
	return clean_records, report


def write_verified_sft_artifacts(
	*,
	source_path: Path,
	clean_records: list[dict[str, Any]],
	report: dict[str, Any],
	data_path: Path,
	report_path: Path,
) -> None:
	data_path.parent.mkdir(parents=True, exist_ok=True)
	report_path.parent.mkdir(parents=True, exist_ok=True)
	data_path.write_text(
		"".join(json.dumps(record, ensure_ascii=False) + "\n" for record in clean_records),
		encoding="utf-8",
	)
	report = {
		**report,
		"source": str(source_path),
		"source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
		"verified_data": str(data_path),
	}
	report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
