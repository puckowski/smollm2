import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.browser_reward import IsolatedBrowserRewardScorer
from smollm2_lora.modeling import compute_dtype, load_base_model, load_tokenizer
from smollm2_lora.train import (
	DEFAULT_LORA_ALPHA,
	DEFAULT_LORA_RANK,
	lora_dimensions,
	validate_continuation_dimensions,
)
from smollm2_lora.verified_sft_data import (
	QUALITY_PROFILES,
	audit_verified_sft_records,
	write_verified_sft_artifacts,
)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Filter SFT targets by browser execution, then train only on error-free targets."
	)
	parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
	parser.add_argument("--data", default="data/train-three.jsonl")
	parser.add_argument("--output-dir", default="outputs/verified-sft-lora")
	parser.add_argument("--epochs", type=float, default=5.0)
	parser.add_argument("--max-steps", type=int, default=-1)
	parser.add_argument("--learning-rate", type=float, default=5e-5)
	parser.add_argument("--max-seq-length", type=int, default=1536)
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument(
		"--lora-rank", type=int,
		help=f"LoRA rank for a new adapter (default: {DEFAULT_LORA_RANK}).",
	)
	parser.add_argument(
		"--lora-alpha", type=int,
		help=f"LoRA alpha for a new adapter (default: {DEFAULT_LORA_ALPHA}).",
	)
	parser.add_argument("--init-adapter")
	parser.add_argument("--browser-timeout-ms", type=int, default=8_000)
	parser.add_argument("--browser-settle-ms", type=int, default=250)
	parser.add_argument("--browser-hard-timeout-ms", type=int, default=25_000)
	parser.add_argument(
		"--quality-profile",
		choices=QUALITY_PROFILES,
		default="error-free",
		help="Use 'benchmark' to exclude clean but incomplete or low-quality targets.",
	)
	parser.add_argument(
		"--min-browser-reward",
		type=float,
		default=0.7,
		help="Minimum reward for the benchmark quality profile.",
	)
	parser.add_argument(
		"--preflight-only",
		action="store_true",
		help="Write verified data and the error-loss report without loading a model.",
	)
	return parser.parse_args()


def _load_jsonl(path: Path) -> list[dict]:
	records = []
	for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
		if not line.strip():
			continue
		try:
			record = json.loads(line)
		except json.JSONDecodeError as error:
			raise ValueError(f"Invalid JSON on line {line_number} of {path}: {error}") from error
		if not isinstance(record, dict):
			raise TypeError(f"Line {line_number} of {path} must contain a JSON object.")
		records.append(record)
	return records


def main() -> None:
	args = parse_args()
	source_path = Path(args.data)
	if not source_path.is_file():
		raise FileNotFoundError(f"Training data not found: {source_path}")
	if args.init_adapter and Path(args.output_dir).resolve() == Path(args.init_adapter).resolve():
		raise ValueError("Verified SFT output must not overwrite the initial adapter.")
	lora_rank, lora_alpha = lora_dimensions(args)
	if args.init_adapter:
		adapter_path = Path(args.init_adapter)
		if not adapter_path.is_dir():
			raise FileNotFoundError(f"Initial adapter not found: {adapter_path}")
		validate_continuation_dimensions(args, adapter_path)

	output_dir = Path(args.output_dir)
	verified_data_path = output_dir / "verified_sft_train.jsonl"
	report_path = output_dir / "verified_sft_report.json"
	scorer = IsolatedBrowserRewardScorer(
		timeout_ms=args.browser_timeout_ms,
		settle_ms=args.browser_settle_ms,
		hard_timeout_ms=args.browser_hard_timeout_ms,
	)
	records = _load_jsonl(source_path)
	record_count = len(records)
	print(f"Verified SFT preflight: checking {record_count} targets in Chromium...", flush=True)

	def print_progress(checked: int, clean: int, rejected: int) -> None:
		print(
			f"Verified SFT preflight: {checked}/{record_count} checked "
			f"({clean} clean, {rejected} rejected)",
			flush=True,
		)

	try:
		clean_records, report = audit_verified_sft_records(
			records,
			scorer.score,
			print_progress,
			quality_profile=args.quality_profile,
			min_browser_reward=args.min_browser_reward,
		)
	finally:
		scorer.close()
	report["lora"] = {
		"rank": lora_rank,
		"alpha": lora_alpha,
		"initial_adapter": args.init_adapter,
	}
	write_verified_sft_artifacts(
		source_path=source_path,
		clean_records=clean_records,
		report=report,
		data_path=verified_data_path,
		report_path=report_path,
	)
	print(
		f"Verified SFT preflight: {report['clean_records']}/{report['total_records']} clean; "
		f"syntax/runtime error loss={report['error_loss']:.6f}.",
		flush=True,
	)
	if not clean_records:
		raise ValueError("No error-free SFT records remain after browser verification.")
	if args.preflight_only:
		return

	set_seed(args.seed)
	tokenizer = load_tokenizer(args.model_id)
	model = prepare_model_for_kbit_training(
		load_base_model(args.model_id, training=True),
		use_gradient_checkpointing=True,
	)
	if args.init_adapter:
		model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
	lora_config = LoraConfig(
		r=lora_rank,
		lora_alpha=lora_alpha,
		lora_dropout=0.05,
		bias="none",
		task_type="CAUSAL_LM",
		target_modules=[
			"q_proj",
			"k_proj",
			"v_proj",
			"o_proj",
			"gate_proj",
			"up_proj",
			"down_proj",
		],
	)
	training_config = SFTConfig(
		output_dir=args.output_dir,
		num_train_epochs=args.epochs,
		max_steps=args.max_steps,
		learning_rate=args.learning_rate,
		per_device_train_batch_size=args.batch_size,
		gradient_accumulation_steps=args.gradient_accumulation_steps,
		gradient_checkpointing=True,
		max_seq_length=args.max_seq_length,
		logging_steps=1,
		save_strategy="epoch" if args.max_steps < 0 else "steps",
		save_steps=10,
		optim="paged_adamw_8bit",
		bf16=compute_dtype() == torch.bfloat16,
		fp16=compute_dtype() == torch.float16,
		report_to="none",
		seed=args.seed,
		dataset_num_proc=1,
	)
	trainer = SFTTrainer(
		model=model,
		args=training_config,
		train_dataset=Dataset.from_list(clean_records),
		peft_config=None if args.init_adapter else lora_config,
		processing_class=tokenizer,
	)
	trainer.train()
	trainer.save_model(args.output_dir)
	tokenizer.save_pretrained(args.output_dir)
	print(f"Verified SFT LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
	main()
