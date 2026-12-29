import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import set_seed
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

from smollm2_lora import DEFAULT_MODEL_ID, browser_reward
from smollm2_lora.browser_reward import IsolatedBrowserRewardScorer
from smollm2_lora.looped_inference import (
	add_loop_arguments,
	enable_training_decoder_loop,
	validate_loop_arguments,
)
from smollm2_lora.modeling import compute_dtype, load_base_model, load_tokenizer
from smollm2_lora.sft_kl import KLSFTTrainer, validate_sft_kl_coefficient
from smollm2_lora.train import (
	DEFAULT_LORA_ALPHA,
	DEFAULT_LORA_RANK,
	lora_dimensions,
	validate_continuation_dimensions,
)
from smollm2_lora.verified_sft_cache import VerifiedSFTScoreCache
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
	parser.add_argument(
		"--sft-kl-coef",
		type=float,
		default=0.0,
		help="KL penalty against the starting policy for SFT; 0 disables it (default).",
	)
	parser.add_argument("--max-seq-length", type=int, default=1536)
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
	parser.add_argument(
		"--base-fp16",
		action="store_true",
		help="Load unquantized FP16 base weights instead of the default 4-bit base.",
	)
	parser.add_argument(
		"--base-bf16",
		action="store_true",
		help="Load unquantized BF16 base weights instead of the default 4-bit base.",
	)
	parser.add_argument("--lr-scheduler-type", default="linear")
	parser.add_argument("--warmup-ratio", type=float, default=0.0)
	parser.add_argument("--weight-decay", type=float, default=0.0)
	parser.add_argument("--neftune-noise-alpha", type=float, default=None)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument(
		"--completion-only-loss",
		action="store_true",
		help="Train only on the final assistant completion, excluding system and user tokens.",
	)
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
		"--score-cache",
		help="SQLite cache for browser scores (defaults to verified_sft_score_cache.sqlite3 "
		"inside the output directory).",
	)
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
	add_loop_arguments(parser)
	args = parser.parse_args()
	validate_loop_arguments(parser, args)
	if args.base_fp16 and args.base_bf16:
		parser.error("Cannot enable both --base-fp16 and --base-bf16.")
	try:
		validate_sft_kl_coefficient(args.sft_kl_coef)
	except ValueError as error:
		parser.error(str(error))
	return args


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
	records = _load_jsonl(source_path)
	record_count = len(records)
	score_cache_path = Path(args.score_cache) if args.score_cache else (
		output_dir / "verified_sft_score_cache.sqlite3"
	)
	scorer = IsolatedBrowserRewardScorer(
		timeout_ms=args.browser_timeout_ms,
		settle_ms=args.browser_settle_ms,
		hard_timeout_ms=args.browser_hard_timeout_ms,
	)
	try:
		playwright_version = version("playwright")
	except PackageNotFoundError:
		playwright_version = "not-installed"
	score_cache = VerifiedSFTScoreCache(
		score_cache_path,
		scorer.score,
		{
			"browser_reward_sha256": hashlib.sha256(
				Path(browser_reward.__file__).read_bytes()
			).hexdigest(),
			"playwright_version": playwright_version,
			"timeout_ms": args.browser_timeout_ms,
			"settle_ms": args.browser_settle_ms,
			"hard_timeout_ms": args.browser_hard_timeout_ms,
		},
	)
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
			score_cache.score,
			print_progress,
			quality_profile=args.quality_profile,
			min_browser_reward=args.min_browser_reward,
		)
	finally:
		try:
			scorer.close()
		finally:
			score_cache.close()
	report["score_cache"] = {
		"path": str(score_cache_path),
		"hits": score_cache.hits,
		"misses": score_cache.misses,
	}
	report["lora"] = {
		"rank": lora_rank,
		"alpha": lora_alpha,
		"initial_adapter": args.init_adapter,
	}
	report["loop"] = {
		"passes": args.loop_passes,
		"layers": list(args.loop_layers) if args.loop_layers is not None else None,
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
		f"syntax/runtime error loss={report['error_loss']:.6f}; "
		f"score cache={score_cache.hits} hits, {score_cache.misses} misses.",
		flush=True,
	)
	if not clean_records:
		raise ValueError("No error-free SFT records remain after browser verification.")
	if args.preflight_only:
		return

	set_seed(args.seed)
	tokenizer = load_tokenizer(args.model_id)
	if args.base_fp16:
		model = load_base_model(args.model_id, training=True, base_fp16=True)
	elif args.base_bf16:
		model = load_base_model(args.model_id, training=True, base_bf16=True)
	else:
		model = prepare_model_for_kbit_training(
			load_base_model(args.model_id, training=True),
			use_gradient_checkpointing=True,
		)
	if args.init_adapter:
		model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
		if args.sft_kl_coef > 0:
			model.load_adapter(
				str(adapter_path),
				adapter_name="sft_kl_reference",
				is_trainable=False,
			)
			model.set_adapter("default")
	if args.loop_passes > 1:
		loop_layers = enable_training_decoder_loop(
			model,
			args.loop_passes,
			(args.loop_layers[0], args.loop_layers[1]) if args.loop_layers else None,
		)
		report["loop"]["layers"] = list(loop_layers)
		report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
		print(
			f"Verified SFT decoder loop: passes={args.loop_passes}, "
			f"layers={loop_layers[0]}..{loop_layers[1]}",
			flush=True,
		)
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
	unquantized_base = args.base_fp16 or args.base_bf16
	sft_extra = {}
	if args.neftune_noise_alpha is not None:
		sft_extra["neftune_noise_alpha"] = args.neftune_noise_alpha
	training_config = SFTConfig(
		output_dir=args.output_dir,
		num_train_epochs=args.epochs,
		max_steps=args.max_steps,
		learning_rate=args.learning_rate,
		lr_scheduler_type=args.lr_scheduler_type,
		warmup_ratio=args.warmup_ratio,
		weight_decay=args.weight_decay,
		per_device_train_batch_size=args.batch_size,
		gradient_accumulation_steps=args.gradient_accumulation_steps,
		gradient_checkpointing=True,
		gradient_checkpointing_kwargs={"use_reentrant": False} if unquantized_base else None,
		max_seq_length=args.max_seq_length,
		logging_steps=1,
		save_strategy="epoch" if args.max_steps < 0 else "steps",
		save_steps=10,
		optim="paged_adamw_8bit",
		bf16=args.base_bf16 or (not args.base_fp16 and compute_dtype() == torch.bfloat16),
		fp16=args.base_fp16 or (not args.base_bf16 and compute_dtype() == torch.float16),
		report_to="none",
		seed=args.seed,
		dataset_num_proc=1,
		**sft_extra,
	)
	data_collator = None
	if args.completion_only_loss:
		data_collator = DataCollatorForCompletionOnlyLM(
			response_template="<|im_start|>assistant\n",
			tokenizer=tokenizer,
		)
	trainer_class = KLSFTTrainer if args.sft_kl_coef > 0 else SFTTrainer
	trainer_kwargs = {}
	if args.sft_kl_coef > 0:
		trainer_kwargs = {
			"kl_coefficient": args.sft_kl_coef,
			"reference_adapter_name": (
				"sft_kl_reference" if args.init_adapter else None
			),
		}
	trainer = trainer_class(
		model=model,
		args=training_config,
		train_dataset=Dataset.from_list(clean_records),
		peft_config=None if args.init_adapter else lora_config,
		processing_class=tokenizer,
		data_collator=data_collator,
		**trainer_kwargs,
	)
	trainer.train()
	trainer.save_model(args.output_dir)
	tokenizer.save_pretrained(args.output_dir)
	print(f"Verified SFT LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
	main()
