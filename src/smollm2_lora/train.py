import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import set_seed
from trl import (
    DataCollatorForCompletionOnlyLM,
    DPOConfig,
    DPOTrainer,
    GRPOConfig,
    GRPOTrainer,
    SFTConfig,
    SFTTrainer,
)

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.browser_reward import BrowserRewardBatch, BrowserRewardFunction
from smollm2_lora.dpo_data import (
    audit_preferences,
    require_untruncated,
    split_preferences,
    validate_preference_dataset,
)
from smollm2_lora.modeling import (
    compute_dtype,
    load_base_model,
    load_tokenizer,
    non_ascii_token_ids,
)
from smollm2_lora.sft_kl import KLSFTTrainer, validate_sft_kl_coefficient

DEFAULT_LORA_RANK = 32
DEFAULT_LORA_ALPHA = 64


def lora_dimensions(args: argparse.Namespace) -> tuple[int, int]:
    requested_rank = getattr(args, "lora_rank", None)
    requested_alpha = getattr(args, "lora_alpha", None)
    rank = DEFAULT_LORA_RANK if requested_rank is None else requested_rank
    alpha = DEFAULT_LORA_ALPHA if requested_alpha is None else requested_alpha
    if rank <= 0 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive integers.")
    return rank, alpha


def validate_continuation_dimensions(args: argparse.Namespace, adapter_path: Path) -> None:
    requested_rank = getattr(args, "lora_rank", None)
    requested_alpha = getattr(args, "lora_alpha", None)
    if requested_rank is None and requested_alpha is None:
        return
    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Adapter configuration not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    stored_rank = config.get("r")
    stored_alpha = config.get("lora_alpha")
    if ((requested_rank is not None and requested_rank != stored_rank)
            or (requested_alpha is not None and requested_alpha != stored_alpha)):
        raise ValueError(
            f"Cannot resize an existing LoRA adapter from rank {stored_rank}/alpha {stored_alpha}. "
            "Train a fresh adapter without --init-adapter to use new dimensions."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SmolLM2-1.7B-Instruct with LoRA.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="outputs/smollm2-support-lora")
    parser.add_argument("--epochs", type=float, help="Defaults: SFT 10, DPO 1; GRPO uses a bounded step budget.")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="SFT learning rate.")
    parser.add_argument(
        "--sft-kl-coef",
        type=float,
        default=0.0,
        help="KL penalty against the starting policy for SFT; 0 disables it (default).",
    )
    parser.add_argument("--max-seq-length", type=int, help="Total prompt + answer tokens: DPO defaults to 2048, SFT to 1024.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument(
        "--base-fp16",
        action="store_true",
        help="For SFT, load unquantized FP16 base weights instead of the default 4-bit base.",
    )
    parser.add_argument(
        "--completion-only-loss",
        action="store_true",
        help="For SFT, train only on the final assistant completion.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--lora-rank", type=int,
        help=f"LoRA rank for a new adapter (default: {DEFAULT_LORA_RANK}); cannot resize an existing adapter.",
    )
    parser.add_argument(
        "--lora-alpha", type=int,
        help=f"LoRA alpha for a new adapter (default: {DEFAULT_LORA_ALPHA}); cannot resize an existing adapter.",
    )
    training_mode = parser.add_mutually_exclusive_group()
    training_mode.add_argument(
        "--rlvr-browser",
        action="store_true",
        help="Use GRPO with Playwright-verified rewards instead of supervised fine-tuning.",
    )
    training_mode.add_argument(
        "--dpo",
        action="store_true",
        help="Use direct preference optimization instead of supervised fine-tuning.",
    )
    parser.add_argument("--dpo-learning-rate", type=float, default=5e-7)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument(
        "--dpo-rpo-alpha", type=float, default=0.2,
        help="Chosen-answer NLL weight added to DPO to retain good outputs; 0 selects pure DPO.",
    )
    parser.add_argument("--dpo-eval-fraction", type=float, default=0.1,
                        help="Fraction of unique preference prompts reserved for validation; 0 disables it.")
    parser.add_argument("--dpo-eval-data", help="Separate preference validation JSONL; overrides the split.")
    parser.add_argument("--dpo-save-steps", type=int, default=10,
                        help="Save/evaluate every N optimizer steps, including within a single epoch.")
    parser.add_argument("--dpo-preflight-only", action="store_true",
                        help="Validate DPO data/token lengths and write an audit without loading the model.")
    parser.add_argument("--rlvr-learning-rate", type=float, default=1e-7)
    parser.add_argument("--rlvr-temperature", type=float, default=0.1)
    parser.add_argument(
        "--rlvr-allow-non-ascii",
        action="store_true",
        help="Allow non-ASCII tokens in GRPO candidates; disabled by default for code training.",
    )
    parser.add_argument(
        "--rlvr-beta",
        type=float,
        default=0.0,
        help=(
            "KL coefficient. Keep at zero when continuing an SFT PEFT adapter because "
            "TRL uses the adapter-disabled base model as its reference policy."
        ),
    )
    parser.add_argument("--javascript-reward-weight", type=float, default=0.8)
    parser.add_argument("--quality-reward-weight", type=float, default=0.2)
    parser.add_argument(
        "--init-adapter",
        help="Existing LoRA adapter to continue training with SFT, DPO, or browser-verified GRPO.",
    )
    parser.add_argument(
        "--rlvr-max-steps",
        type=int,
        default=64,
        help="Default GRPO step budget when --max-steps is not supplied.",
    )
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-prompt-length", type=int,
                        help="DPO defaults to 256 (validated without truncation); GRPO to 128.")
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--browser-timeout-ms", type=int, default=8_000)
    parser.add_argument("--browser-settle-ms", type=int, default=250)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 1.0 if args.dpo else 10.0
    if args.max_seq_length is None:
        args.max_seq_length = 2048 if args.dpo else 1024
    if args.max_prompt_length is None:
        args.max_prompt_length = 256 if args.dpo else 128
    if args.dpo_preflight_only and not args.dpo:
        parser.error("--dpo-preflight-only requires --dpo")
    if args.base_fp16 and (args.dpo or args.rlvr_browser):
        parser.error("--base-fp16 is only supported for SFT.")
    if args.completion_only_loss and (args.dpo or args.rlvr_browser):
        parser.error("--completion-only-loss is only supported for SFT.")
    try:
        validate_sft_kl_coefficient(args.sft_kl_coef)
    except ValueError as error:
        parser.error(str(error))
    if args.sft_kl_coef > 0 and (args.dpo or args.rlvr_browser):
        parser.error("--sft-kl-coef is only supported for SFT.")
    return args


def prompt_only_dataset(dataset):
    def select_prompt(record: dict) -> dict:
        messages = record["messages"]
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("RLVR records must end with an assistant message.")
        return {"prompt": messages[:-1]}

    return dataset.map(select_prompt, remove_columns=dataset.column_names)


def prepare_dpo_data(args, dataset, tokenizer):
    """Fail before allocating GPU memory, and preserve an auditable input fingerprint."""
    for name in ("dpo_learning_rate", "dpo_beta", "dpo_save_steps"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite.")
    if not math.isfinite(args.dpo_rpo_alpha) or args.dpo_rpo_alpha < 0:
        raise ValueError("--dpo-rpo-alpha must be non-negative and finite.")
    if args.init_adapter and Path(args.output_dir).resolve() == Path(args.init_adapter).resolve():
        raise ValueError("DPO output must not overwrite the initial SFT adapter.")
    audit = audit_preferences(dataset, tokenizer, max_length=args.max_seq_length,
                              max_prompt_length=args.max_prompt_length)
    audit.update({"source": str(args.data), "source_sha256": hashlib.sha256(
        Path(args.data).read_bytes()).hexdigest(), "init_adapter": args.init_adapter})
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "dpo_data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    require_untruncated(audit)
    eval_dataset = None
    if args.dpo_eval_data:
        eval_dataset = load_dataset("json", data_files=args.dpo_eval_data, split="train")
        eval_audit = audit_preferences(eval_dataset, tokenizer, max_length=args.max_seq_length,
                                      max_prompt_length=args.max_prompt_length)
        require_untruncated(eval_audit)
        audit["validation_source"] = args.dpo_eval_data
        audit["validation_sha256"] = hashlib.sha256(Path(args.dpo_eval_data).read_bytes()).hexdigest()
        audit["validation_audit"] = eval_audit
    dataset, eval_dataset = split_preferences(
        dataset, eval_fraction=args.dpo_eval_fraction, seed=args.seed, eval_dataset=eval_dataset,
    )
    audit.update({"train_pairs": len(dataset),
                  "eval_pairs": len(eval_dataset) if eval_dataset is not None else 0,
                  "split_seed": args.seed, "eval_fraction": args.dpo_eval_fraction})
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"DPO preflight: {audit['train_pairs']} training pairs, {audit['eval_pairs']} validation "
          f"pairs; maximum full sequence {audit['sequence_tokens']['max']} tokens; no truncation.")
    if audit.get("incomplete_html_chosen"):
        print(f"DPO warning: {audit['incomplete_html_chosen']} chosen HTML answers are incomplete. "
              "Re-score legacy pairs with smollm2-generate-dpo --rescore-data before training.")
    return dataset, eval_dataset


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")
    lora_rank, lora_alpha = lora_dimensions(args)
    if args.init_adapter:
        adapter_path = Path(args.init_adapter)
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"Initial adapter not found: {adapter_path}")
        validate_continuation_dimensions(args, adapter_path)

    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model_id)
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    eval_dataset = None
    if args.dpo:
        dataset, eval_dataset = prepare_dpo_data(args, dataset, tokenizer)
        if args.dpo_preflight_only:
            return
    if args.base_fp16:
        model = load_base_model(args.model_id, training=True, base_fp16=True)
    else:
        model = prepare_model_for_kbit_training(
            load_base_model(args.model_id, training=True),
            use_gradient_checkpointing=not args.rlvr_browser,
        )
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        if args.dpo:
            model.load_adapter(str(adapter_path), adapter_name="reference", is_trainable=False)
            model.set_adapter("default")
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
    if args.dpo:
        validate_preference_dataset(dataset)
        training_config = DPOConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.dpo_learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=True,
            max_length=args.max_seq_length,
            max_prompt_length=args.max_prompt_length,
            truncation_mode="keep_start",  # Preflight forbids truncation; defense in depth.
            beta=args.dpo_beta,
            rpo_alpha=args.dpo_rpo_alpha or None,
            model_adapter_name="default" if args.init_adapter else None,
            ref_adapter_name="reference" if args.init_adapter else None,
            logging_steps=1,
            save_strategy="steps",
            save_steps=args.dpo_save_steps,
            eval_strategy="steps" if eval_dataset is not None else "no",
            eval_steps=args.dpo_save_steps,
            load_best_model_at_end=eval_dataset is not None,
            metric_for_best_model="eval_loss" if eval_dataset is not None else None,
            greater_is_better=False,
            optim="paged_adamw_8bit",
            bf16=compute_dtype() == torch.bfloat16,
            fp16=compute_dtype() == torch.float16,
            report_to="none",
            seed=args.seed,
            dataset_num_proc=1,
        )
        trainer = DPOTrainer(
            model=model,
            args=training_config,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            peft_config=None if args.init_adapter else lora_config,
            processing_class=tokenizer,
        )
        initial_metrics = trainer.evaluate() if eval_dataset is not None else None
        trainer.train()
        final_metrics = trainer.evaluate() if eval_dataset is not None else None
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        Path(args.output_dir, "dpo_run_report.json").write_text(json.dumps({
            "settings": vars(args), "initial_eval": initial_metrics, "final_eval": final_metrics,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "note": "Preference validation loss is a surrogate, not browser correctness. "
                "Compare saved checkpoints AND the SFT baseline on separate development prompts.",
        }, indent=2), encoding="utf-8")
        print(f"DPO LoRA adapter saved to {args.output_dir}")
        return

    if args.rlvr_browser:
        if args.batch_size % args.num_generations != 0:
            raise ValueError("--batch-size must be divisible by --num-generations for GRPO.")
        if args.rlvr_temperature <= 0:
            raise ValueError(
                "--rlvr-temperature must be greater than zero. TRL GRPO always samples, and "
                "temperature 0 would either fail generation or produce identical candidates "
                "with no comparative learning signal. Use --rlvr-temperature 0.1 for the "
                "lowest practical setting."
            )
        if args.javascript_reward_weight < 0 or args.quality_reward_weight < 0:
            raise ValueError("Reward weights must be non-negative.")
        if args.javascript_reward_weight + args.quality_reward_weight == 0:
            raise ValueError("At least one reward weight must be positive.")
        if args.init_adapter and args.rlvr_beta > 0:
            print(
                "RLVR warning: TRL computes KL against the adapter-disabled base model, not "
                "the initial SFT adapter. A positive --rlvr-beta can erase SFT behavior."
            )
        rlvr_max_steps = args.max_steps if args.max_steps > 0 else args.rlvr_max_steps
        if args.gradient_accumulation_steps > 1:
            print(
                "RLVR note: gradient accumulation delays progress logs and multiplies generation "
                "work per optimizer step. Use 1 for the fastest run."
            )
        print(
            "RLVR configuration: "
            f"steps={rlvr_max_steps}, generations={args.num_generations}, "
            f"prompt_tokens={args.max_prompt_length}, "
            f"completion_tokens={args.max_completion_length}, "
            f"temperature={args.rlvr_temperature}, "
            f"javascript_weight={args.javascript_reward_weight}, "
            f"quality_weight={args.quality_reward_weight}, "
            f"candidate_evaluations~="
            f"{rlvr_max_steps * args.gradient_accumulation_steps * args.batch_size}"
        )
        training_config = GRPOConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            max_steps=rlvr_max_steps,
            learning_rate=args.rlvr_learning_rate,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=False,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            num_generations=args.num_generations,
            temperature=args.rlvr_temperature,
            beta=args.rlvr_beta,
            reward_weights=[args.javascript_reward_weight, args.quality_reward_weight],
            logging_steps=1,
            log_completions=True,
            save_strategy="steps",
            save_steps=max(1, min(16, rlvr_max_steps)),
            save_total_limit=8,
            optim="paged_adamw_8bit",
            bf16=compute_dtype() == torch.bfloat16,
            fp16=compute_dtype() == torch.float16,
            report_to="none",
            seed=args.seed,
        )
        reward_batch = BrowserRewardBatch(
            timeout_ms=args.browser_timeout_ms,
            settle_ms=args.browser_settle_ms,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=[
                BrowserRewardFunction(kind="javascript", batch=reward_batch),
                BrowserRewardFunction(kind="quality", batch=reward_batch),
            ],
            args=training_config,
            train_dataset=prompt_only_dataset(dataset),
            peft_config=None if args.init_adapter else lora_config,
            processing_class=tokenizer,
        )
        if not args.rlvr_allow_non_ascii:
            trainer.generation_config.suppress_tokens = non_ascii_token_ids(tokenizer)
        trainer.train()
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"RLVR LoRA adapter saved to {args.output_dir}")
        return

    training_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.base_fp16 else None,
        max_seq_length=args.max_seq_length,
        logging_steps=1,
        save_strategy="epoch" if args.max_steps < 0 else "steps",
        save_steps=10,
        optim="paged_adamw_8bit",
        bf16=not args.base_fp16 and compute_dtype() == torch.bfloat16,
        fp16=args.base_fp16 or compute_dtype() == torch.float16,
        report_to="none",
        seed=args.seed,
        dataset_num_proc=1,
    )
    sft_kl_coef = getattr(args, "sft_kl_coef", 0.0)
    trainer_class = KLSFTTrainer if sft_kl_coef > 0 else SFTTrainer
    trainer_kwargs = {}
    if getattr(args, "completion_only_loss", False):
        trainer_kwargs["data_collator"] = DataCollatorForCompletionOnlyLM(
            response_template="<|im_start|>assistant\n",
            tokenizer=tokenizer,
        )
    if sft_kl_coef > 0:
        reference_adapter_name = None
        if args.init_adapter:
            model.load_adapter(
                str(adapter_path),
                adapter_name="sft_kl_reference",
                is_trainable=False,
            )
            model.set_adapter("default")
            reference_adapter_name = "sft_kl_reference"
        trainer_kwargs.update({
            "kl_coefficient": sft_kl_coef,
            "reference_adapter_name": reference_adapter_name,
        })
    trainer = trainer_class(
        model=model,
        args=training_config,
        train_dataset=dataset,
        peft_config=None if args.init_adapter else lora_config,
        processing_class=tokenizer,
        **trainer_kwargs,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
