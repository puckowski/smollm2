"""Train or use a reasoning LoRA alongside a frozen coding LoRA."""

import argparse
import json
import logging
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftConfig, PeftModel, prepare_model_for_kbit_training
from peft.tuners.lora.layer import LoraLayer
from transformers import DataCollatorForSeq2Seq, StoppingCriteria, set_seed
from trl import SFTConfig, SFTTrainer

from smollm2_lora import DEFAULT_MODEL_ID
from smollm2_lora.constrained_plan import (
    PlanGrammar,
    add_constrained_plan_argument,
    label_plan,
    planner_messages,
    validate_constrained_plan_argument,
)
from smollm2_lora.modeling import (
    add_threejs_html_prefix_argument,
    append_system_instruction,
    complete_chat,
    compute_dtype,
    is_code_started,
    load_base_model,
    load_tokenizer,
    non_ascii_token_ids,
    resolve_response_prefix,
    validate_reasoning_prefix_arguments,
    validate_reasoning_temperature,
)

SYSTEM = (
    "You are a Three.js coding assistant. Give a brief solution plan under "
    "'Plan:', then provide the complete standalone HTML under 'HTML:'."
)
LOGGER = logging.getLogger(__name__)


def activate_adapters(model: PeftModel, *, train_reasoning: bool) -> None:
    # PEFT's public PeftModel.set_adapter accepts only one name in version 0.14.
    model.base_model.set_adapter(["default", "reasoning"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, LoraLayer):
            for layer_name in module.adapter_layer_names:
                adapters = getattr(module, layer_name)
                if "reasoning" in adapters:
                    adapters["reasoning"].requires_grad_(train_reasoning)
            if "default" in module.lora_dropout:
                dropout = module.lora_dropout["default"]
                if isinstance(dropout, torch.nn.Dropout):
                    dropout.p = 0.0
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if train_reasoning and not trainable:
        raise ValueError("The reasoning adapter has no trainable parameters.")
    if model.active_adapters != ["default", "reasoning"]:
        raise RuntimeError(f"Unexpected active adapters: {model.active_adapters}")


def load_stacked_model(
    coding_adapter: str,
    model_id: str,
    *,
    training: bool,
    reasoning_adapter: str | None = None,
    rank: int = 16,
    alpha: int = 32,
    fp16: bool = False,
    base_fp16: bool = False,
) -> PeftModel:
    if training and base_fp16:
        raise ValueError("Unquantized FP16 base weights are only supported for stacked inference.")
    config = PeftConfig.from_pretrained(coding_adapter)
    if config.peft_type != "LORA" or config.bias != "none" or config.modules_to_save:
        raise ValueError("The coding adapter must be LoRA with bias='none' and no modules_to_save.")
    if config.base_model_name_or_path != model_id:
        raise ValueError(
            f"Coding adapter expects base model {config.base_model_name_or_path!r}, "
            f"not {model_id!r}."
        )
    model = load_base_model(model_id, training=training, fp16=fp16, base_fp16=base_fp16)
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, coding_adapter, is_trainable=False)
    if training and reasoning_adapter is None:
        model.add_adapter(
            "reasoning",
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"],
            ),
        )
    elif reasoning_adapter is not None:
        reasoning_config = PeftConfig.from_pretrained(reasoning_adapter)
        if (reasoning_config.peft_type != "LORA" or reasoning_config.bias != "none"
                or reasoning_config.modules_to_save):
            raise ValueError("The reasoning adapter must be LoRA with bias='none' and no modules_to_save.")
        if reasoning_config.base_model_name_or_path != model_id:
            raise ValueError(
                f"Reasoning adapter expects base model {reasoning_config.base_model_name_or_path!r}, "
                f"not {model_id!r}."
            )
        model.load_adapter(reasoning_adapter, adapter_name="reasoning", is_trainable=training)
    else:
        raise ValueError("A reasoning adapter is required for inference.")
    activate_adapters(model, train_reasoning=training)
    return model


def validate_data(dataset, tokenizer, max_length: int, *, check_length: bool = True) -> None:
    if len(dataset) == 0:
        raise ValueError("Reasoning training data is empty.")
    for index, record in enumerate(dataset):
        messages = record.get("messages")
        if not messages or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"Record {index + 1} must contain system, user, assistant messages.")
        if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
            raise ValueError(f"Record {index + 1} has empty or invalid message content.")
        if not check_length:
            continue
        token_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if len(token_ids) > max_length:
            raise ValueError(
                f"Record {index + 1} has {len(token_ids)} tokens, exceeding "
                f"--max-seq-length {max_length}; increase the limit rather than truncating."
            )


def tokenize_plan_record(record, tokenizer):
    messages = record["messages"]
    answer = messages[-1]["content"]
    separator = "\n\nHTML:\n"
    if not answer.startswith("Plan: ") or answer.count(separator) != 1:
        raise ValueError("Plan-only training requires a Plan: section followed by HTML:.")
    plan, _ = answer.split(separator, 1)
    if not plan[len("Plan: "):].strip():
        raise ValueError("Plan-only training requires a nonempty plan.")
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not text.startswith(prefix + answer):
        raise ValueError("Chat template does not preserve the assistant response after its prompt.")
    start = len(prefix)
    end = start + len(plan) + len(separator)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if ids != tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False):
        raise ValueError("Chat template tokenization does not match offset tokenization.")
    if any(left < boundary < right for left, right in offsets for boundary in (start, end)):
        raise ValueError("A token crosses a plan boundary; cannot safely mask the loss.")
    indices = [
        i for i, (left, right) in enumerate(offsets)
        if right > left >= start and right <= end
    ]
    if not indices or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("Plan tokens could not be isolated as a contiguous span.")
    ids = ids[:indices[-1] + 1]
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * indices[0] + ids[indices[0]:],
    }


def tokenize_constrained_record(record, tokenizer, grammar: PlanGrammar, max_length: int):
    _, user, reference = record["messages"]
    messages = [{"role": "system", "content": SYSTEM}, user]
    prefix = tokenizer.apply_chat_template(
        planner_messages(messages), tokenize=True, add_generation_prompt=True,
    )
    plan = grammar.encode(label_plan(user["content"], reference["content"])) + [grammar.eos]
    if len(prefix) + len(plan) > max_length:
        raise ValueError("Constrained training prompt and plan exceed --max-seq-length.")
    return {
        "input_ids": prefix + plan,
        "attention_mask": [1] * (len(prefix) + len(plan)),
        "labels": [-100] * len(prefix) + plan,
    }


def normalize_prompt(prompt: str) -> str:
    return " ".join(re.findall(r"\w+", prompt.casefold()))


def train(args: argparse.Namespace) -> None:
    if args.rank < 1 or args.alpha < 1 or args.max_seq_length < 1:
        raise ValueError("Rank, alpha, and max sequence length must be positive.")
    if args.epochs <= 0 or args.learning_rate <= 0 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Epochs, learning rate, batch size, and accumulation steps must be positive.")
    output = Path(args.output_dir)
    coding = Path(args.coding_adapter)
    if not coding.is_dir():
        raise FileNotFoundError(f"Coding adapter directory not found: {coding}")
    if (coding.resolve().is_relative_to(output.resolve())
            or output.resolve().is_relative_to(coding.resolve())):
        raise ValueError("Output directory must be separate from the coding adapter.")
    reasoning_adapter = getattr(args, "init_reasoning_adapter", None)
    if reasoning_adapter:
        initial = Path(reasoning_adapter)
        if not initial.is_dir():
            raise FileNotFoundError(f"Initial reasoning adapter directory not found: {initial}")
        if (initial.resolve().is_relative_to(output.resolve())
                or output.resolve().is_relative_to(initial.resolve())):
            raise ValueError("Output directory must be separate from the initial reasoning adapter.")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    if not Path(args.data).is_file():
        raise FileNotFoundError(f"Training data not found: {args.data}")
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model_id)
    dataset = load_dataset("json", data_files=args.data, split="train")
    constrained = getattr(args, "constrained_plan", False)
    validate_data(dataset, tokenizer, args.max_seq_length, check_length=not constrained)
    plan_only = constrained or getattr(args, "plan_only_loss", False)
    data_collator = None
    if constrained:
        suite = json.loads(Path(__file__).with_name("threejs_benchmark.json").read_text(encoding="utf-8"))
        held_out = {normalize_prompt(task["prompt"]) for task in suite["tasks"]}
        total = len(dataset)
        dataset = dataset.filter(
            lambda record: normalize_prompt(record["messages"][1]["content"]) not in held_out,
        )
        if not len(dataset):
            raise ValueError("No constrained training records remain after excluding benchmark prompts.")
        print(f"Labeling {len(dataset)} training records; skipped {total - len(dataset)} benchmark matches.")
        grammar = PlanGrammar(tokenizer)
        dataset = dataset.map(
            lambda record: tokenize_constrained_record(record, tokenizer, grammar, args.max_seq_length),
            remove_columns=dataset.column_names,
        )
    elif plan_only:
        dataset = dataset.map(
            lambda record: tokenize_plan_record(record, tokenizer),
            remove_columns=dataset.column_names,
        )
    if plan_only:
        data_collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)
    model = load_stacked_model(args.coding_adapter, args.model_id, training=True,
                               reasoning_adapter=reasoning_adapter, rank=args.rank, alpha=args.alpha)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(output),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=True,
            max_seq_length=args.max_seq_length,
            logging_steps=1,
            save_strategy="epoch",
            optim="paged_adamw_8bit",
            bf16=compute_dtype() == torch.bfloat16,
            fp16=compute_dtype() == torch.float16,
            report_to="none",
            seed=args.seed,
            dataset_num_proc=1,
            dataset_kwargs={"skip_prepare_dataset": True} if plan_only else None,
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    print(f"Saved frozen coding adapter to {output} and reasoning adapter to {output / 'reasoning'}")


class StopAtCode(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        return torch.tensor(
            [is_code_started(self.tokenizer.decode(row[self.prompt_length:], skip_special_tokens=True))
             for row in input_ids],
            device=input_ids.device,
        )


@torch.inference_mode()
def complete_budgeted_chat(
    model, tokenizer, messages: list[dict[str, str]], *,
    thinking_budget: int, max_new_tokens: int, temperature: float = 0.0,
    reasoning_temperature: float | None = None, ascii_only: bool = False,
    constrained_plan: bool = False, repetition_penalty: float | None = None,
) -> str:
    if thinking_budget < 0:
        raise ValueError("--thinking-budget must be non-negative.")
    if constrained_plan and thinking_budget == 0:
        raise ValueError("--constrained-plan requires a positive --thinking-budget.")
    validate_reasoning_temperature(temperature, reasoning_temperature, 1)
    if reasoning_temperature is None:
        validate_reasoning_temperature(temperature, temperature, 1)
    separator = tokenizer.encode("\n\nHTML:\n", add_special_tokens=False)
    if not separator:
        raise ValueError("The tokenizer could not encode the HTML transition.")
    if thinking_budget + len(separator) >= max_new_tokens:
        raise ValueError(
            "--max-new-tokens must leave room for the thinking budget, HTML transition, "
            "and at least one answer token."
        )
    if model.active_adapters != ["default", "reasoning"]:
        raise ValueError("A stacked coding and reasoning model is required for a thinking budget.")
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    prompt_length = encoded["input_ids"].shape[-1]
    common = {"pad_token_id": tokenizer.eos_token_id, "num_beams": 1, "num_return_sequences": 1}
    if repetition_penalty is not None:
        common["repetition_penalty"] = repetition_penalty
    if ascii_only:
        common["suppress_tokens"] = non_ascii_token_ids(tokenizer)
    plan = encoded["input_ids"]
    spent = 0
    if thinking_budget:
        plan_temperature = temperature if reasoning_temperature is None else reasoning_temperature
        options = {}
        plan_inputs = encoded
        plan_prompt_length = prompt_length
        if constrained_plan:
            grammar = PlanGrammar(tokenizer)
            plan_inputs = tokenizer.apply_chat_template(
                planner_messages(messages), add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to(model.device)
            plan_prompt_length = plan_inputs["input_ids"].shape[-1]
            options = {
                "prefix_allowed_tokens_fn": lambda _, ids: grammar.prefix_allowed(plan_prompt_length, ids),
                "eos_token_id": grammar.eos,
                "forced_eos_token_id": None,
            }
        else:
            options = {"stopping_criteria": [StopAtCode(tokenizer, prompt_length)]}
        plan = model.generate(
            **plan_inputs, **common, **options, max_new_tokens=thinking_budget,
            do_sample=plan_temperature > 0,
            temperature=plan_temperature if plan_temperature > 0 else None,
        )
        spent = plan.shape[-1] - plan_prompt_length
        if spent and plan[0, -1].item() == tokenizer.eos_token_id:
            plan = plan[:, :-1]
        if constrained_plan:
            plan_tokens = plan[:, plan_prompt_length:]
            if grammar.allowed(plan_tokens[0].tolist()) != [grammar.eos]:
                LOGGER.warning("Constrained plan did not finish within its token budget; skipping the plan.")
                plan_tokens = plan_tokens[:, :0]
            plan = torch.cat((encoded["input_ids"], plan_tokens), dim=-1)
    text = tokenizer.decode(plan[0, prompt_length:], skip_special_tokens=True)
    if not is_code_started(text):
        plan = torch.cat((plan, plan.new_tensor([separator])), dim=-1)
        spent += len(separator)
    remaining = max_new_tokens - spent
    attention_mask = torch.cat((
        encoded["attention_mask"],
        encoded["attention_mask"].new_ones((1, plan.shape[-1] - prompt_length)),
    ), dim=-1)
    trainability = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    try:
        model.base_model.set_adapter("default")
        generated = model.generate(
            input_ids=plan, attention_mask=attention_mask, **common,
            max_new_tokens=remaining, do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
        )
    finally:
        model.base_model.set_adapter(["default", "reasoning"])
        for parameter, requires_grad in trainability:
            parameter.requires_grad_(requires_grad)
    return tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True).strip()


def chat(args: argparse.Namespace) -> None:
    validate_reasoning_temperature(args.temperature, args.reasoning_temperature, 1)
    if args.thinking_budget is not None:
        if args.thinking_budget < 0 or args.thinking_budget >= args.max_new_tokens:
            raise ValueError("--thinking-budget must be non-negative and less than --max-new-tokens.")
        if args.reasoning_temperature is None:
            validate_reasoning_temperature(args.temperature, args.temperature, 1)
    tokenizer = load_tokenizer(args.model_id)
    model = load_stacked_model(args.coding_adapter, args.model_id, training=False,
                               reasoning_adapter=args.reasoning_adapter)
    model.eval()
    messages = [
        {"role": "system", "content": append_system_instruction(args.system, args.supplemental_system)},
        {"role": "user", "content": args.prompt},
    ]
    if args.thinking_budget is None:
        result = complete_chat(model, tokenizer, messages, max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature,
                               reasoning_temperature=args.reasoning_temperature,
                               reasoning_prefix=resolve_response_prefix(args))
    else:
        result = complete_budgeted_chat(
            model, tokenizer, messages, thinking_budget=args.thinking_budget,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            reasoning_temperature=args.reasoning_temperature,
            constrained_plan=args.constrained_plan,
        )
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    training = subparsers.add_parser("train")
    training.add_argument("--coding-adapter", required=True)
    training.add_argument(
        "--init-reasoning-adapter",
        help="Continue this reasoning LoRA; its stored rank and alpha are used.",
    )
    training.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    training.add_argument("--data", help="Training JSONL (default depends on plan mode).")
    training.add_argument("--output-dir", required=True)
    training.add_argument("--epochs", type=float, default=1)
    training.add_argument("--max-steps", type=int, default=-1)
    training.add_argument("--learning-rate", type=float, default=5e-5)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--gradient-accumulation-steps", type=int, default=4)
    training.add_argument("--max-seq-length", type=int, default=4096)
    training.add_argument(
        "--plan-only-loss", action="store_true",
        help="Train only on the plan and HTML transition; exclude the HTML from training.",
    )
    training.add_argument("--rank", type=int, default=16)
    training.add_argument("--alpha", type=int, default=32)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument(
        "--constrained-plan", action="store_true",
        help="Weak-label plans from coding examples and train on the plan only.",
    )
    inference = subparsers.add_parser("chat")
    inference.add_argument("prompt")
    inference.add_argument("--coding-adapter", required=True)
    inference.add_argument("--reasoning-adapter", required=True)
    inference.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    inference.add_argument("--system", default=SYSTEM)
    inference.add_argument("--supplemental-system",
                           help="Append instructions to the default or overridden system prompt.")
    inference.add_argument("--max-new-tokens", type=int, default=2048)
    inference.add_argument("--thinking-budget", type=int, default=None,
                           help="Maximum plan tokens; switch to the coding adapter for the answer.")
    inference.add_argument("--reasoning-prefix", help="Start the assistant response with this exact text.")
    add_threejs_html_prefix_argument(inference)
    add_constrained_plan_argument(inference)
    inference.add_argument("--temperature", type=float, default=0.0)
    inference.add_argument("--reasoning-temperature", type=float, default=None,
                           help="Sampling temperature before the HTML section (default: --temperature).")
    args = parser.parse_args()
    if args.command == "train":
        if args.data is None:
            filename = "train-three.jsonl" if args.constrained_plan else "reasoning-three.jsonl"
            args.data = str(Path("data") / filename)
        train(args)
    else:
        validate_constrained_plan_argument(inference, args)
        validate_reasoning_prefix_arguments(inference, args)
        chat(args)


if __name__ == "__main__":
    main()
