import math

import torch
from trl import SFTTrainer


def validate_sft_kl_coefficient(coefficient: float) -> None:
	if not math.isfinite(coefficient) or coefficient < 0:
		raise ValueError("--sft-kl-coef must be a finite, non-negative number.")


def causal_kl_divergence(
	policy_logits: torch.Tensor,
	reference_logits: torch.Tensor,
	labels: torch.Tensor,
	*,
	chunk_size: int = 32,
) -> torch.Tensor:
	if chunk_size <= 0:
		raise ValueError("chunk_size must be greater than zero.")
	if policy_logits.shape != reference_logits.shape:
		raise ValueError("Policy and reference logits must have matching shapes.")
	if policy_logits.shape[:2] != labels.shape:
		raise ValueError("Logits and labels must have matching batch and sequence dimensions.")

	policy_logits = policy_logits[:, :-1]
	reference_logits = reference_logits[:, :-1]
	target_mask = labels[:, 1:] != -100
	token_count = target_mask.sum().clamp_min(1)
	kl_sum = policy_logits.new_zeros((), dtype=torch.float32)

	for start in range(0, policy_logits.shape[1], chunk_size):
		end = start + chunk_size
		policy_log_probs = policy_logits[:, start:end].float().log_softmax(dim=-1)
		with torch.no_grad():
			reference_log_probs = (
				reference_logits[:, start:end].float().log_softmax(dim=-1)
			)
		per_token_kl = (
			policy_log_probs.exp() * (policy_log_probs - reference_log_probs)
		).sum(dim=-1)
		kl_sum = kl_sum + (
			per_token_kl * target_mask[:, start:end]
		).sum()

	return kl_sum / token_count


class KLSFTTrainer(SFTTrainer):
	def __init__(
		self,
		*args,
		kl_coefficient: float,
		reference_adapter_name: str | None = None,
		**kwargs,
	) -> None:
		validate_sft_kl_coefficient(kl_coefficient)
		if kl_coefficient == 0:
			raise ValueError("KLSFTTrainer requires a positive KL coefficient.")
		self.kl_coefficient = kl_coefficient
		self.reference_adapter_name = reference_adapter_name
		super().__init__(*args, **kwargs)

	def compute_loss(
		self,
		model,
		inputs,
		return_outputs: bool = False,
		num_items_in_batch=None,
	):
		labels = inputs.get("labels")
		if labels is None:
			raise ValueError("SFT batches must include labels to compute KL regularization.")
		reference_inputs = {key: value for key, value in inputs.items() if key != "labels"}
		loss, outputs = super().compute_loss(
			model,
			inputs,
			return_outputs=True,
			num_items_in_batch=num_items_in_batch,
		)

		reference_model = self.model
		was_training = reference_model.training
		previous_adapter = None
		try:
			reference_model.eval()
			if self.reference_adapter_name is not None:
				previous_adapter = reference_model.active_adapter
				reference_model.set_adapter(self.reference_adapter_name)
				with torch.no_grad():
					reference_outputs = model(**reference_inputs)
			else:
				with reference_model.disable_adapter(), torch.no_grad():
					reference_outputs = model(**reference_inputs)
		finally:
			if previous_adapter is not None:
				reference_model.set_adapter(previous_adapter)
			reference_model.train(was_training)

		kl_loss = causal_kl_divergence(
			outputs.logits,
			reference_outputs.logits,
			labels,
		)
		loss = loss + self.kl_coefficient * kl_loss
		return (loss, outputs) if return_outputs else loss
