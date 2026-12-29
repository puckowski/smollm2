from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from trl import SFTTrainer

from smollm2_lora import train, verified_sft
from smollm2_lora.sft_kl import (
	KLSFTTrainer,
	causal_kl_divergence,
	validate_sft_kl_coefficient,
)


@pytest.mark.parametrize(
	"module, arguments, expected",
	[
		(train, [], 0.0),
		(train, ["--sft-kl-coef", "0.25"], 0.25),
		(verified_sft, [], 0.0),
		(verified_sft, ["--sft-kl-coef", "0.25"], 0.25),
	],
)
def test_sft_cli_kl_coefficient(monkeypatch, module, arguments, expected) -> None:
	monkeypatch.setattr("sys.argv", [module.__name__, *arguments])

	assert module.parse_args().sft_kl_coef == expected


def test_train_cli_rejects_sft_kl_for_dpo(monkeypatch) -> None:
	monkeypatch.setattr(
		"sys.argv",
		["train", "--dpo", "--sft-kl-coef", "0.25"],
	)

	with pytest.raises(SystemExit):
		train.parse_args()


@pytest.mark.parametrize("coefficient", [-0.1, float("nan"), float("inf")])
def test_sft_kl_coefficient_must_be_finite_and_non_negative(coefficient: float) -> None:
	with pytest.raises(ValueError, match="finite, non-negative"):
		validate_sft_kl_coefficient(coefficient)


def test_causal_kl_is_zero_for_identical_logits() -> None:
	logits = torch.randn(2, 4, 5)
	labels = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])

	loss = causal_kl_divergence(logits, logits.clone(), labels)

	assert loss.item() == pytest.approx(0.0, abs=1e-7)


def test_causal_kl_ignores_masked_targets_and_backpropagates() -> None:
	policy_logits = torch.tensor(
		[[[0.0, 1.0, 2.0], [1.0, 0.0, -1.0], [0.0, 0.0, 0.0]]],
		requires_grad=True,
	)
	reference_logits = torch.zeros_like(policy_logits)
	labels = torch.tensor([[1, -100, 2]])

	loss = causal_kl_divergence(
		policy_logits,
		reference_logits,
		labels,
		chunk_size=1,
	)
	loss.backward()

	assert loss.item() > 0
	assert torch.equal(policy_logits.grad[:, 0], torch.zeros_like(policy_logits.grad[:, 0]))
	assert torch.count_nonzero(policy_logits.grad[:, 1]) > 0


def test_kl_trainer_adds_penalty_using_adapter_disabled_reference(monkeypatch) -> None:
	policy_logits = torch.tensor(
		[[[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]],
		requires_grad=True,
	)
	reference_logits = torch.zeros_like(policy_logits)

	class TinyModel:
		training = True

		def __init__(self) -> None:
			self.adapter_enabled = True

		def __call__(self, **inputs):
			assert inputs["input_ids"].shape == (1, 3)
			logits = policy_logits if self.adapter_enabled else reference_logits
			return SimpleNamespace(logits=logits)

		def eval(self):
			self.training = False

		def train(self, mode: bool = True):
			self.training = mode

		@contextmanager
		def disable_adapter(self):
			self.adapter_enabled = False
			try:
				yield
			finally:
				self.adapter_enabled = True

	model = TinyModel()
	trainer = object.__new__(KLSFTTrainer)
	trainer.kl_coefficient = 0.5
	trainer.reference_adapter_name = None
	trainer.model = model

	def base_compute_loss(
		self,
		model,
		inputs,
		return_outputs=False,
		num_items_in_batch=None,
	):
		assert self is trainer
		assert return_outputs is True
		assert num_items_in_batch is None
		outputs = model(**inputs)
		return outputs.logits.square().mean(), outputs

	monkeypatch.setattr(SFTTrainer, "compute_loss", base_compute_loss)
	labels = torch.tensor([[0, 1, 0]])
	inputs = {"input_ids": torch.ones((1, 3), dtype=torch.long), "labels": labels}

	loss, outputs = trainer.compute_loss(model, inputs, return_outputs=True)
	expected = policy_logits.square().mean() + 0.5 * causal_kl_divergence(
		policy_logits,
		reference_logits,
		labels,
	)

	assert loss.item() == pytest.approx(expected.item())
	assert outputs.logits is policy_logits
	assert model.training is True
	assert model.adapter_enabled is True
