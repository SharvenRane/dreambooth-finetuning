"""DreamBooth training losses.

DreamBooth fine tunes a diffusion model on a handful of images of one subject,
bound to a rare identifier token. Left alone, this overfits: the model forgets
how to draw the broader class and starts drawing the specific subject for every
prompt of that class. The fix is the prior preservation loss. Alongside the
instance images, the model is also shown its own samples of the generic class
(produced from a class prompt) and is asked to keep denoising those correctly.

The total objective is

    L = L_instance + lambda * L_prior

where each term is the usual epsilon prediction mean squared error between the
predicted noise and the true noise that was added during the forward process.
lambda (the prior preservation weight) trades subject fidelity against retention
of the class prior. The original paper uses lambda = 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _check_pair(pred: torch.Tensor, target: torch.Tensor, name: str) -> None:
    if pred.shape != target.shape:
        raise ValueError(
            f"{name}: pred shape {tuple(pred.shape)} != target shape {tuple(target.shape)}"
        )
    if pred.numel() == 0:
        raise ValueError(f"{name}: received an empty tensor")


def instance_loss(noise_pred: torch.Tensor, noise_target: torch.Tensor) -> torch.Tensor:
    """Mean squared error on the instance (subject) images.

    This is the term that teaches the model what the specific subject looks like.
    """
    _check_pair(noise_pred, noise_target, "instance_loss")
    return F.mse_loss(noise_pred, noise_target, reduction="mean")


def prior_preservation_loss(
    noise_pred: torch.Tensor, noise_target: torch.Tensor
) -> torch.Tensor:
    """Mean squared error on the generic class images.

    Computed exactly like the instance loss but on the class prior samples. It is
    a separate function so its role stays explicit and so it can be tested on its
    own.
    """
    _check_pair(noise_pred, noise_target, "prior_preservation_loss")
    return F.mse_loss(noise_pred, noise_target, reduction="mean")


@dataclass(frozen=True)
class DreamBoothLossOutput:
    """The three quantities that matter for a DreamBooth step."""

    total: torch.Tensor
    instance: torch.Tensor
    prior: torch.Tensor


def dreambooth_loss(
    instance_pred: torch.Tensor,
    instance_target: torch.Tensor,
    prior_pred: torch.Tensor,
    prior_target: torch.Tensor,
    prior_weight: float = 1.0,
) -> DreamBoothLossOutput:
    """Combine instance and prior preservation losses.

    Returns the total along with the two components so callers (and tests) can
    inspect the breakdown. The combination is

        total = instance + prior_weight * prior
    """
    if prior_weight < 0:
        raise ValueError("prior_weight must be non negative")

    inst = instance_loss(instance_pred, instance_target)
    prior = prior_preservation_loss(prior_pred, prior_target)
    total = inst + prior_weight * prior
    return DreamBoothLossOutput(total=total, instance=inst, prior=prior)
