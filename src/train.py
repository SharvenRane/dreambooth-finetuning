"""Wiring the pieces into a DreamBooth training step.

build_model assembles the text encoder, the UNet, and the noise scheduler.
train_step runs one optimization step: it noises both the instance and the class
latents, predicts the noise for each, computes the combined DreamBooth loss, and
backpropagates. The function returns the loss breakdown for that step so a caller
can watch the total fall over iterations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import DreamBoothBatch
from .losses import DreamBoothLossOutput, dreambooth_loss
from .scheduler import DDPMScheduler
from .text_encoder import TinyTextEncoder, TokenVocab
from .unet import TinyUNet


@dataclass
class TrainState:
    """Everything needed to run a step, kept together for convenience."""

    unet: TinyUNet
    text_encoder: TinyTextEncoder
    scheduler: DDPMScheduler
    optimizer: torch.optim.Optimizer


def build_model(
    vocab: TokenVocab | None = None,
    channels: int = 4,
    text_embed_dim: int = 16,
    base_channels: int = 16,
    num_train_timesteps: int = 100,
    lr: float = 1e-3,
    seed: int = 0,
) -> TrainState:
    """Construct a fresh, trainable DreamBooth setup."""
    if vocab is None:
        vocab = TokenVocab.default()

    torch.manual_seed(seed)

    text_encoder = TinyTextEncoder(vocab_size=vocab.size, embed_dim=text_embed_dim)
    unet = TinyUNet(
        in_channels=channels,
        base_channels=base_channels,
        text_embed_dim=text_embed_dim,
    )
    scheduler = DDPMScheduler(num_train_timesteps=num_train_timesteps)

    params = list(unet.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    return TrainState(
        unet=unet,
        text_encoder=text_encoder,
        scheduler=scheduler,
        optimizer=optimizer,
    )


def compute_losses(
    state: TrainState,
    batch: DreamBoothBatch,
    prior_weight: float = 1.0,
    generator: torch.Generator | None = None,
) -> DreamBoothLossOutput:
    """Forward pass: noise both streams and compute the combined loss.

    No optimizer step happens here, so this can be used to evaluate the loss
    before and after a training step on identical noise.
    """
    scheduler = state.scheduler

    def branch(latents: torch.Tensor, tokens: torch.Tensor):
        bsz = latents.shape[0]
        noise = torch.randn(latents.shape, generator=generator)
        timesteps = scheduler.sample_timesteps(bsz, generator=generator)
        noisy = scheduler.add_noise(latents, noise, timesteps)
        text_embed = state.text_encoder(tokens)
        pred = state.unet(noisy, timesteps, text_embed)
        return pred, noise

    inst_pred, inst_noise = branch(batch.instance_latents, batch.instance_tokens)
    cls_pred, cls_noise = branch(batch.class_latents, batch.class_tokens)

    return dreambooth_loss(
        instance_pred=inst_pred,
        instance_target=inst_noise,
        prior_pred=cls_pred,
        prior_target=cls_noise,
        prior_weight=prior_weight,
    )


def train_step(
    state: TrainState,
    batch: DreamBoothBatch,
    prior_weight: float = 1.0,
    generator: torch.Generator | None = None,
) -> DreamBoothLossOutput:
    """Run one optimization step and return that step's loss breakdown."""
    state.optimizer.zero_grad()
    out = compute_losses(state, batch, prior_weight=prior_weight, generator=generator)
    out.total.backward()
    state.optimizer.step()
    return out
