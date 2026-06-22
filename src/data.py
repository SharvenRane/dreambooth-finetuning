"""Tiny synthetic data for DreamBooth fine tuning.

Real DreamBooth uses a few photos of one subject plus a set of class images the
model generates of the broader class. Here we fabricate both as small random
latents so everything runs offline and fast. A latent is just a small tensor in
the shape the UNet expects, which is what a frozen autoencoder would hand the
diffusion model in a full pipeline.

We give the instance latents and the class latents distinct, fixed signatures
(different constant offsets plus noise) so the data is structured rather than
pure noise. That structure is enough for a training step to actually lower the
loss, which the tests check.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .text_encoder import TokenVocab


@dataclass
class DreamBoothBatch:
    """One paired batch: instance images with their prompt, plus class images."""

    instance_latents: torch.Tensor  # (B, C, H, W)
    instance_tokens: torch.Tensor  # (B, L)
    class_latents: torch.Tensor  # (B, C, H, W)
    class_tokens: torch.Tensor  # (B, L)


def make_synthetic_subject_data(
    vocab: TokenVocab | None = None,
    batch_size: int = 4,
    channels: int = 4,
    height: int = 8,
    width: int = 8,
    instance_prompt: str = "a photo of sks dog",
    class_prompt: str = "a photo of dog",
    seed: int = 0,
) -> DreamBoothBatch:
    """Build one synthetic paired batch.

    The instance latents carry a positive constant offset and the class latents a
    negative one, on top of small Gaussian noise, so the two populations are
    distinguishable. The prompts follow the DreamBooth convention: the instance
    prompt contains the rare identifier (sks) while the class prompt does not.
    """
    if vocab is None:
        vocab = TokenVocab.default()

    g = torch.Generator().manual_seed(seed)

    shape = (batch_size, channels, height, width)
    instance_latents = 0.5 + 0.1 * torch.randn(shape, generator=g)
    class_latents = -0.5 + 0.1 * torch.randn(shape, generator=g)

    instance_tokens = vocab.encode_batch([instance_prompt] * batch_size)
    class_tokens = vocab.encode_batch([class_prompt] * batch_size)

    return DreamBoothBatch(
        instance_latents=instance_latents,
        instance_tokens=instance_tokens,
        class_latents=class_latents,
        class_tokens=class_tokens,
    )
