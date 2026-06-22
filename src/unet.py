"""A small conditional UNet that predicts the added noise.

This is a genuine convolutional denoiser in the epsilon prediction style. It
takes a noisy latent, a timestep, and a text conditioning vector, and outputs a
prediction of the noise that was added. The timestep is turned into a sinusoidal
embedding and the text vector is projected; both are injected as per channel
biases at the bottleneck. The structure is deliberately tiny so tests run fast on
a CPU, but every piece is real and trainable.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard transformer style sinusoidal timestep embedding.

    timesteps is (B,) long or float. Returns (B, dim).
    """
    if dim % 2 != 0:
        raise ValueError("embedding dim must be even")
    device = timesteps.device
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (B, dim)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class TinyUNet(nn.Module):
    """Tiny conditional denoiser, epsilon parameterization.

    Channels stay small. Spatial size is preserved (no down or up sampling) so
    the module works on the tiny latents used in tests without shape headaches,
    while still mixing time and text conditioning into the features.
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 16,
        time_embed_dim: int = 32,
        text_embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.time_embed_dim = time_embed_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, base_channels),
            nn.SiLU(),
            nn.Linear(base_channels, base_channels),
        )
        self.text_mlp = nn.Sequential(
            nn.Linear(text_embed_dim, base_channels),
            nn.SiLU(),
            nn.Linear(base_channels, base_channels),
        )

        self.in_conv = ConvBlock(in_channels, base_channels)
        self.mid_conv = ConvBlock(base_channels, base_channels)
        self.out_conv = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(
        self,
        noisy: torch.Tensor,
        timesteps: torch.Tensor,
        text_embed: torch.Tensor,
    ) -> torch.Tensor:
        """noisy is (B, C, H, W), timesteps (B,), text_embed (B, text_dim).

        Returns predicted noise shaped like noisy.
        """
        if noisy.dim() != 4:
            raise ValueError("noisy must be 4d (B, C, H, W)")
        if noisy.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} channels, got {noisy.shape[1]}"
            )

        t_emb = sinusoidal_embedding(timesteps, self.time_embed_dim)
        t_bias = self.time_mlp(t_emb)  # (B, base)
        txt_bias = self.text_mlp(text_embed)  # (B, base)
        cond = (t_bias + txt_bias).unsqueeze(-1).unsqueeze(-1)  # (B, base, 1, 1)

        h = self.in_conv(noisy)
        h = h + cond  # inject conditioning as per channel bias
        h = self.mid_conv(h)
        return self.out_conv(h)
