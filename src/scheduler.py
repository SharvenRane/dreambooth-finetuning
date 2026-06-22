"""A small DDPM noise scheduler.

This is a real, self contained implementation of the forward diffusion process
used to train denoising models. It holds the variance schedule and knows how to
add noise to a clean sample at a given timestep. The diffusion model we train in
this repo predicts the noise that was added, which is the standard epsilon
parameterization used by DreamBooth.
"""

from __future__ import annotations

import torch


class DDPMScheduler:
    """Linear beta schedule denoising diffusion scheduler.

    The forward process is

        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

    where alpha_bar_t is the cumulative product of (1 - beta) up to step t.
    """

    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: torch.device | str = "cpu",
    ) -> None:
        if num_train_timesteps < 1:
            raise ValueError("num_train_timesteps must be at least 1")
        if not (0.0 < beta_start < beta_end < 1.0):
            raise ValueError("require 0 < beta_start < beta_end < 1")

        self.num_train_timesteps = num_train_timesteps
        self.device = torch.device(device)

        betas = torch.linspace(
            beta_start, beta_end, num_train_timesteps, dtype=torch.float32
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas.to(self.device)
        self.alphas = alphas.to(self.device)
        self.alphas_cumprod = alphas_cumprod.to(self.device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(
            self.device
        )

    def sample_timesteps(self, batch_size: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw uniform random timesteps for a batch."""
        return torch.randint(
            0,
            self.num_train_timesteps,
            (batch_size,),
            generator=generator,
            device=self.device,
        )

    def add_noise(
        self,
        clean: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the forward diffusion process to a clean latent batch.

        clean and noise are shaped (B, C, H, W). timesteps is shaped (B,).
        """
        if clean.shape != noise.shape:
            raise ValueError("clean and noise must have the same shape")
        if timesteps.shape[0] != clean.shape[0]:
            raise ValueError("timesteps batch dimension must match clean")
        if timesteps.min() < 0 or timesteps.max() >= self.num_train_timesteps:
            raise ValueError("timesteps out of range")

        sqrt_acp = self.sqrt_alphas_cumprod[timesteps]
        sqrt_omacp = self.sqrt_one_minus_alphas_cumprod[timesteps]

        # broadcast scalars per sample across C, H, W
        while sqrt_acp.dim() < clean.dim():
            sqrt_acp = sqrt_acp.unsqueeze(-1)
            sqrt_omacp = sqrt_omacp.unsqueeze(-1)

        return sqrt_acp * clean + sqrt_omacp * noise
