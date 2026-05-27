"""
Variational Autoencoder for learning a compact latent space from image frames.

The encoder maps observations to a Gaussian distribution in latent space.
The decoder reconstructs observations from latent samples.

This VAE is the perception module — the dynamics model (LSTM/Transformer)
operates entirely in this learned latent space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class VAEEncoder(nn.Module):
    """
    CNN encoder mapping an image (C, H, W) to a Gaussian in latent space.
    Returns (mean, log_var) — latent sample via reparameterization.
    """

    def __init__(self, in_channels: int = 1, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32,  4, stride=2, padding=1),  # 64→32
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64,  4, stride=2, padding=1),           # 32→16
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),           # 16→8
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),          # 8→4
            nn.LeakyReLU(0.2),
            nn.Flatten(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 64, 64)
            cnn_out = self.conv(dummy).shape[-1]

        self.fc_mean    = nn.Linear(cnn_out, latent_dim)
        self.fc_log_var = nn.Linear(cnn_out, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        return self.fc_mean(h), self.fc_log_var(h)

    def sample(self, mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mean + eps * std."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std


class VAEDecoder(nn.Module):
    """
    CNN decoder: latent vector → reconstructed image.
    Mirror of the encoder architecture.
    """

    def __init__(self, latent_dim: int = 64, out_channels: int = 1):
        super().__init__()
        self.proj = nn.Linear(latent_dim, 256 * 4 * 4)

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 4→8
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64,  4, stride=2, padding=1),  # 8→16
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64,  32,  4, stride=2, padding=1),  # 16→32
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32,  out_channels, 4, stride=2, padding=1),  # 32→64
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.proj(z).view(-1, 256, 4, 4)
        return self.deconv(x)


class VAE(nn.Module):
    """Full VAE: encode → sample → decode."""

    def __init__(self, in_channels: int = 1, latent_dim: int = 64):
        super().__init__()
        self.encoder = VAEEncoder(in_channels, latent_dim)
        self.decoder = VAEDecoder(latent_dim, in_channels)

    def forward(self, x: torch.Tensor):
        mean, log_var = self.encoder(x)
        z = self.encoder.sample(mean, log_var)
        recon = self.decoder(z)
        return recon, mean, log_var, z

    def vae_loss(
        self,
        recon: torch.Tensor,
        x: torch.Tensor,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ELBO loss = Reconstruction + β * KL

        KL(N(mean, var) ∥ N(0,1)) = -0.5 * Σ(1 + log_var - mean² - exp(log_var))
        """
        recon_loss = F.mse_loss(recon, x, reduction="mean")
        kl_loss    = -0.5 * torch.mean(1 + log_var - mean.pow(2) - log_var.exp())
        total      = recon_loss + beta * kl_loss
        return total, recon_loss, kl_loss
