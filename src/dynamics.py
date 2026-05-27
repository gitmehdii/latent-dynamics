"""
Latent Dynamics Models.

Once a VAE has learned a compact latent space, these models learn
to predict how the latent state evolves over time.

Two architectures provided:
  - LSTMDynamics      : classic recurrent model (simple & fast)
  - TransformerDynamics: attention-based model (better for long sequences)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ─── LSTM Dynamics ────────────────────────────────────────────────────────────

class LSTMDynamics(nn.Module):
    """
    LSTM-based dynamics model: predicts z_{t+1} given z_{t}, ..., z_{1}.

    The model operates entirely in latent space — no raw images after training
    the VAE. This makes rollouts fast and memory-efficient.

    Architecture:
        z_t → Linear projection → LSTM → Linear head → (mean, log_var) of z_{t+1}
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head_mean    = nn.Linear(hidden_dim, latent_dim)
        self.head_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        z_seq: torch.Tensor,             # (B, T, latent_dim)
        hidden: Optional[Tuple] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """
        Forward pass on a sequence.
        Returns predicted (mean, log_var) for each next step: (B, T, latent_dim).
        """
        x = self.input_proj(z_seq)          # (B, T, hidden_dim)
        out, hidden = self.lstm(x, hidden)  # (B, T, hidden_dim)
        mean    = self.head_mean(out)
        log_var = self.head_log_var(out)
        return mean, log_var, hidden

    def predict_next(
        self,
        z: torch.Tensor,           # (B, latent_dim)  single step
        hidden: Optional[Tuple] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """Predict one step ahead. Useful for autoregressive rollouts."""
        mean, log_var, hidden = self.forward(z.unsqueeze(1), hidden)
        return mean.squeeze(1), log_var.squeeze(1), hidden

    def rollout(
        self,
        z_start: torch.Tensor,   # (B, latent_dim) — initial latent
        steps: int,
        sample: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressively generate `steps` future latent states.
        If sample=True, draws from the predicted Gaussian (stochastic rollout).
        If sample=False, uses the mean (deterministic rollout).
        Returns (B, steps, latent_dim).
        """
        z = z_start
        hidden = None
        rollout = []
        for _ in range(steps):
            mean, log_var, hidden = self.predict_next(z, hidden)
            if sample:
                std = torch.exp(0.5 * log_var)
                z   = mean + torch.randn_like(std) * std
            else:
                z = mean
            rollout.append(z)
        return torch.stack(rollout, dim=1)


# ─── Transformer Dynamics ─────────────────────────────────────────────────────

class TransformerDynamics(nn.Module):
    """
    Transformer-based dynamics model for latent sequence prediction.

    Uses causal (masked) self-attention so the model at position t
    only attends to positions 0..t (no future leakage).

    Better than LSTM for capturing long-range dependencies in the latent space.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model

        self.input_proj = nn.Linear(latent_dim, d_model)
        self.pos_embed  = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        self.head_mean    = nn.Linear(d_model, latent_dim)
        self.head_log_var = nn.Linear(d_model, latent_dim)

    @staticmethod
    def _causal_mask(seq_len: int, device) -> torch.Tensor:
        """Upper-triangular mask: position t cannot attend to t+1, t+2, ..."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.bool()

    def forward(self, z_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        z_seq: (B, T, latent_dim)
        Returns (mean, log_var): (B, T, latent_dim) — predicted distribution for next step.
        """
        B, T, _ = z_seq.shape
        pos = torch.arange(T, device=z_seq.device).unsqueeze(0)  # (1, T)

        x = self.input_proj(z_seq) + self.pos_embed(pos)         # (B, T, d_model)
        mask = self._causal_mask(T, z_seq.device)
        out  = self.transformer(x, mask=mask)                    # (B, T, d_model)

        return self.head_mean(out), self.head_log_var(out)

    def rollout(
        self,
        z_context: torch.Tensor,  # (B, T_ctx, latent_dim) — context window
        steps: int,
        sample: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive rollout: append predicted z one step at a time.
        Returns (B, steps, latent_dim).
        """
        seq = z_context
        generated = []
        for _ in range(steps):
            mean, log_var = self.forward(seq)
            next_mean    = mean[:, -1, :]      # prediction for the very last position
            next_log_var = log_var[:, -1, :]
            if sample:
                std  = torch.exp(0.5 * next_log_var)
                z_next = next_mean + torch.randn_like(std) * std
            else:
                z_next = next_mean
            generated.append(z_next)
            seq = torch.cat([seq, z_next.unsqueeze(1)], dim=1)
        return torch.stack(generated, dim=1)


# ─── Dynamics Loss ────────────────────────────────────────────────────────────

def dynamics_loss(
    pred_mean: torch.Tensor,
    pred_log_var: torch.Tensor,
    target_z: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Negative log-likelihood of target_z under predicted Gaussian.

    NLL = 0.5 * [log(2π) + log_var + (z - mean)² / var]

    This is equivalent to maximizing the likelihood of the true next latent
    under the predicted distribution.
    """
    var = torch.exp(pred_log_var) + 1e-6
    nll = 0.5 * (torch.log(2 * torch.tensor(torch.pi)) + pred_log_var + (target_z - pred_mean) ** 2 / var)
    return nll.mean(), F.mse_loss(pred_mean, target_z)
