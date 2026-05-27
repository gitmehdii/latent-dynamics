"""
Two-phase training pipeline for Latent Dynamics.

Phase 1 — Train the VAE to learn a compact latent space from image sequences.
Phase 2 — Freeze the VAE encoder, train the dynamics model on latent sequences.

Usage:
    python src/train.py --dataset moving_mnist --model transformer --epochs 50
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from vae import VAE
from dynamics import LSTMDynamics, TransformerDynamics, dynamics_loss


# ─── Synthetic Dataset (Moving MNIST-style) ───────────────────────────────────

class BouncingBallDataset(Dataset):
    """
    Generates synthetic sequences of a bouncing ball on a 64x64 canvas.
    Simple, fast, and perfectly suited for testing latent dynamics.
    """

    def __init__(self, num_sequences: int = 2000, seq_len: int = 20, size: int = 64):
        self.data = self._generate(num_sequences, seq_len, size)

    def _generate(self, N, T, S):
        seqs = []
        for _ in range(N):
            x, y = np.random.uniform(5, S - 5, 2)
            vx, vy = np.random.uniform(-3, 3, 2)
            seq = []
            for _ in range(T):
                frame = np.zeros((S, S), dtype=np.float32)
                xi, yi = int(x), int(y)
                r = 4
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if dx ** 2 + dy ** 2 <= r ** 2:
                            nx, ny = xi + dx, yi + dy
                            if 0 <= nx < S and 0 <= ny < S:
                                frame[nx, ny] = 1.0
                seq.append(frame)
                x += vx; y += vy
                if x < 5 or x > S - 5: vx *= -1
                if y < 5 or y > S - 5: vy *= -1
            seqs.append(np.stack(seq))  # (T, S, S)
        return np.array(seqs)           # (N, T, S, S)

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.data[idx]).unsqueeze(1)  # (T, 1, 64, 64)
        return seq


# ─── Phase 1: Train VAE ───────────────────────────────────────────────────────

def train_vae(args, device):
    print("\n=== Phase 1: Training VAE ===")
    dataset    = BouncingBallDataset(num_sequences=args.num_sequences, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    vae = VAE(in_channels=1, latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=1e-3)

    for epoch in range(1, args.vae_epochs + 1):
        total_loss = recon_loss_sum = kl_loss_sum = 0
        for seqs in dataloader:
            seqs = seqs.to(device)           # (B, T, 1, 64, 64)
            B, T, C, H, W = seqs.shape
            frames = seqs.view(B * T, C, H, W)

            recon, mean, log_var, _ = vae(frames)
            loss, recon_l, kl_l = vae.vae_loss(recon, frames, mean, log_var, beta=args.beta)

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); recon_loss_sum += recon_l.item(); kl_loss_sum += kl_l.item()

        if epoch % 5 == 0:
            n = len(dataloader)
            print(f"  VAE Epoch {epoch:3d}/{args.vae_epochs} | "
                  f"total={total_loss/n:.4f} | recon={recon_loss_sum/n:.4f} | kl={kl_loss_sum/n:.4f}")

    return vae


# ─── Phase 2: Train Dynamics ──────────────────────────────────────────────────

def train_dynamics(args, vae, device):
    print(f"\n=== Phase 2: Training {args.model.upper()} Dynamics ===")
    dataset    = BouncingBallDataset(num_sequences=args.num_sequences, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    if args.model == "lstm":
        dynamics = LSTMDynamics(latent_dim=args.latent_dim, hidden_dim=256, num_layers=2).to(device)
    else:
        dynamics = TransformerDynamics(latent_dim=args.latent_dim, d_model=256, nhead=8, num_layers=4).to(device)

    optimizer = optim.Adam(dynamics.parameters(), lr=3e-4)
    vae.eval()

    for epoch in range(1, args.dyn_epochs + 1):
        total_nll = total_mse = 0
        for seqs in dataloader:
            seqs = seqs.to(device)
            B, T, C, H, W = seqs.shape

            # Encode all frames to latent space (no grad through VAE)
            with torch.no_grad():
                frames = seqs.view(B * T, C, H, W)
                mean, log_var = vae.encoder(frames)
                z_all = vae.encoder.sample(mean, log_var).view(B, T, -1)

            # Predict z_{t+1} from z_{1..t}
            z_input  = z_all[:, :-1, :]   # (B, T-1, latent_dim) — input
            z_target = z_all[:, 1:,  :]   # (B, T-1, latent_dim) — target (next step)

            if args.model == "lstm":
                pred_mean, pred_log_var, _ = dynamics(z_input)
            else:
                pred_mean, pred_log_var = dynamics(z_input)

            nll, mse = dynamics_loss(pred_mean, pred_log_var, z_target)

            optimizer.zero_grad(); nll.backward(); optimizer.step()
            total_nll += nll.item(); total_mse += mse.item()

        if epoch % 5 == 0:
            n = len(dataloader)
            print(f"  Dyn Epoch {epoch:3d}/{args.dyn_epochs} | nll={total_nll/n:.4f} | mse={total_mse/n:.4f}")

    return dynamics


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    save_dir = Path("experiments"); save_dir.mkdir(exist_ok=True)

    vae      = train_vae(args, device)
    dynamics = train_dynamics(args, vae, device)

    torch.save({"vae": vae.state_dict(), "dynamics": dynamics.state_dict()},
               save_dir / "latent_dynamics.pt")
    print(f"\nCheckpoint saved → {save_dir / 'latent_dynamics.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",         default="transformer", choices=["lstm", "transformer"])
    parser.add_argument("--latent-dim",    type=int,   default=64)
    parser.add_argument("--vae-epochs",    type=int,   default=30)
    parser.add_argument("--dyn-epochs",    type=int,   default=30)
    parser.add_argument("--batch-size",    type=int,   default=32)
    parser.add_argument("--seq-len",       type=int,   default=20)
    parser.add_argument("--num-sequences", type=int,   default=2000)
    parser.add_argument("--beta",          type=float, default=1.0)
    main(parser.parse_args())
