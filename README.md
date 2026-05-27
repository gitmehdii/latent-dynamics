# 🔮 Latent Dynamics

> Learning to **predict the future in latent space** — a two-phase pipeline combining a VAE for perception and an LSTM/Transformer for temporal dynamics.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

</div>

---

## 💡 Core Idea

Predicting the future directly in pixel space is extremely hard — images are high-dimensional and most of the information (background, texture) is irrelevant for dynamics.

**The key insight:** learn a compact latent representation first, then model dynamics *there*.

```
Raw frames  →  VAE Encoder  →  z_t (compact latent)  →  Dynamics model  →  ẑ_{t+1}
                                                                               │
                                                              VAE Decoder  ←──┘
                                                                    │
                                                          Predicted frame
```

This is exactly the architecture used in DreamerV1, Ha & Schmidhuber's World Models, and recent video prediction models.

---

## 🏗️ Architecture

### Phase 1 — Variational Autoencoder (perception)

The VAE learns a **bottleneck representation** of each frame.

```
Image (1×64×64)
      │
   ┌──▼──┐
   │ CNN │  4 strided conv layers
   └──┬──┘
      │
   ┌──▼────────────────┐
   │  μ(z)  log σ²(z)  │   latent Gaussian parameters
   └──┬────────────────┘
      │  reparameterization: z = μ + ε·σ
   ┌──▼──┐
   │ CNN │  4 transposed conv layers
   └──┬──┘
      │
Reconstructed image
```

**ELBO loss:**
```
L_VAE = E[||x - x̂||²]  +  β · KL(N(μ,σ²) ∥ N(0,1))
         reconstruction      regularization (pushes latent to be smooth)
```

### Phase 2 — Dynamics Model (temporal prediction)

Two architectures are available:

| Model | Strengths | When to use |
|---|---|---|
| **LSTM** | Fast, low memory, good for short sequences | Sequences < 50 steps |
| **Transformer** | Long-range dependencies, parallelizable | Sequences > 50 steps, complex patterns |

Both predict the **distribution** of the next latent state (not just the mean):
```
z_t, z_{t-1}, ..., z_1  →  dynamics model  →  (μ_{t+1}, σ²_{t+1})
```

Training with **negative log-likelihood** encourages well-calibrated uncertainty:
```
L_dyn = -log p(z_{t+1} | μ_{t+1}, σ²_{t+1})
       = 0.5 · [log σ² + (z_{t+1} - μ_{t+1})² / σ²]
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/gitmehdii/latent-dynamics
cd latent-dynamics
pip install -r requirements.txt

# Train with Transformer dynamics (recommended)
python src/train.py --model transformer --latent-dim 64 --vae-epochs 30 --dyn-epochs 30

# Train with LSTM dynamics (faster)
python src/train.py --model lstm --latent-dim 32 --vae-epochs 20 --dyn-epochs 20
```

**Expected output:**
```
=== Phase 1: Training VAE ===
  VAE Epoch   5/30 | total=0.3241 | recon=0.2910 | kl=0.0331
  VAE Epoch  10/30 | total=0.1823 | recon=0.1590 | kl=0.0233
  ...

=== Phase 2: Training TRANSFORMER Dynamics ===
  Dyn Epoch   5/30 | nll=42.3120 | mse=0.0891
  Dyn Epoch  10/30 | nll=31.4520 | mse=0.0512
  ...

Checkpoint saved → experiments/latent_dynamics.pt
```

---

## 📂 Project Structure

```
latent-dynamics/
├── src/
│   ├── vae.py         # VAE encoder/decoder + ELBO loss
│   ├── dynamics.py    # LSTM + Transformer dynamics models
│   └── train.py       # Two-phase training pipeline + synthetic dataset
├── notebooks/         # Visualization notebooks (latent space, rollouts)
├── experiments/       # Saved checkpoints
├── requirements.txt
└── README.md
```

---

## 🔬 What the Model Learns

- **VAE latent space**: a smooth, structured manifold where nearby points correspond to visually similar frames
- **Dynamics model**: given the last `T` latent states, predict where the system will be at `t+1`
- **Generative rollout**: starting from one real frame, generate arbitrary-length video predictions entirely in latent space, then decode only the frames you want

---

## 📚 References

- Ha & Schmidhuber **"World Models"** (2018) — [arxiv:1803.10122](https://arxiv.org/abs/1803.10122) — original latent dynamics idea
- Kingma & Welling **"Auto-Encoding Variational Bayes"** (2013) — [arxiv:1312.6114](https://arxiv.org/abs/1312.6114) — VAE foundations
- Higgins et al. **"β-VAE"** (2017) — [openreview](https://openreview.net/forum?id=Sy2fchgwl) — disentangled latent spaces

---

## 👤 Author

**Mehdi AZOUZ** — [@gitmehdii](https://github.com/gitmehdii) — 4th year student @ EPITA
