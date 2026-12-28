"""DINO/state/tactile-conditioned stochastic interpolant action controller.

Uses VLA-Touch's linear bridge, three UNets (v/s/b), gamma=sqrt(2)t(1-t),
epsilon=1-t, and its published vs sampler. MSE targets differ from the
upstream quadratic objectives by parameter-independent constants only.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .unet import DiffusionConditionalUnet1D


class TouchController(nn.Module):
    def __init__(self, config, stats):
        super().__init__()
        self.config = dict(config)
        self.horizon, self.action_dim = int(config["horizon"]), int(config["action_dim"])
        self.beta = float(config.get("beta_max", 0.03))
        widths = list(config.get("down_dims", [256, 512, 512]))
        if len(widths) < 2 or any(w <= 0 or w % 8 for w in widths):
            raise ValueError("UNet widths must be positive multiples of 8; use >=2 levels")
        if self.horizon <= 0 or self.horizon % (2 ** (len(widths) - 1)):
            raise ValueError("horizon must be divisible by UNet downsampling factor")
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("beta_max must be positive")
        hidden = int(config.get("hidden_dim", 256))
        obs_dim = config["state_dim"] + config["vision_dim"] + config["tactile_dim"]
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.nets = nn.ModuleDict(
            {
                name: DiffusionConditionalUnet1D(
                    self.action_dim,
                    hidden,
                    diffusion_step_embed_dim=int(config.get("time_dim", 256)),
                    down_dims=widths,
                )
                for name in ("v", "s", "b")
            }
        )
        for name in ("state", "tactile", "prior", "target"):
            for stat in ("mean", "std"):
                value = torch.as_tensor(stats[name][stat], dtype=torch.float32)
                if not torch.isfinite(value).all() or stat == "std" and (value <= 0).any():
                    raise ValueError(f"Invalid {name} {stat}")
                self.register_buffer(f"{name}_{stat}", value)

    def normalize(self, value, name):
        return (value - getattr(self, f"{name}_mean")) / getattr(self, f"{name}_std")

    def condition(self, batch):
        return self.encoder(
            torch.cat(
                (
                    batch["vision"],
                    self.normalize(batch["state"], "state"),
                    self.normalize(batch["tactile"], "tactile"),
                ),
                dim=-1,
            )
        )

    @torch.inference_mode()
    def sample(self, batch, steps=10, generator=None):
        if steps <= 0:
            raise ValueError("diffusion steps must be positive")
        cond = self.condition(batch)
        x = self.normalize(batch["prior"], "prior")
        if x.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("prior horizon/action dimension mismatch")
        dt = 1.0 / steps
        for step in range(1, steps + 1):
            time = torch.full((x.shape[0],), min(step / steps, 0.999), device=x.device)
            t = time[:, None, None]
            gamma, derivative, epsilon = math.sqrt(2) * t * (1 - t), math.sqrt(2) * (1 - 2 * t), 1 - t
            score = self.nets["s"](x, time, global_cond=cond) * (1 / (gamma + 1e-4)).clamp(max=200)
            velocity = self.nets["v"](x, time, global_cond=cond)
            drift = velocity - derivative * gamma * score * epsilon
            noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator) * self.beta
            # Retain the released VLA-Touch dt noise discretization for reproducibility.
            x = x + (drift + epsilon * score) * dt + dt * torch.sqrt(2 * epsilon) * noise
        return x * self.target_std + self.target_mean
