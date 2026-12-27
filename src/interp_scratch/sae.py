"""Sparse autoencoders on residual-stream activations: ReLU with L1, and top-k.

ReLU + L1 follows Bricken et al. (2023); top-k follows Gao et al. (2024). Decoder
columns are kept at unit norm so the L1 penalty cannot be dodged by shrinking codes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class SAEConfig:
    d_in: int
    n_latents: int = 128
    kind: str = "relu"  # "relu" or "topk"
    l1: float = 3e-3
    k: int = 6
    lr: float = 2e-3
    steps: int = 4000
    batch: int = 512


class SAE(nn.Module):
    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        if cfg.kind not in ("relu", "topk"):
            raise ValueError(f"unknown SAE kind {cfg.kind}")
        self.cfg = cfg
        w = torch.randn(cfg.d_in, cfg.n_latents)
        w = w / w.norm(dim=0, keepdim=True)
        self.W_dec = nn.Parameter(w.T.clone())  # [latents, d_in]
        self.W_enc = nn.Parameter(w.clone())  # [d_in, latents]
        self.b_enc = nn.Parameter(torch.zeros(cfg.n_latents))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_in))

    def encode(self, x: Tensor) -> Tensor:
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        if self.cfg.kind == "relu":
            return F.relu(pre)
        top = pre.topk(self.cfg.k, dim=-1)
        out = torch.zeros_like(pre)
        return out.scatter(-1, top.indices, F.relu(top.values))

    def decode(self, z: Tensor) -> Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def normalise_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp(min=1e-8))


def train_sae(acts: Tensor, cfg: SAEConfig, seed: int) -> tuple[SAE, dict[str, float]]:
    """Fit on a matrix of activations [n, d_in]; returns the SAE and its fit statistics."""
    with torch.enable_grad():  # callers may be inside no_grad analysis code
        return _train_sae(acts.detach(), cfg, seed)


def _train_sae(acts: Tensor, cfg: SAEConfig, seed: int) -> tuple[SAE, dict[str, float]]:
    torch.manual_seed(seed)
    sae = SAE(cfg)
    with torch.no_grad():
        sae.b_dec.copy_(acts.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(seed)
    for step in range(cfg.steps):
        x = acts[torch.randint(0, acts.shape[0], (cfg.batch,), generator=gen)]
        recon, z = sae(x)
        loss = (recon - x).pow(2).sum(-1).mean()
        if cfg.kind == "relu":
            loss = loss + cfg.l1 * z.abs().sum(-1).mean() * acts.shape[1]
        for g in opt.param_groups:
            g["lr"] = cfg.lr * min(1.0, (step + 1) / 200)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalise_decoder()
    return sae, fit_stats(sae, acts)


L1_CANDIDATES = (3e-3, 1e-2, 3e-2, 1e-1)


def calibrate_l1(
    acts: Tensor, target_l0: float, seed: int, candidates: tuple[float, ...] = L1_CANDIDATES
) -> float:
    """Pick the L1 weight whose average number of active latents is closest to `target_l0`.

    This uses only the activations, never the topic labels, so the comparison with the
    labelled ground truth stays fair.
    """
    best, best_gap = candidates[0], float("inf")
    for l1 in candidates:
        _, stats = train_sae(acts, SAEConfig(d_in=acts.shape[1], l1=l1, steps=1500), seed)
        gap = abs(stats["l0"] - target_l0)
        if gap < best_gap:
            best, best_gap = l1, gap
    return best


@torch.no_grad()
def fit_stats(sae: SAE, acts: Tensor) -> dict[str, float]:
    recon, z = sae(acts)
    var = (acts - acts.mean(0)).pow(2).sum()
    fired = (z > 0).float()
    return {
        "variance_explained": float(1 - (recon - acts).pow(2).sum() / var),
        "l0": float(fired.sum(-1).mean()),
        "dead_fraction": float((fired.sum(0) == 0).float().mean()),
    }
