"""Training loops for the two task models."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from interp_scratch.model import Transformer, next_token_loss

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 3000
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    log_every: int = 250


def train(
    model: Transformer,
    sample: Callable[[int, torch.Generator], Tensor],
    cfg: TrainConfig,
    seed: int,
) -> list[dict[str, float]]:
    """Adam on next-token loss over freshly sampled batches; returns the loss log."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.98)
    )
    history: list[dict[str, float]] = []
    for step in range(1, cfg.steps + 1):
        model.train()
        x = sample(cfg.batch, gen)
        lr = cfg.lr * min(1.0, step / 100) * (1 - 0.9 * step / cfg.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        loss = next_token_loss(model(x), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            row = {"step": float(step), "loss": float(loss.item())}
            history.append(row)
            log.info("step %d %s", step, row)
    model.eval()
    return history
