"""Linear probes and the AUROC used to score every feature-finding method."""

from __future__ import annotations

import torch
from torch import Tensor


def auroc(scores: Tensor, labels: Tensor) -> float:
    """Area under the ROC curve via the rank statistic; ties get average ranks."""
    labels = labels.bool()
    n_pos = int(labels.sum())
    n_neg = labels.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = torch.empty_like(scores, dtype=torch.float)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float)
    sorted_scores = scores[order]
    # Average the ranks of tied scores.
    unique, inverse, counts = torch.unique_consecutive(
        sorted_scores, return_inverse=True, return_counts=True
    )
    if unique.numel() < scores.numel():
        cum = counts.cumsum(0).float()
        avg = cum - (counts.float() - 1) / 2
        ranks[order] = avg[inverse]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_unit_auroc(units: Tensor, labels: Tensor) -> tuple[float, int]:
    """Best AUROC over the columns of `units` (each read with either sign) and its index."""
    best, idx = 0.5, -1
    for j in range(units.shape[1]):
        a = auroc(units[:, j], labels)
        a = max(a, 1 - a)
        if a > best:
            best, idx = a, j
    return best, idx


def fit_probe(
    x: Tensor, y: Tensor, steps: int = 300, l2: float = 1e-3, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """Logistic regression by full-batch L-BFGS on standardised inputs."""
    torch.manual_seed(seed)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    yf = y.float()

    def closure() -> Tensor:
        opt.zero_grad()
        logits = xs @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yf)
        loss = bce + l2 * w.pow(2).sum()
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    opt.step(closure)  # type: ignore[no-untyped-call]
    w_raw = (w / sd).detach()
    b_raw = (b - (mu / sd * w).sum()).detach()
    return w_raw, b_raw
