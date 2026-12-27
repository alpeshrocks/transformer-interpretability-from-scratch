from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from interp_scratch import report
from interp_scratch.probe import auroc, best_unit_auroc, fit_probe
from interp_scratch.sae import SAE, SAEConfig, train_sae


def _brute_auroc(s: list[float], y: list[bool]) -> float:
    pos = [a for a, lab in zip(s, y, strict=True) if lab]
    neg = [a for a, lab in zip(s, y, strict=True) if not lab]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 5), st.booleans()), min_size=4, max_size=40))
def test_auroc_matches_brute_force_with_ties(pairs: list[tuple[int, bool]]) -> None:
    s = [float(a) for a, _ in pairs]
    y = [b for _, b in pairs]
    if all(y) or not any(y):
        assert auroc(torch.tensor(s), torch.tensor(y)) != auroc(torch.tensor(s), torch.tensor(y))
        return
    assert auroc(torch.tensor(s), torch.tensor(y)) == pytest.approx(_brute_auroc(s, y))


def test_probe_separates_linearly_separable_data() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 6, generator=g)
    y = (x[:, 2] - 0.5 * x[:, 4]) > 0
    w, b = fit_probe(x, y)
    assert auroc(x @ w + b, y) > 0.99


def test_topk_sae_keeps_exactly_k_latents() -> None:
    sae = SAE(SAEConfig(d_in=8, n_latents=32, kind="topk", k=3))
    z = sae.encode(torch.randn(50, 8))
    assert bool(((z > 0).sum(-1) <= 3).all())


def test_sae_recovers_planted_sparse_features() -> None:
    g = torch.Generator().manual_seed(0)
    dirs = torch.randn(10, 16, generator=g)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    on = torch.rand(4000, 10, generator=g) < 0.1
    mags = torch.rand(4000, 10, generator=g) + 0.5
    acts = (on * mags) @ dirs
    sae, stats = train_sae(acts, SAEConfig(d_in=16, n_latents=40, kind="topk", k=3, steps=2000), 0)
    assert stats["variance_explained"] > 0.8
    with torch.no_grad():
        z = sae.encode(acts)
    scores = [best_unit_auroc(z, on[:, f])[0] for f in range(10)]
    assert min(scores) > 0.9
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(40), atol=1e-4)


def test_report_without_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    assert report.build_markdown().count("Not yet run.") == 3
    assert report.flagged({"a": 1.0, "b": 0.3, "c": -0.9, "d": 0.1}) == ["a", "b", "c"]
    assert report.flagged({"a": 0.0}) == []
