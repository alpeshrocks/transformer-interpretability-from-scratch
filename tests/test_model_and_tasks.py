from __future__ import annotations

import pytest
import torch

from interp_scratch.model import Config, Transformer
from interp_scratch.tasks import InductionTask, TopicTask

CFG = Config(vocab=20, d_model=16, n_layer=2, n_head=2, d_head=8, d_mlp=32, max_len=16)


def test_hooks_can_read_and_replace_values() -> None:
    torch.manual_seed(0)
    m = Transformer(CFG)
    x = torch.randint(0, 20, (2, 10))
    logits, cache = m.run_with_cache(x)
    assert set(cache) == set(m.hook_names())
    assert cache["blocks.0.attn.pattern"].shape == (2, 2, 10, 10)
    assert cache["blocks.1.attn.head_out"].shape == (2, 10, 2, 16)
    summed = cache["blocks.1.resid_mid"] - cache["blocks.1.resid_pre"]
    assert torch.allclose(
        summed, cache["blocks.1.attn.head_out"].sum(2) + m.block(1).b_O, atol=1e-5
    )
    zeroed = m.run_with_hooks(x, {"final": torch.zeros_like})
    assert torch.allclose(zeroed, torch.zeros_like(zeroed))
    assert not m.hp.hooks
    assert torch.allclose(m(x), logits)


def test_hooks_are_removed_after_an_error() -> None:
    m = Transformer(CFG)

    def boom(t: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        m.run_with_hooks(torch.zeros((1, 4), dtype=torch.long), {"embed": boom})
    assert not m.hp.hooks


def test_attention_is_causal() -> None:
    m = Transformer(CFG)
    x = torch.randint(0, 20, (1, 10))
    y = x.clone()
    y[0, 6] = (y[0, 6] + 1) % 20
    assert torch.allclose(m(x)[:, :6], m(y)[:, :6], atol=1e-6)


def test_induction_batches_have_one_earlier_match_and_variable_distance() -> None:
    task = InductionTask()
    b = task.batch(64, torch.Generator().manual_seed(0))
    assert b.seg_len.unique().numel() > 3
    for r in range(64):
        row = b.tokens[r, 1:]
        seg = int(b.seg_len[r])
        targets = b.mask[r].nonzero().squeeze(1)
        assert targets.numel() == seg - 1
        first = int(targets[0]) - 1
        assert torch.equal(b.tokens[r, first : first + seg], b.tokens[r, first - seg : first])
        others = torch.cat([row[: first - seg - 1], row[first + seg - 1 :]])
        assert (
            len(set(others.tolist()) | set(b.tokens[r, first - seg : first].tolist()))
            == row.numel() - seg
        )


def test_corruption_only_shuffles_the_first_copy() -> None:
    task = InductionTask()
    b = task.batch(32, torch.Generator().manual_seed(2))
    c = task.corrupt(b, torch.Generator().manual_seed(3))
    for r in range(32):
        seg = int(b.seg_len[r])
        first = int(b.mask[r].nonzero()[0]) - 1
        a, z = b.tokens[r, first - seg : first], c[r, first - seg : first]
        assert sorted(a.tolist()) == sorted(z.tolist())
        assert not torch.equal(a, z)
        assert torch.equal(b.tokens[r, first:], c[r, first:])
        assert torch.equal(b.tokens[r, : first - seg], c[r, : first - seg])


def test_topics_hierarchy_and_seen_labels() -> None:
    task = TopicTask()
    ids, active = task.sample(300, torch.Generator().manual_seed(0))
    assert bool((active[:, 1] <= active[:, 0]).all())
    assert bool(active.any(1).all())
    seen = task.seen_topics(ids)
    assert bool((seen[:, 1:].int() >= seen[:, :-1].int()).all())
    assert bool((seen[:, -1] <= active).all())
    assert int(ids.max()) < task.vocab
