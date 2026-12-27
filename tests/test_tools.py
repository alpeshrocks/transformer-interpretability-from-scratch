from __future__ import annotations

import torch

from interp_scratch import heads as H
from interp_scratch.model import Transformer
from interp_scratch.report import flagged
from interp_scratch.tasks import InductionBatch


def _flags(scores: H.HeadScores) -> set[str]:
    return set(flagged({f"L{a}H{b}": v for (a, b), v in scores.items()}))


def test_handbuilt_model_solves_induction(hand: Transformer, batch: InductionBatch) -> None:
    with torch.no_grad():
        pred = hand(batch.tokens)[:, :-1].argmax(-1)
    m = batch.mask[:, 1:]
    assert float((pred == batch.tokens[:, 1:])[m].float().mean()) > 0.99


def test_causal_tools_find_the_true_circuit(
    hand: Transformer, batch: InductionBatch, corrupt: torch.Tensor
) -> None:
    x, mask = batch.tokens, batch.mask
    assert _flags(H.ablation_effects(hand, x, mask)) == {"L0H0", "L1H0"}
    assert _flags(H.ablation_effects(hand, x, mask, "zero")) == {"L0H0", "L1H0"}
    assert _flags(H.patching_effects(hand, x, corrupt, mask)["noising"]) == {"L0H0", "L1H0"}
    paths = H.path_patching(hand, x, corrupt, mask)
    assert max(paths, key=lambda k: paths[k]) == "L0H0->L1H0.k"


def test_looks_based_tools_fall_for_the_decoys(hand: Transformer, batch: InductionBatch) -> None:
    attn = H.attention_scores(hand, batch)
    assert _flags(attn["induction"]) == {"L1H0", "L1H1"}
    assert _flags(attn["previous_token"]) == {"L0H0"}
    assert "L1H2" in _flags(H.output_norms(hand, batch.tokens))


def test_direct_and_gradient_attribution_miss_the_indirect_head(
    hand: Transformer, batch: InductionBatch, corrupt: torch.Tensor
) -> None:
    assert _flags(H.direct_logit_attribution(hand, batch.tokens, batch.mask)) == {"L1H0"}
    assert _flags(H.attribution_patching(hand, batch.tokens, corrupt, batch.mask)) == {"L1H0"}
