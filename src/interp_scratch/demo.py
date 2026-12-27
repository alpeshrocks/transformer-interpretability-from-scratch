"""A short offline tour: what each tool says about the hand-built induction model."""

from __future__ import annotations

import torch

from interp_scratch import handbuilt
from interp_scratch import heads as H
from interp_scratch.experiments import INDUCTION, TOPICS
from interp_scratch.model import Config, Transformer
from interp_scratch.probe import best_unit_auroc
from interp_scratch.sae import SAEConfig, train_sae
from interp_scratch.train import TrainConfig, train


def _show(title: str, scores: H.HeadScores) -> None:
    peak = max(abs(v) for v in scores.values())
    flagged = [f"L{a}H{b}" for (a, b), v in scores.items() if abs(v) >= 0.25 * peak]
    cells = "  ".join(f"L{a}H{b}={v:+.2f}" for (a, b), v in scores.items())
    print(f"{title:<26} flags {', '.join(flagged):<16} | {cells}")


def run_demo() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    gen = torch.Generator().manual_seed(0)
    model = handbuilt.build(INDUCTION)
    batch = INDUCTION.batch(64, gen)
    clean, mask = batch.tokens, batch.mask
    corrupt = INDUCTION.corrupt(batch, gen)
    print("Hand-built induction model. True circuit: L0H0 (previous token) -> L1H0 (induction).")
    print("Decoys: L1H1 attends like L1H0 but writes nothing; L1H2 writes a big unread vector.\n")
    attn = H.attention_scores(model, batch)
    _show("previous-token score", attn["previous_token"])
    _show("induction score", attn["induction"])
    _show("output norm", H.output_norms(model, clean))
    _show("direct logit attribution", H.direct_logit_attribution(model, clean, mask))
    _show("attribution patching", H.attribution_patching(model, clean, corrupt, mask))
    _show("mean ablation", H.ablation_effects(model, clean, mask))
    patch = H.patching_effects(model, clean, corrupt, mask)
    _show("denoising patching", patch["denoising"])
    _show("noising patching", patch["noising"])
    paths = H.path_patching(model, clean, corrupt, mask)
    strongest = max(paths, key=lambda k: abs(paths[k]))
    print(f"\npath patching, strongest path: {strongest} ({paths[strongest]:+.2f} of the gap)")

    print("\nA tiny latent-topic model (300 steps) and a top-k sparse autoencoder on its residual:")
    cfg = Config(TOPICS.vocab, d_model=32, n_layer=2, n_head=4, d_head=8, d_mlp=64, max_len=64)
    tm = Transformer(cfg)
    train(tm, lambda n, g: TOPICS.sample(n, g)[0], TrainConfig(steps=300, log_every=100), 0)
    with torch.no_grad():
        ids, _ = TOPICS.sample(400, torch.Generator().manual_seed(1))
        _, cache = tm.run_with_cache(ids, ["blocks.1.resid_post"])
    acts = cache["blocks.1.resid_post"][:, 8:].reshape(-1, 32)
    labels = TOPICS.seen_topics(ids)[:, 8:].reshape(-1, TOPICS.n_topics)
    sae, stats = train_sae(acts, SAEConfig(d_in=32, kind="topk", k=6, steps=500), 0)
    with torch.no_grad():
        z = sae.encode(acts)
    best = [best_unit_auroc(z, labels[:, k])[0] for k in range(4)]
    print(f"SAE fit: {stats}")
    print("best latent AUROC, topics 0-3 (its own training data):", [round(b, 2) for b in best])
    print("\nThe measured results come from `make results`; see README.md.")
