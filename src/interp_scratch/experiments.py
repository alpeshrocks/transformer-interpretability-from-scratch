"""The three experiments; each writes one JSON file of raw numbers to results/."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from interp_scratch import handbuilt
from interp_scratch import heads as H
from interp_scratch.model import Config, Transformer, next_token_loss
from interp_scratch.probe import auroc, best_unit_auroc, fit_probe
from interp_scratch.sae import SAEConfig, calibrate_l1, train_sae
from interp_scratch.tasks import InductionTask, TopicTask
from interp_scratch.train import TrainConfig, train

log = logging.getLogger(__name__)
RESULTS = Path("results")

INDUCTION = InductionTask()
TOPICS = TopicTask()
INDUCTION_CFG = Config(vocab=INDUCTION.vocab, d_model=64, n_layer=2, n_head=4, d_head=16,
                       d_mlp=0, max_len=64, layer_norm=True)  # fmt: skip
TOPIC_CFG = Config(vocab=TOPICS.vocab, d_model=32, n_layer=2, n_head=4, d_head=8,
                   d_mlp=128, max_len=64, layer_norm=True)  # fmt: skip
SEEDS = (0, 1, 2)
TOPK_K = 6
INDUCTION_STEPS = 3000
TOPIC_STEPS = 3000
SAE_STEPS = 4000
N_TRAIN_SEQ, N_TEST_SEQ = 2000, 500
_L1: dict[int, float] = {}


def _sae_cfg(kind: str, d_in: int, seed: int) -> SAEConfig:
    """ReLU SAEs use the L1 weight calibrated (without labels) to match top-k's sparsity."""
    return SAEConfig(d_in=d_in, kind=kind, k=TOPK_K, l1=_L1.get(seed, 3e-3), steps=SAE_STEPS)


def _write(name: str, obj: Any) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _keyed(scores: H.HeadScores) -> dict[str, float]:
    return {f"L{layer}H{h}": v for (layer, h), v in scores.items()}


def head_report(model: Transformer, seed: int) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(10_000 + seed)
    batch = INDUCTION.batch(256, gen)
    clean, mask = batch.tokens, batch.mask
    corrupt = INDUCTION.corrupt(batch, gen)
    with torch.no_grad():
        logits = model(clean)
    pred = logits[:, :-1].argmax(-1)
    m = mask[:, 1:]
    attn = H.attention_scores(model, batch)
    patch = H.patching_effects(model, clean, corrupt, mask)
    induction_like = [h for (layer, h), v in attn["induction"].items() if layer == 1 and v >= 0.3]
    with torch.no_grad():
        gap = float(
            H.correct_logprob(logits, clean, mask) - H.correct_logprob(model(corrupt), clean, mask)
        )
    return {
        "accuracy": float((pred == clean[:, 1:])[m].float().mean()),
        "clean_minus_corrupt_logprob": gap,
        "masked_loss": float(next_token_loss(logits, clean, mask)),
        "tools": {
            "previous_token_score": _keyed(attn["previous_token"]),
            "induction_score": _keyed(attn["induction"]),
            "output_norm": _keyed(H.output_norms(model, clean)),
            "direct_logit_attribution": _keyed(H.direct_logit_attribution(model, clean, mask)),
            "attribution_patching": _keyed(H.attribution_patching(model, clean, corrupt, mask)),
            "zero_ablation": _keyed(H.ablation_effects(model, clean, mask, "zero")),
            "mean_ablation": _keyed(H.ablation_effects(model, clean, mask, "mean")),
            "denoising_patching": _keyed(patch["denoising"]),
            "noising_patching": _keyed(patch["noising"]),
        },
        "path_patching": H.path_patching(model, clean, corrupt, mask),
        "induction_like_layer1": [f"L1H{h}" for h in induction_like],
        "group_noising_induction_like": H.group_noising(
            model, clean, corrupt, mask, [(1, h) for h in induction_like]
        ),
    }


def run_handbuilt() -> None:
    model = handbuilt.build(INDUCTION)
    report = head_report(model, 0)
    report["true_heads"] = [f"L{a}H{b}" for a, b in handbuilt.TRUE_HEADS]
    report["pattern_decoy"] = "L{}H{}".format(*handbuilt.PATTERN_DECOY)
    report["norm_decoy"] = "L{}H{}".format(*handbuilt.NORM_DECOY)
    _write("handbuilt.json", report)


def _induction_model(seed: int) -> tuple[Transformer, list[dict[str, float]]]:
    torch.manual_seed(seed)
    model = Transformer(INDUCTION_CFG)
    history = train(
        model,
        lambda n, g: INDUCTION.batch(n, g).tokens,
        TrainConfig(steps=INDUCTION_STEPS, batch=64, lr=3e-3, weight_decay=0.0),
        seed,
    )
    return model, history


def run_trained_induction() -> None:
    out: dict[str, Any] = {}
    for seed in SEEDS:
        model, history = _induction_model(seed)
        out[f"trained_seed{seed}"] = {**head_report(model, seed), "history": history}
        torch.manual_seed(100 + seed)
        out[f"random_init_seed{seed}"] = head_report(Transformer(INDUCTION_CFG), seed)
    _write("trained_induction.json", out)


@torch.no_grad()
def _topic_acts(model: Transformer, n: int, seed: int, site: str) -> tuple[Tensor, Tensor, Tensor]:
    """Activations at `site` for positions 8 onward, with the topics seen so far."""
    gen = torch.Generator().manual_seed(seed)
    ids, _ = TOPICS.sample(n, gen)
    _, cache = model.run_with_cache(ids, [site])
    seen = TOPICS.seen_topics(ids)
    acts = cache[site][:, 8:].reshape(-1, model.cfg.d_model)
    labels = seen[:, 8:].reshape(-1, TOPICS.n_topics)
    return acts, labels, ids


def _method_units(
    name: str, train_x: Tensor, test_x: Tensor, seed: int
) -> tuple[Tensor, dict[str, float]]:
    """Unit activations on the test set for one feature-finding method."""
    if name in ("sae_relu", "sae_topk"):
        kind = "relu" if name == "sae_relu" else "topk"
        sae, stats = train_sae(train_x, _sae_cfg(kind, train_x.shape[1], seed), seed)
        with torch.no_grad():
            return sae.encode(test_x), stats
    if name == "pca":
        mu = train_x.mean(0)
        _, _, v = torch.linalg.svd(train_x - mu, full_matrices=False)
        return (test_x - mu) @ v.T, {}
    if name == "residual_basis":
        return test_x, {}
    if name == "random_directions":
        g = torch.Generator().manual_seed(seed)
        d = torch.randn(train_x.shape[1], 128, generator=g)
        return test_x @ (d / d.norm(dim=0)), {}
    raise ValueError(name)


METHODS = ("sae_relu", "sae_topk", "pca", "residual_basis", "random_directions")


def _feature_recovery(model: Transformer, seed: int) -> dict[str, Any]:
    site = "blocks.1.resid_post"
    train_x, _, _ = _topic_acts(model, N_TRAIN_SEQ, 20_000 + seed, site)
    test_x, test_y, _ = _topic_acts(model, N_TEST_SEQ, 30_000 + seed, site)
    probe_x, probe_y, _ = _topic_acts(model, N_TEST_SEQ, 40_000 + seed, site)
    out: dict[str, Any] = {}
    for name in METHODS:
        units, stats = _method_units(name, train_x, test_x, seed)
        per_topic = [best_unit_auroc(units, test_y[:, k])[0] for k in range(TOPICS.n_topics)]
        out[name] = {"per_topic": per_topic, "mean": float(np.mean(per_topic)),
                     "found_at_0.9": int(sum(a >= 0.9 for a in per_topic)), **stats}  # fmt: skip
    probe = []
    for k in range(TOPICS.n_topics):
        w, b = fit_probe(probe_x, probe_y[:, k])
        probe.append(auroc(test_x @ w + b, test_y[:, k]))
    out["supervised_probe"] = {"per_topic": probe, "mean": float(np.mean(probe)),
                               "found_at_0.9": int(sum(a >= 0.9 for a in probe))}  # fmt: skip
    return out


def _absorption(model: Transformer, seed: int) -> dict[str, float]:
    """Does the best SAE latent for topic 0 stop firing when topic 1 (its child) is present?"""
    site = "blocks.1.resid_post"
    train_x, _, _ = _topic_acts(model, N_TRAIN_SEQ, 20_000 + seed, site)
    test_x, test_y, _ = _topic_acts(model, N_TEST_SEQ, 30_000 + seed, site)
    sae, _ = train_sae(train_x, _sae_cfg("relu", train_x.shape[1], seed), seed)
    with torch.no_grad():
        z = sae.encode(test_x)
    _, j0 = best_unit_auroc(z, test_y[:, 0])
    fires = z[:, j0] > 0
    alone = test_y[:, 0] & ~test_y[:, 1]
    both = test_y[:, 0] & test_y[:, 1]
    return {
        "topic0_latent_recall_topic0_only": float(fires[alone].float().mean()),
        "topic0_latent_recall_with_topic1": float(fires[both].float().mean()),
        "n_topic0_only": float(alone.sum()),
        "n_with_topic1": float(both.sum()),
    }


@torch.no_grad()
def _steering(model: Transformer, seed: int) -> dict[str, Any]:
    """Add each topic's best SAE decoder direction at layer 1 and watch the next-token mass."""
    site = "blocks.1.resid_post"
    train_x, _, _ = _topic_acts(model, N_TRAIN_SEQ, 20_000 + seed, site)
    test_x, test_y, _ = _topic_acts(model, N_TEST_SEQ, 30_000 + seed, site)
    sae, _ = train_sae(train_x, _sae_cfg("relu", train_x.shape[1], seed), seed)
    z = sae.encode(test_x)
    gen = torch.Generator().manual_seed(50_000 + seed)
    ids, active = TOPICS.sample(400, gen)
    scale = float(train_x.norm(dim=-1).mean())
    gains: list[float] = []
    random_gains: list[float] = []
    for k in range(TOPICS.n_topics):
        _, j = best_unit_auroc(z, test_y[:, k])
        rows = ~active[:, k]  # only sequences where the topic is off
        if int(rows.sum()) == 0:
            continue
        x = ids[rows]
        words = list(TOPICS.topic_words(k))
        base = torch.softmax(model(x), -1)[..., words].sum(-1).mean()
        rnd = torch.randn(train_x.shape[1], generator=gen)
        for direction, sink in ((sae.W_dec[j], gains), (rnd / rnd.norm(), random_gains)):
            vec = direction * scale

            def add(t: Tensor, v: Tensor = vec) -> Tensor:
                return t + v

            probs = torch.softmax(model.run_with_hooks(x, {site: add}), -1)
            sink.append(float(probs[..., words].sum(-1).mean() - base))
    return {
        "sae_direction_gain": gains,
        "random_direction_gain": random_gains,
        "sae_mean": float(np.mean(gains)),
        "random_mean": float(np.mean(random_gains)),
    }


@torch.no_grad()
def _logit_lens(model: Transformer, seed: int) -> dict[str, float]:
    gen = torch.Generator().manual_seed(60_000 + seed)
    ids, _ = TOPICS.sample(500, gen)
    sites = ["blocks.0.resid_pre"] + [f"blocks.{i}.resid_post" for i in range(model.cfg.n_layer)]
    _, cache = model.run_with_cache(ids, sites)
    out = {}
    for s in sites:
        logits = model.ln_f(cache[s]) @ model.unembed
        out[s] = float(next_token_loss(logits, ids))
    return out


@torch.no_grad()
def _splice(model: Transformer, seed: int) -> dict[str, float]:
    """Next-token loss with the residual replaced by its SAE reconstruction."""
    site = "blocks.1.resid_post"
    train_x, _, _ = _topic_acts(model, N_TRAIN_SEQ, 20_000 + seed, site)
    gen = torch.Generator().manual_seed(70_000 + seed)
    ids, _ = TOPICS.sample(500, gen)
    out = {"clean": float(next_token_loss(model(ids), ids))}
    mean = train_x.mean(0)

    def to_mean(t: Tensor) -> Tensor:
        return mean.expand_as(t)

    out["mean_ablated"] = float(next_token_loss(model.run_with_hooks(ids, {site: to_mean}), ids))
    for kind in ("relu", "topk"):
        with torch.enable_grad():
            sae, _ = train_sae(train_x, _sae_cfg(kind, train_x.shape[1], seed), seed)

        def reconstruct(t: Tensor, s: Any = sae) -> Tensor:
            out_t: Tensor = s(t)[0]
            return out_t

        spliced = model.run_with_hooks(ids, {site: reconstruct})
        out[f"sae_{kind}"] = float(next_token_loss(spliced, ids))
        gap = out["mean_ablated"] - out["clean"]
        out[f"sae_{kind}_loss_recovered"] = (out["mean_ablated"] - out[f"sae_{kind}"]) / gap
    return out


def run_topics() -> None:
    out: dict[str, Any] = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Transformer(TOPIC_CFG)
        history = train(
            model, lambda n, g: TOPICS.sample(n, g)[0], TrainConfig(steps=TOPIC_STEPS), seed
        )
        torch.manual_seed(200 + seed)
        random_model = Transformer(TOPIC_CFG).eval()
        train_x, _, _ = _topic_acts(model, N_TRAIN_SEQ, 20_000 + seed, "blocks.1.resid_post")
        _L1[seed] = calibrate_l1(train_x, TOPK_K, seed)
        out[f"seed{seed}"] = {
            "history": history,
            "relu_l1": _L1[seed],
            "recovery": _feature_recovery(model, seed),
            "recovery_random_init": _feature_recovery(random_model, seed),
            "absorption": _absorption(model, seed),
            "steering": _steering(model, seed),
            "logit_lens": _logit_lens(model, seed),
            "splice": _splice(model, seed),
        }
        log.info("topic seed %d done", seed)
    _write("topics.json", out)
