"""Head-level tools: what each attention head looks like and what it does.

Every tool returns one number per (layer, head). Some read only the forward pass
(attention scores, output norm, direct logit attribution); some intervene (ablation,
activation patching, path patching); one approximates patching with gradients.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from interp_scratch.model import Hook, Transformer
from interp_scratch.tasks import InductionBatch

HeadScores = dict[tuple[int, int], float]


def heads(model: Transformer) -> list[tuple[int, int]]:
    return [(layer, h) for layer in range(model.cfg.n_layer) for h in range(model.cfg.n_head)]


def correct_logprob(logits: Tensor, idx: Tensor, mask: Tensor) -> Tensor:
    """Mean log-probability of the true next token at the masked target positions."""
    lp = F.log_softmax(logits[:, :-1], -1).gather(2, idx[:, 1:].unsqueeze(2)).squeeze(2)
    m = mask[:, 1:].float()
    return (lp * m).sum() / m.sum()


@torch.no_grad()
def attention_scores(model: Transformer, batch: InductionBatch) -> dict[str, HeadScores]:
    """Previous-token score and induction score from attention patterns alone."""
    x = batch.tokens
    names = [f"blocks.{i}.attn.pattern" for i in range(model.cfg.n_layer)]
    _, cache = model.run_with_cache(x, names)
    t = x.shape[1]
    rows = torch.arange(1, t)
    # Query positions in the second copy and the key each should attend to: the token
    # right after the earlier copy of the current token, seg_len - 1 positions back.
    b_idx, target = batch.mask.nonzero(as_tuple=True)
    query = target - 1
    key = query - batch.seg_len[b_idx] + 1
    prev: HeadScores = {}
    ind: HeadScores = {}
    for layer, h in heads(model):
        pat = cache[f"blocks.{layer}.attn.pattern"][:, h]
        prev[(layer, h)] = float(pat[:, rows, rows - 1].mean())
        ind[(layer, h)] = float(pat[b_idx, query, key].mean())
    return {"previous_token": prev, "induction": ind}


@torch.no_grad()
def output_norms(model: Transformer, x: Tensor) -> HeadScores:
    names = [f"blocks.{i}.attn.head_out" for i in range(model.cfg.n_layer)]
    _, cache = model.run_with_cache(x, names)
    return {
        (layer, h): float(cache[f"blocks.{layer}.attn.head_out"][:, :, h].norm(dim=-1).mean())
        for layer, h in heads(model)
    }


def _const(value: Tensor) -> Callable[[Tensor], Tensor]:
    def fn(_v: Tensor) -> Tensor:
        return value

    return fn


def _mean_of(v: Tensor) -> Tensor:
    return v.mean((0, 1), keepdim=True).expand_as(v)


def _replace_head(layer: int, h: int, value: Callable[[Tensor], Tensor]) -> dict[str, Hook]:
    def hook(out: Tensor) -> Tensor:
        out = out.clone()
        out[:, :, h] = value(out[:, :, h])
        return out

    return {f"blocks.{layer}.attn.head_out": hook}


@torch.no_grad()
def ablation_effects(model: Transformer, x: Tensor, mask: Tensor, mode: str = "mean") -> HeadScores:
    """Drop in correct log-probability when a head's output is zeroed or mean-replaced."""
    base = correct_logprob(model(x), x, mask)
    out: HeadScores = {}
    for layer, h in heads(model):
        if mode == "zero":
            hooks = _replace_head(layer, h, torch.zeros_like)
        else:
            hooks = _replace_head(layer, h, _mean_of)
        out[(layer, h)] = float(base - correct_logprob(model.run_with_hooks(x, hooks), x, mask))
    return out


@torch.no_grad()
def _cache_heads(model: Transformer, x: Tensor) -> dict[str, Tensor]:
    names = [f"blocks.{i}.attn.head_out" for i in range(model.cfg.n_layer)]
    return model.run_with_cache(x, names)[1]


@torch.no_grad()
def patching_effects(
    model: Transformer, clean: Tensor, corrupt: Tensor, mask: Tensor
) -> dict[str, HeadScores]:
    """Activation patching of each head's output, in both directions.

    denoising: run the corrupt input with one head restored from the clean run, as a
    fraction of the clean-minus-corrupt gap. noising: run the clean input with one head
    taken from the corrupt run, as a fraction of the gap lost.
    """
    clean_c, corrupt_c = _cache_heads(model, clean), _cache_heads(model, corrupt)
    m_clean = correct_logprob(model(clean), clean, mask)
    m_corrupt = correct_logprob(model(corrupt), clean, mask)
    gap = float(m_clean - m_corrupt)
    den: HeadScores = {}
    noi: HeadScores = {}
    for layer, h in heads(model):
        key = f"blocks.{layer}.attn.head_out"
        src_clean = clean_c[key][:, :, h]
        src_corrupt = corrupt_c[key][:, :, h]
        restored = model.run_with_hooks(corrupt, _replace_head(layer, h, _const(src_clean)))
        den[(layer, h)] = float(correct_logprob(restored, clean, mask) - m_corrupt) / gap
        broken = model.run_with_hooks(clean, _replace_head(layer, h, _const(src_corrupt)))
        noi[(layer, h)] = float(m_clean - correct_logprob(broken, clean, mask)) / gap
    return {"denoising": den, "noising": noi}


def attribution_patching(
    model: Transformer, clean: Tensor, corrupt: Tensor, mask: Tensor
) -> HeadScores:
    """First-order estimate of denoising patching: grad on the corrupt run times the change."""
    clean_c = _cache_heads(model, clean)
    grads: dict[str, Tensor] = {}
    acts: dict[str, Tensor] = {}

    def keep(name: str) -> Hook:
        def fn(out: Tensor) -> Tensor:
            out.retain_grad()
            acts[name] = out
            return out

        return fn

    names = [f"blocks.{i}.attn.head_out" for i in range(model.cfg.n_layer)]
    logits = model.run_with_hooks(corrupt, {n: keep(n) for n in names})
    with torch.no_grad():
        m_clean = float(correct_logprob(model(clean), clean, mask))
    metric = correct_logprob(logits, clean, mask)
    gap = m_clean - float(metric.detach())
    model.zero_grad()
    metric.backward()  # type: ignore[no-untyped-call]
    for n in names:
        g = acts[n].grad
        assert g is not None
        grads[n] = g
    out: HeadScores = {}
    for layer, h in heads(model):
        n = f"blocks.{layer}.attn.head_out"
        delta = clean_c[n][:, :, h] - acts[n][:, :, h].detach()
        out[(layer, h)] = float((grads[n][:, :, h] * delta).sum()) / gap
    model.zero_grad()
    return out


@torch.no_grad()
def direct_logit_attribution(model: Transformer, x: Tensor, mask: Tensor) -> HeadScores:
    """Each head's direct push on the correct token's logit, through the frozen final norm."""
    names = [f"blocks.{i}.attn.head_out" for i in range(model.cfg.n_layer)]
    names.append(f"blocks.{model.cfg.n_layer - 1}.resid_post")
    _, cache = model.run_with_cache(x, names)
    resid = cache[f"blocks.{model.cfg.n_layer - 1}.resid_post"]
    if model.cfg.layer_norm:
        scale = (resid.var(-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        ln = model.ln_f
        assert isinstance(ln, torch.nn.LayerNorm)
        weight: Tensor = ln.weight
    else:
        scale = torch.ones_like(resid[..., :1])
        weight = torch.ones(model.cfg.d_model)
    target = x[:, 1:]
    m = mask[:, 1:].float()
    direction = weight.unsqueeze(1) * model.unembed  # [d_model, vocab]
    direction = direction - direction.mean(1, keepdim=True)
    out: HeadScores = {}
    for layer, h in heads(model):
        contrib = cache[f"blocks.{layer}.attn.head_out"][:, :-1, h]
        contrib = (contrib - contrib.mean(-1, keepdim=True)) / scale[:, :-1]
        logits = torch.einsum("btd,dv->btv", contrib, direction)
        logit = logits.gather(2, target.unsqueeze(2)).squeeze(2)
        out[(layer, h)] = float((logit * m).sum() / m.sum())
    return out


@torch.no_grad()
def path_patching(
    model: Transformer, clean: Tensor, corrupt: Tensor, mask: Tensor
) -> dict[str, float]:
    """Effect of a layer-0 head on a layer-1 head through one input (q, k or v) only.

    The sender's output is swapped for its corrupt version only inside the receiver's
    query, key or value computation; everything else sees the clean run. The result is
    the fraction of the clean-minus-corrupt gap lost.
    """
    if model.cfg.n_layer < 2:
        raise ValueError("path patching needs two layers")
    names = ["blocks.0.attn.head_out", "blocks.1.resid_pre"]
    _, cc = model.run_with_cache(clean, names)
    _, rc = model.run_with_cache(corrupt, names)
    m_clean = correct_logprob(model(clean), clean, mask)
    m_corrupt = correct_logprob(model(corrupt), clean, mask)
    gap = float(m_clean - m_corrupt)
    b1 = model.block(1)
    weights = {"q": b1.W_Q, "k": b1.W_K, "v": b1.W_V}
    out: dict[str, float] = {}
    for sender in range(model.cfg.n_head):
        resid = cc["blocks.1.resid_pre"] - cc["blocks.0.attn.head_out"][:, :, sender]
        resid = resid + rc["blocks.0.attn.head_out"][:, :, sender]
        normed = b1.ln1(resid)
        for receiver in range(model.cfg.n_head):
            for part, w in weights.items():
                new = torch.einsum("btd,de->bte", normed, w[receiver])

                def hook(t: Tensor, r: int = receiver, n: Tensor = new) -> Tensor:
                    t = t.clone()
                    t[:, r] = n
                    return t

                patched = model.run_with_hooks(clean, {f"blocks.1.attn.{part}": hook})
                lost = float(m_clean - correct_logprob(patched, clean, mask)) / gap
                out[f"L0H{sender}->L1H{receiver}.{part}"] = lost
    return out


@torch.no_grad()
def group_noising(
    model: Transformer, clean: Tensor, corrupt: Tensor, mask: Tensor, group: list[tuple[int, int]]
) -> float:
    """Noising patching of several heads at once, as a fraction of the gap.

    Redundant heads hide from one-at-a-time patching: each can be removed alone with
    little effect while removing all of them together breaks the behaviour.
    """
    if not group:
        return 0.0
    corrupt_c = _cache_heads(model, corrupt)
    m_clean = correct_logprob(model(clean), clean, mask)
    m_corrupt = correct_logprob(model(corrupt), clean, mask)
    by_layer: dict[int, list[int]] = {}
    for layer, h in group:
        by_layer.setdefault(layer, []).append(h)
    hooks: dict[str, Hook] = {}
    for layer, hs in by_layer.items():
        src = corrupt_c[f"blocks.{layer}.attn.head_out"]

        def hook(out: Tensor, hs: list[int] = hs, src: Tensor = src) -> Tensor:
            out = out.clone()
            out[:, :, hs] = src[:, :, hs]
            return out

        hooks[f"blocks.{layer}.attn.head_out"] = hook
    broken = model.run_with_hooks(clean, hooks)
    return float(m_clean - correct_logprob(broken, clean, mask)) / float(m_clean - m_corrupt)
