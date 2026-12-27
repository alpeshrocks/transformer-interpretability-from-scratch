"""A transformer whose every intermediate value can be read or replaced by name.

Weights are stored per head (W_Q, W_K, W_V of shape [heads, d_model, d_head] and W_O
of shape [heads, d_head, d_model]) so that one head can be scored, ablated or patched
without reshaping. Hook names follow the convention made popular by TransformerLens:

    embed, pos_embed, blocks.{l}.resid_pre, blocks.{l}.attn.q / k / v,
    blocks.{l}.attn.pattern, blocks.{l}.attn.z, blocks.{l}.attn.head_out,
    blocks.{l}.resid_mid, blocks.{l}.mlp.post, blocks.{l}.resid_post, final
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

Hook = Callable[[Tensor], Tensor | None]


@dataclass(frozen=True)
class Config:
    vocab: int
    d_model: int = 64
    n_layer: int = 2
    n_head: int = 4
    d_head: int = 16
    d_mlp: int = 0  # 0 means attention only
    max_len: int = 64
    layer_norm: bool = True

    def to_dict(self) -> dict[str, int | bool]:
        return asdict(self)


class HookPoint:
    """Calls every hook registered for a name; a hook may return a replacement."""

    def __init__(self) -> None:
        self.hooks: dict[str, list[Hook]] = {}

    def __call__(self, name: str, x: Tensor) -> Tensor:
        for hook in self.hooks.get(name, []):
            out = hook(x)
            if out is not None:
                x = out
        return x


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int, hp: HookPoint) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer = layer
        self.hp = hp
        h, d, dh = cfg.n_head, cfg.d_model, cfg.d_head
        self.W_Q = nn.Parameter(torch.randn(h, d, dh) / math.sqrt(d))
        self.W_K = nn.Parameter(torch.randn(h, d, dh) / math.sqrt(d))
        self.W_V = nn.Parameter(torch.randn(h, d, dh) / math.sqrt(d))
        self.W_O = nn.Parameter(torch.randn(h, dh, d) / math.sqrt(dh * h))
        self.b_O = nn.Parameter(torch.zeros(d))
        self.ln1: nn.Module = nn.LayerNorm(d) if cfg.layer_norm else nn.Identity()
        self.ln2: nn.Module = nn.LayerNorm(d) if cfg.layer_norm else nn.Identity()
        self.mlp: nn.Sequential | None = None
        if cfg.d_mlp:
            self.mlp = nn.Sequential(nn.Linear(d, cfg.d_mlp), nn.GELU(), nn.Linear(cfg.d_mlp, d))

    def _name(self, part: str) -> str:
        return f"blocks.{self.layer}.{part}"

    def forward(self, x: Tensor) -> Tensor:
        x = self.hp(self._name("resid_pre"), x)
        a = self.ln1(x)
        q = self.hp(self._name("attn.q"), torch.einsum("btd,hde->bhte", a, self.W_Q))
        k = self.hp(self._name("attn.k"), torch.einsum("btd,hde->bhte", a, self.W_K))
        v = self.hp(self._name("attn.v"), torch.einsum("btd,hde->bhte", a, self.W_V))
        t = x.shape[1]
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.cfg.d_head)
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        pattern = self.hp(self._name("attn.pattern"), F.softmax(scores, dim=-1))
        z = self.hp(self._name("attn.z"), pattern @ v)
        head_out = self.hp(self._name("attn.head_out"), torch.einsum("bhte,hed->bthd", z, self.W_O))
        x = x + head_out.sum(2) + self.b_O
        x = self.hp(self._name("resid_mid"), x)
        if self.mlp is not None:
            post = self.hp(self._name("mlp.post"), self.mlp(self.ln2(x)))
            x = x + post
        return self.hp(self._name("resid_post"), x)


class Transformer(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.hp = HookPoint()
        self.embed = nn.Parameter(torch.randn(cfg.vocab, cfg.d_model) * 0.1)
        self.pos = nn.Parameter(torch.randn(cfg.max_len, cfg.d_model) * 0.1)
        self.blocks = nn.ModuleList(Block(cfg, i, self.hp) for i in range(cfg.n_layer))
        self.ln_f: nn.Module = nn.LayerNorm(cfg.d_model) if cfg.layer_norm else nn.Identity()
        self.unembed = nn.Parameter(torch.randn(cfg.d_model, cfg.vocab) / math.sqrt(cfg.d_model))

    def block(self, i: int) -> Block:
        b = self.blocks[i]
        assert isinstance(b, Block)
        return b

    def forward(self, idx: Tensor) -> Tensor:
        x = self.hp("embed", self.embed[idx]) + self.hp("pos_embed", self.pos[: idx.shape[1]])
        for block in self.blocks:
            x = block(x)
        x = self.hp("final", self.ln_f(x))
        logits: Tensor = x @ self.unembed
        return logits

    def run_with_hooks(self, idx: Tensor, hooks: dict[str, Hook]) -> Tensor:
        """Run once with temporary hooks; they are removed even if the run fails."""
        for name, fn in hooks.items():
            self.hp.hooks.setdefault(name, []).append(fn)
        try:
            out: Tensor = self(idx)
            return out
        finally:
            for name, fn in hooks.items():
                self.hp.hooks[name].remove(fn)
                if not self.hp.hooks[name]:
                    del self.hp.hooks[name]

    def run_with_cache(
        self, idx: Tensor, names: list[str] | None = None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        cache: dict[str, Tensor] = {}
        wanted = names if names is not None else self.hook_names()

        def saver(name: str) -> Hook:
            def fn(x: Tensor) -> None:
                cache[name] = x

            return fn

        logits = self.run_with_hooks(idx, {n: saver(n) for n in wanted})
        return logits, cache

    def hook_names(self) -> list[str]:
        names = ["embed", "pos_embed"]
        for i in range(self.cfg.n_layer):
            parts = ["resid_pre", "attn.q", "attn.k", "attn.v", "attn.pattern", "attn.z",
                     "attn.head_out", "resid_mid"]  # fmt: skip
            if self.cfg.d_mlp:
                parts.append("mlp.post")
            parts.append("resid_post")
            names += [f"blocks.{i}.{p}" for p in parts]
        return [*names, "final"]


def next_token_loss(logits: Tensor, idx: Tensor, mask: Tensor | None = None) -> Tensor:
    """Mean cross-entropy of predicting idx[:, 1:]; `mask` selects target positions."""
    ce = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), idx[:, 1:].reshape(-1), reduction="none"
    ).view(idx.shape[0], -1)
    if mask is None:
        return ce.mean()
    m = mask[:, 1:].float()
    return (ce * m).sum() / m.sum().clamp(min=1)
