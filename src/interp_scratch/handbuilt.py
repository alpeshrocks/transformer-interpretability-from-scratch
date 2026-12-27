"""An induction model written by hand, with two planted decoy heads.

Because every weight is set by hand, the true circuit is known exactly:
layer 0 head 0 copies the previous token into the residual stream, and layer 1 head 0
uses it to find the earlier copy of the current token and predict what followed.

Two decoys test whether a tool looks at what a head does or only at how it looks:
* layer 1 head 1 attends exactly like the induction head but writes nothing;
* layer 1 head 2 writes a large vector into a subspace that nothing reads.
The other heads in layer 0 are small random noise.
"""

from __future__ import annotations

import math

import torch

from interp_scratch.model import Config, Transformer
from interp_scratch.tasks import InductionTask

TRUE_HEADS = ((0, 0), (1, 0))
PATTERN_DECOY = (1, 1)
NORM_DECOY = (1, 2)


def build(task: InductionTask, seed: int = 0) -> Transformer:
    v, p, junk = task.vocab, 64, 16
    tok, pos, prev, out, jnk = 0, v, v + p, 2 * v + p, 3 * v + p
    d_model = 3 * v + p + junk
    d_head = max(p, v)
    cfg = Config(vocab=v, d_model=d_model, n_layer=2, n_head=3, d_head=d_head, d_mlp=0,
                 max_len=p, layer_norm=False)  # fmt: skip
    model = Transformer(cfg)
    gen = torch.Generator().manual_seed(seed)
    # Large enough that attention is nearly one-hot after the 1/sqrt(d_head) scaling.
    s = math.sqrt(24 * math.sqrt(d_head))
    with torch.no_grad():
        for prm in model.parameters():
            prm.zero_()
        model.embed[torch.arange(v), tok + torch.arange(v)] = 1.0
        model.pos[torch.arange(p), pos + torch.arange(p)] = 1.0
        b0, b1 = model.block(0), model.block(1)
        # Layer 0 head 0: position i attends to position i - 1 and copies its token.
        for i in range(p):
            b0.W_Q[0, pos + i, i] = s
            if i + 1 < d_head:
                b0.W_K[0, pos + i, i + 1] = s
        for t in range(v):
            b0.W_V[0, tok + t, t] = 1.0
            b0.W_O[0, t, prev + t] = 1.0
        # Layer 0 heads 1 and 2: small random noise.
        for h in (1, 2):
            b0.W_Q[h] = torch.randn(d_model, d_head, generator=gen) * 0.1
            b0.W_K[h] = torch.randn(d_model, d_head, generator=gen) * 0.1
            b0.W_V[h] = torch.randn(d_model, d_head, generator=gen) * 0.1
            b0.W_O[h, :, jnk : jnk + junk] = torch.randn(d_head, junk, generator=gen) * 0.01
        # Layer 1 heads 0 and 1: match the current token against the previous-token slot.
        for h in (0, 1):
            for t in range(v):
                b1.W_Q[h, tok + t, t] = s
                b1.W_K[h, prev + t, t] = s
                b1.W_V[h, tok + t, t] = 1.0
        for t in range(v):
            b1.W_O[0, t, out + t] = 12.0  # head 1 keeps W_O = 0: same pattern, no effect
        # Layer 1 head 2: random attention, large output into an unread subspace.
        b1.W_Q[2] = torch.randn(d_model, d_head, generator=gen) * 0.1
        b1.W_K[2] = torch.randn(d_model, d_head, generator=gen) * 0.1
        b1.W_V[2, tok : tok + v, :v] = torch.eye(v)
        b1.W_O[2, :v, jnk : jnk + junk] = torch.randn(v, junk, generator=gen) * 8.0
        model.unembed[out + torch.arange(v), torch.arange(v)] = 1.0
    return model
