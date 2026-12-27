"""Two synthetic tasks whose solutions are known in advance.

Induction: a random segment followed by the same segment. The only way to predict the
second copy is to find the earlier occurrence of the current token and copy what came
next, which needs a previous-token head feeding an induction head (Olsson et al., 2022).

Latent topics: every sequence has a hidden set of active topics, and tokens are drawn
from the active topics' word lists. Predicting the next token requires inferring the
topics from context, so the model must represent them; we know exactly which are on.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

BOS = 0


@dataclass(frozen=True)
class InductionBatch:
    tokens: Tensor  # [n, length]
    mask: Tensor  # [n, length] target positions predictable by induction
    seg_len: Tensor  # [n] length of the repeated segment (the copy distance)


@dataclass(frozen=True)
class InductionTask:
    """A random prefix, a segment, the same segment again, and a random suffix.

    The prefix and segment lengths vary per row, so the copy distance changes from row to
    row. A fixed-distance positional lookup cannot solve it; only induction can. All tokens
    in a row are distinct, so every token in the second copy has exactly one earlier match.
    """

    vocab: int = 64
    length: int = 51
    min_seg: int = 16
    max_seg: int = 24

    def batch(self, n: int, gen: torch.Generator) -> InductionBatch:
        body = self.length - 1
        tokens = torch.zeros((n, self.length), dtype=torch.long)
        mask = torch.zeros((n, self.length), dtype=torch.bool)
        seg_len = torch.randint(self.min_seg, self.max_seg + 1, (n,), generator=gen)
        for r in range(n):
            seg = int(seg_len[r])
            prefix = int(torch.randint(0, body - 2 * seg + 1, (1,), generator=gen))
            perm = torch.randperm(self.vocab - 1, generator=gen) + 1
            fill = perm[: body - seg]
            seg_tokens = fill[prefix : prefix + seg]
            row = torch.cat([fill[:prefix], seg_tokens, seg_tokens, fill[prefix + seg :]])
            tokens[r, 1:] = row
            first = 1 + prefix + seg  # position of the first token of the second copy
            mask[r, first + 1 : first + seg] = True
        return InductionBatch(tokens, mask, seg_len)

    def corrupt(self, batch: InductionBatch, gen: torch.Generator) -> Tensor:
        """Shuffle the first copy, so earlier matches now point at the wrong next tokens."""
        out = batch.tokens.clone()
        for r in range(out.shape[0]):
            seg = int(batch.seg_len[r])
            first = int(batch.mask[r].nonzero()[0]) - 1  # start of the second copy
            start = first - seg
            perm = torch.randperm(seg, generator=gen)
            while seg > 1 and bool((perm == torch.arange(seg)).any()):
                perm = torch.randperm(seg, generator=gen)
            out[r, start:first] = out[r, start:first][perm]
        return out


@dataclass(frozen=True)
class TopicTask:
    """Sparse latent topics, each owning a few words; topic 1 only occurs with topic 0."""

    n_topics: int = 24
    words_per_topic: int = 4
    n_filler: int = 16
    p_active: float = 0.12
    p_topic_word: float = 0.75
    length: int = 48

    @property
    def vocab(self) -> int:
        return 1 + self.n_topics * self.words_per_topic + self.n_filler

    def topic_words(self, topic: int) -> range:
        start = 1 + topic * self.words_per_topic
        return range(start, start + self.words_per_topic)

    def sample(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """Token ids [n, length] and the active topics [n, n_topics] of each sequence."""
        active = torch.rand((n, self.n_topics), generator=gen) < self.p_active
        empty = ~active.any(1)
        active[empty, torch.randint(0, self.n_topics, (int(empty.sum()),), generator=gen)] = True
        active[:, 0] |= active[:, 1]  # a planted hierarchy: topic 1 implies topic 0
        ids = torch.zeros((n, self.length), dtype=torch.long)
        ids[:, 0] = BOS
        weights = active.float()
        filler_start = 1 + self.n_topics * self.words_per_topic
        for t in range(1, self.length):
            topic = torch.multinomial(weights, 1, generator=gen).squeeze(1)
            word = torch.randint(0, self.words_per_topic, (n,), generator=gen)
            topical = 1 + topic * self.words_per_topic + word
            filler = filler_start + torch.randint(0, self.n_filler, (n,), generator=gen)
            use_topic = torch.rand(n, generator=gen) < self.p_topic_word
            ids[:, t] = torch.where(use_topic, topical, filler)
        return ids, active

    def seen_topics(self, ids: Tensor) -> Tensor:
        """[n, length, n_topics]: has a word of each topic appeared at or before each position?"""
        topic_of = torch.full((self.vocab,), -1, dtype=torch.long)
        for k in range(self.n_topics):
            topic_of[list(self.topic_words(k))] = k
        t = topic_of[ids]
        onehot = torch.zeros((*ids.shape, self.n_topics), dtype=torch.bool)
        valid = t >= 0
        onehot[valid] = torch.nn.functional.one_hot(t[valid], self.n_topics).bool()
        return onehot.cumsum(1) > 0
