# Design

## Why build models whose answer is known

Interpretability tools are usually judged on real models, where nobody knows the true
mechanism, so a tool that looks convincing cannot be told apart from one that is right.
This repository tests the tools where the answer is known:

1. A hand-built induction model. Every weight is set by hand, so the circuit is exact.
   Two decoy heads are planted: one that attends exactly like the induction head but
   writes nothing, and one that writes a large vector into a subspace nothing reads.
2. Trained induction models on a task that only induction can solve. All tokens in a
   row are distinct and the copy distance changes from row to row, so a positional
   shortcut does not work (an earlier version with a fixed distance was solved by a
   single layer-0 head looking a fixed number of places back; see the README).
3. Latent-topic models. Each sequence has hidden active topics and the words come from
   those topics, so the "features" a sparse autoencoder should find are known.

Every tool is also run on an untrained model of the same shape. A tool that reports
structure in random weights is reporting itself.

## Choices and alternatives

| Choice | Alternative | Why this one |
| --- | --- | --- |
| Per-head weight tensors (`W_Q[h]`, `W_O[h]`) | One fused QKV matrix | Scoring, ablating and patching a head needs no reshaping |
| Hook points named like TransformerLens | A different scheme | Familiar to anyone who has used it; no dependency on it |
| Noising patching as the reference ranking | Denoising, ablation | It asks "is this head necessary for the clean behaviour", the question the other tools are trying to answer |
| AUROC of the single best unit per topic | Correlation | Works for both sparse codes and dense directions; invariant to scale |
| Random directions as a baseline | None | Taking the best of 128 units inflates any method; random units show by how much |
| L1 weight picked by the number of active latents | Picked by topic recovery | Choosing by the labels would be supervised tuning of an unsupervised method |

## What would change with more time

- Larger models and natural text, where the same tools could be checked against the
  induction heads found in published models.
- Feature absorption tested with a deeper hierarchy than one parent and one child.
- Path patching over more than two layers, and automated circuit discovery (ACDC).
- A crosscoder or transcoder, compared with the residual SAE on the same ground truth.
