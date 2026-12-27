"""Tables built only from results/*.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

README = Path("README.md")
RESULTS = Path("results")

TOOL_NAMES = {
    "previous_token_score": "previous-token score (attention)",
    "induction_score": "induction score (attention)",
    "output_norm": "output norm",
    "direct_logit_attribution": "direct logit attribution",
    "attribution_patching": "attribution patching (gradient)",
    "zero_ablation": "zero ablation",
    "mean_ablation": "mean ablation",
    "denoising_patching": "activation patching, denoising",
    "noising_patching": "activation patching, noising",
}
METHOD_NAMES = {
    "sae_relu": "SAE, ReLU + L1",
    "sae_topk": "SAE, top-k",
    "pca": "PCA directions",
    "residual_basis": "residual-stream basis",
    "random_directions": "128 random directions",
    "supervised_probe": "supervised linear probe (uses labels)",
}


def _load(name: str) -> Any:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def flagged(scores: dict[str, float], frac: float = 0.25) -> list[str]:
    """Heads whose score is at least `frac` of the largest score (by size)."""
    peak = max(abs(v) for v in scores.values())
    if peak == 0:
        return []
    return [k for k, v in scores.items() if abs(v) >= frac * peak]


def _handbuilt_table() -> list[str]:
    d = _load("handbuilt.json")
    if d is None:
        return ["Not yet run."]
    true = set(d["true_heads"])
    lines = [
        f"Model accuracy on the second copy: {d['accuracy']:.1%}. True circuit: "
        f"{' -> '.join(d['true_heads'])}. Decoys: {d['pattern_decoy']} (same attention, no output) "
        f"and {d['norm_decoy']} (large output nobody reads).",
        "",
        "| Tool | Heads it flags | Finds both true heads | Flags a decoy |",
        "| --- | --- | --- | --- |",
    ]
    for tool in TOOL_NAMES:
        scores = d["tools"][tool]
        f = flagged(scores)
        decoys = [h for h in f if h in (d["pattern_decoy"], d["norm_decoy"])]
        lines.append(
            f"| {TOOL_NAMES[tool]} | {', '.join(f) or 'none'} | "
            f"{'yes' if true <= set(f) else 'no'} | {', '.join(decoys) or 'no'} |"
        )
    paths = d["path_patching"]
    top = sorted(paths, key=lambda k: -abs(paths[k]))[:2]
    lines += [
        "",
        "Path patching, strongest paths: " + "; ".join(f"`{k}` {paths[k]:+.2f}" for k in top) + ".",
    ]
    return lines


def _spearman(a: list[float], b: list[float]) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _induction_table() -> list[str]:
    d = _load("trained_induction.json")
    if d is None:
        return ["Not yet run."]
    trained = {k: v for k, v in d.items() if k.startswith("trained")}
    rand = {k: v for k, v in d.items() if k.startswith("random")}
    acc = ", ".join(f"{v['accuracy']:.1%}" for v in trained.values())
    lines = [
        f"Accuracy on the second copy, three seeds: {acc}. Reference: the head ranking from "
        "noising patching (swap one head's output for its output on the corrupted input).",
        "",
        "| Tool | Rank agreement with noising patching (Spearman, per seed) | Same top two heads (seeds) |",
        "| --- | --- | --- |",
    ]
    for tool in TOOL_NAMES:
        if tool == "noising_patching":
            continue
        rhos, same = [], 0
        for v in trained.values():
            ref = v["tools"]["noising_patching"]
            keys = sorted(ref)
            rhos.append(_spearman([abs(v["tools"][tool][k]) for k in keys], [ref[k] for k in keys]))
            top_ref = set(sorted(keys, key=lambda k: -ref[k])[:2])
            top_tool = set(sorted(keys, key=lambda k: -abs(v["tools"][tool][k]))[:2])
            same += top_ref == top_tool
        lines.append(
            f"| {TOOL_NAMES[tool]} | {', '.join(f'{r:+.2f}' for r in rhos)} | {same} of {len(trained)} |"
        )
    lines += ["", "Circuits found by noising patching and path patching in each trained seed:", ""]
    for name, v in trained.items():
        ref = v["tools"]["noising_patching"]
        top = sorted(ref, key=lambda k: -ref[k])[:2]
        paths = v["path_patching"]
        best = max(paths, key=lambda k: paths[k])
        group = v.get("induction_like_layer1", [])
        lines.append(
            f"- {name}: top heads {', '.join(f'{k} ({ref[k]:.2f})' for k in top)}; "
            f"strongest path `{best}` ({paths[best]:.2f} of the gap); "
            f"layer-1 heads with induction score >= 0.3: {', '.join(group) or 'none'}, "
            f"noising all of them together: {v.get('group_noising_induction_like', 0.0):.2f} of the gap."
        )
    lines += [
        "",
        "Trained models beside untrained models of the same shape. Patching effects are shown in raw "
        "log-probability, because an untrained model's clean-minus-corrupt gap is close to zero and "
        "dividing by it inflates noise:",
        "",
        "| Model | Accuracy | Clean minus corrupt log-prob | Highest induction score | Highest previous-token score | Largest noising effect (log-prob) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, v in [*trained.items(), *rand.items()]:
        t = v["tools"]
        gap = v["clean_minus_corrupt_logprob"]
        raw = max((x * gap for x in t["noising_patching"].values()), key=abs)
        lines.append(
            f"| {name} | {v['accuracy']:.1%} | {gap:.3f} | {max(t['induction_score'].values()):.2f} | "
            f"{max(t['previous_token_score'].values()):.2f} | {raw:+.3f} |"
        )
    return lines


def _mean_range(vals: list[float], fmt: str = "{:.3f}") -> str:
    return f"{fmt.format(np.mean(vals))} ({fmt.format(min(vals))} to {fmt.format(max(vals))})"


def _topic_tables() -> list[str]:
    d = _load("topics.json")
    if d is None:
        return ["Not yet run."]
    seeds = list(d.values())
    lines = [
        "Mean over the 24 topics of the best single unit's AUROC (each method's units, test "
        "positions only), averaged over three seeds with the range across seeds. A topic counts "
        "as found at AUROC 0.9 or more.",
        "",
        "| Method | Trained model: mean AUROC | Topics found (of 24) | Untrained model: mean AUROC | Untrained: topics found |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m in METHOD_NAMES:
        tr = [s["recovery"][m]["mean"] for s in seeds]
        fo = [s["recovery"][m]["found_at_0.9"] for s in seeds]
        rr = [s["recovery_random_init"][m]["mean"] for s in seeds]
        rf = [s["recovery_random_init"][m]["found_at_0.9"] for s in seeds]
        lines.append(
            f"| {METHOD_NAMES[m]} | {_mean_range(tr)} | {_mean_range(fo, '{:.1f}')} | "
            f"{_mean_range(rr)} | {_mean_range(rf, '{:.1f}')} |"
        )
    lines += [
        "",
        "| SAE | Variance explained | Active latents per position | Dead latents |",
        "| --- | --- | --- | --- |",
    ]
    for m in ("sae_relu", "sae_topk"):
        lines.append(
            f"| {METHOD_NAMES[m]} | {_mean_range([s['recovery'][m]['variance_explained'] for s in seeds])} | "
            f"{_mean_range([s['recovery'][m]['l0'] for s in seeds], '{:.1f}')} | "
            f"{_mean_range([s['recovery'][m]['dead_fraction'] for s in seeds], '{:.2f}')} |"
        )
    l1 = ", ".join(str(s["relu_l1"]) for s in seeds)
    lines += ["", f"ReLU SAE L1 weight chosen without labels (closest to 6 active latents): {l1}."]
    ab = [s["absorption"] for s in seeds]
    st = [s["steering"] for s in seeds]
    sp = [s["splice"] for s in seeds]
    lines += [
        "",
        "| Check | Result (mean over seeds, range) |",
        "| --- | --- |",
        f"| Topic-0 latent fires when topic 0 appears alone | {_mean_range([a['topic0_latent_recall_topic0_only'] for a in ab])} |",
        f"| Topic-0 latent fires when its child topic 1 is also present | {_mean_range([a['topic0_latent_recall_with_topic1'] for a in ab])} |",
        f"| Steering with the SAE latent: gain in next-token probability of the topic's words | {_mean_range([x['sae_mean'] for x in st])} |",
        f"| Steering with a random direction of the same size | {_mean_range([x['random_mean'] for x in st])} |",
        f"| Next-token loss, clean | {_mean_range([x['clean'] for x in sp])} |",
        f"| Next-token loss, layer-1 residual replaced by its mean | {_mean_range([x['mean_ablated'] for x in sp])} |",
        f"| Next-token loss, residual replaced by ReLU SAE reconstruction | {_mean_range([x['sae_relu'] for x in sp])} |",
        f"| Next-token loss, residual replaced by top-k SAE reconstruction | {_mean_range([x['sae_topk'] for x in sp])} |",
    ]
    lens = [s["logit_lens"] for s in seeds]
    lines += [
        "",
        "Logit lens (next-token loss read straight from each layer's residual): "
        + "; ".join(f"`{k}` {_mean_range([x[k] for x in lens])}" for k in lens[0])
        + ".",
    ]
    return lines


def build_markdown() -> str:
    parts = [
        "### 1. Hand-built induction model with planted decoys",
        "",
        *_handbuilt_table(),
        "",
        "### 2. Trained induction models (2 layers, 4 heads each, attention only)",
        "",
        *_induction_table(),
        "",
        "### 3. Latent-topic models: finding features without labels",
        "",
        *_topic_tables(),
    ]
    return "\n".join(parts) + "\n"


def write_report() -> None:
    body = build_markdown()
    (RESULTS / "RESULTS.md").write_text(
        "# Results\n\nGenerated by `interp report` from results/*.json.\n\n" + body
    )
    if README.exists():
        text = README.read_text()
        pattern = re.compile(r"(<!-- results:start -->\n).*?(<!-- results:end -->)", re.S)
        if pattern.search(text):
            README.write_text(pattern.sub(lambda m: m.group(1) + body + m.group(2), text))
