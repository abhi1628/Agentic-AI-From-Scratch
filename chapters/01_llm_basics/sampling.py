"""How a model picks the next token: logits -> softmax -> temperature, top-k, top-p.

A model outputs one score (logit) per vocabulary token. Softmax turns scores into
probabilities. Temperature rescales the scores before softmax: low temperature
makes the top token dominate (focused, repeatable), high temperature flattens
the distribution (varied, riskier). Top-k keeps only the k best tokens; top-p
keeps the smallest set whose probabilities add up to p.

For agents and structured output, use temperature 0 (or close to it).
"""

from __future__ import annotations

import math
import random


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    t = max(temperature, 1e-6)
    m = max(logits)
    exps = [math.exp((x - m) / t) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def sample(logits: list[float], temperature=1.0, top_k: int | None = None, top_p: float | None = None, rng=random) -> int:
    probs = softmax(logits, temperature)
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    if top_k:
        order = order[:top_k]
    if top_p:
        kept, total = [], 0.0
        for i in order:
            kept.append(i)
            total += probs[i]
            if total >= top_p:
                break
        order = kept
    weights = [probs[i] for i in order]
    return rng.choices(order, weights=weights)[0]


if __name__ == "__main__":
    tokens = ["Apply", "Explain", "Design", "Analyze", "banana"]
    logits = [3.1, 2.6, 2.2, 1.9, -1.0]  # imagine the model is writing the first word of a CO
    for t in (0.2, 1.0, 2.0):
        probs = softmax(logits, t)
        print(f"T={t}: " + "  ".join(f"{tok}={p:.2f}" for tok, p in zip(tokens, probs, strict=True)))
    rng = random.Random(0)
    picks = [tokens[sample(logits, 1.0, top_p=0.9, rng=rng)] for _ in range(10)]
    print("10 samples with T=1, top_p=0.9:", picks)
