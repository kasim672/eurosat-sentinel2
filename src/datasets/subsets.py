"""Nested stratified label-fraction subsets of the train split.

Guarantees:
  * fractions are NESTED: indices(1%) subset of indices(5%) subset of indices(10%)
    subset of indices(100%), per seed.
  * each subset has at least 1 image per class (stratified).
  * deterministic given (labels, seed).
"""
from __future__ import annotations

import numpy as np

FRACTIONS = [0.01, 0.05, 0.10, 1.00]


def _per_class_counts(n_per_class: dict[int, int], frac: float) -> dict[int, int]:
    return {c: max(1, int(round(n * frac))) for c, n in n_per_class.items()}


def nested_stratified_subsets(
    labels: np.ndarray, fractions: list[float] = FRACTIONS, seed: int = 0
) -> dict[float, np.ndarray]:
    """Return {fraction: sorted np.ndarray of indices into `labels`}.

    Within each class we shuffle once (seeded) and take nested prefixes, so a
    smaller fraction's indices are always a subset of a larger fraction's.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)

    # Per-class shuffled index pools (fixed ordering for nesting).
    pools: dict[int, np.ndarray] = {}
    for c in classes:
        idx = np.where(labels == c)[0]
        perm = rng.permutation(len(idx))
        pools[int(c)] = idx[perm]

    n_per_class = {int(c): len(pools[int(c)]) for c in classes}
    fractions = sorted(fractions)
    out: dict[float, np.ndarray] = {}
    for frac in fractions:
        take = _per_class_counts(n_per_class, frac)
        chosen = []
        for c in classes:
            k = min(take[int(c)], n_per_class[int(c)])
            chosen.append(pools[int(c)][:k])  # prefix -> nested
        out[frac] = np.sort(np.concatenate(chosen))
    return out


def verify_nested(subsets: dict[float, np.ndarray]) -> bool:
    fr = sorted(subsets)
    for a, b in zip(fr, fr[1:]):
        if not set(subsets[a].tolist()).issubset(set(subsets[b].tolist())):
            return False
    return True
