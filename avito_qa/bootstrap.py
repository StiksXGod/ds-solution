"""Paired bootstrap of the final change using connected groups as sampling units."""

from collections import Counter, defaultdict

import numpy as np

from .extractive_f1 import VERTICALS


def paired(chats, groups, reference, alternative, reps=10000, seed=2026):
    """Paired cluster bootstrap, stratified by category. Resample entire groups.
    Counts of identical group contribution vectors are sufficient statistics."""
    if not chats or not len(chats) == len(groups) == len(reference) == len(alternative):
        raise ValueError("Invalid comparison lengths")
    unit = defaultdict(lambda: np.zeros((4, 5), np.int32))
    for c, g, a, b in zip(chats, groups, reference, alternative, strict=True):
        v = VERTICALS.index(c.vertical)
        row = unit[g][v]
        t = c.target
        row[0] += t != "NONE"
        row[1] += a != "NONE"
        row[2] += a == t and t != "NONE"
        row[3] += b != "NONE"
        row[4] += b == t and t != "NONE"
    strata = defaultdict(list)
    category = defaultdict(Counter)
    for g, c in zip(groups, chats, strict=True):
        category[g][c.vertical] += 1
    for g, mat in unit.items():
        strata[category[g].most_common(1)[0][0]].append(tuple(mat.ravel()))
    rng = np.random.default_rng(seed)
    totals = np.zeros((reps, 4, 5), dtype=np.int64)
    for s in sorted(strata):
        freq = Counter(strata[s])
        n = len(strata[s])
        cases = np.array(list(freq), dtype=np.int64)
        totals += (
            rng.multinomial(n, np.array(list(freq.values())) / n, size=reps) @ cases
        ).reshape(reps, 4, 5)

    def change(a):
        return 2 * a[..., 4] / np.maximum(1, a[..., 0] + a[..., 3]) - 2 * a[..., 2] / np.maximum(
            1, a[..., 0] + a[..., 1]
        )

    deltas = change(totals)
    exact = change(sum(unit.values()))

    def summary(x, d):
        return dict(
            delta=float(d),
            ci95=np.quantile(x, [0.025, 0.975]).tolist(),
            positive_fraction=float(np.mean(x > 0)),
        )

    return {
        **summary(deltas.mean(axis=1), exact.mean()),
        "reps": reps,
        "seed": seed,
        "groups": len(unit),
        "mixed_groups": sum(len(v) > 1 for v in category.values()),
        "categories": {v: summary(deltas[:, j], exact[j]) for j, v in enumerate(VERTICALS)},
    }
