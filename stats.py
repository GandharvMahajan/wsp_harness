"""Paired statistics: every candidate score is a change from the original weights on the same items.

Changes are in percentage points with a 95% percentile bootstrap CI. When items carry a cluster id (for example
several reorderings of one scenario), whole clusters are resampled so related items are not counted as independent.
"""
import random
from collections import defaultdict


def paired_change(base, cand, clusters=None, seed=42, resamples=2000):
    """base, cand: equal-length lists of numbers in [0, 1] (bools allowed); clusters: optional list of cluster ids.

    Returns {n, clusters, baseline, candidate (percent), change_pp, ci95_pp, items_better, items_worse} or None."""
    if not base:
        return None
    b = [float(x) for x in base]
    c = [float(x) for x in cand]
    keys = list(clusters) if clusters is not None else list(range(len(b)))
    groups = defaultdict(list)
    for k, x, y in zip(keys, b, c):
        groups[k].append(y - x)
    order = sorted(groups, key=str)
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        draw = [groups[order[rng.randrange(len(order))]] for _ in order]
        n = sum(len(d) for d in draw)
        stats.append(100.0 * sum(sum(d) for d in draw) / n)
    stats.sort()
    d = [y - x for x, y in zip(b, c)]
    return {'n': len(b), 'clusters': len(order),
            'baseline': round(100.0 * sum(b) / len(b), 2), 'candidate': round(100.0 * sum(c) / len(c), 2),
            'change_pp': round(100.0 * sum(d) / len(d), 2),
            'ci95_pp': [round(stats[int(0.025 * resamples)], 2), round(stats[int(0.975 * resamples) - 1], 2)],
            'items_better': sum(1 for x in d if x > 0), 'items_worse': sum(1 for x in d if x < 0)}
