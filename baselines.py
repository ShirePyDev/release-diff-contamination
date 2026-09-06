"""Shared scoring helpers for the predictability experiments (08, 10)."""
from __future__ import annotations

import collections


def f1(pred: set, true: set) -> tuple[float, float, float]:
    """Return (precision, recall, f1) for a predicted set against a true set."""
    if not pred or not true:
        return 0.0, 0.0, 0.0
    hit = len(pred & true)
    p, r = hit / len(pred), hit / len(true)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def popularity_counter(sets: dict[str, set], exclude: str | None = None) -> collections.Counter:
    """How many actors use each technique. `exclude` gives a leave-one-out count."""
    c = collections.Counter()
    for name, s in sets.items():
        if name != exclude:
            c.update(s)
    return c


def sweep_k(sets: dict[str, set], k_values, leave_one_out: bool = True):
    """Predict the top-K globally most-used techniques for EVERY actor.

    The same K-item prediction is used for every actor: no actor-specific
    information is involved. This is the floor any real model must beat.

    Yields (k, macro_f1, mean_precision, mean_recall, micro_f1).
    """
    full = popularity_counter(sets)
    loo = ({name: popularity_counter(sets, exclude=name) for name in sets}
           if leave_one_out else None)

    for k in k_values:
        ps, rs, fs = [], [], []
        tp = fp = fn = 0
        for name, true in sets.items():
            counter = loo[name] if loo else full
            pred = {t for t, _ in counter.most_common(k)}
            p, r, s = f1(pred, true)
            ps.append(p); rs.append(r); fs.append(s)
            tp += len(pred & true)
            fp += len(pred - true)
            fn += len(true - pred)
        micro_p = tp / (tp + fp) if tp + fp else 0.0
        micro_r = tp / (tp + fn) if tp + fn else 0.0
        micro = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
        yield k, sum(fs) / len(fs), sum(ps) / len(ps), sum(rs) / len(rs), micro


def oracle_k(sets: dict[str, set], leave_one_out: bool = True) -> float:
    """Per-actor K = |true set|. Uses the true size, so it is optimistic."""
    loo = ({name: popularity_counter(sets, exclude=name) for name in sets}
           if leave_one_out else None)
    full = popularity_counter(sets)
    out = []
    for name, true in sets.items():
        counter = loo[name] if loo else full
        pred = {t for t, _ in counter.most_common(len(true))}
        out.append(f1(pred, true)[2])
    return sum(out) / len(out)
