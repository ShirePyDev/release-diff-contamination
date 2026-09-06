"""Hierarchical partial-credit metrics for ATT&CK technique prediction.

WHY FLAT F1 UNDERSTATES THE MODEL
---------------------------------
ATT&CK techniques form a two-level tree: T1055.011 is a child of T1055.
Flat accuracy scores "predicted T1055.011, truth was T1055.013" exactly as
wrong as "predicted T1055.011, truth was T1566.001". The first is a near miss
inside Process Injection; the second is a different universe. An analyst would
not call those equally wrong, and neither should the metric.

HIERARCHICAL P / R / F  (Kiritchenko et al. style)
Represent each label by its ancestor set INCLUDING itself:
    T1055.011 -> {T1055, T1055.011}
    T1055     -> {T1055}
Then
    hP = sum |pred_anc & true_anc| / sum |pred_anc|
    hR = sum |pred_anc & true_anc| / sum |true_anc|
    hF = harmonic mean
Consequences with two levels:
    exact sub-technique hit          full credit
    right parent, wrong sub          half credit
    predicted parent, truth is a sub hP 1.0, hR 0.5
    wrong parent                     zero

Also reported:
  parent accuracy  did the prediction land in the right parent technique
  tactic Jaccard   overlap of the kill-chain phases of predicted vs true
                   technique. Techniques are many-to-many with tactics, so this
                   is a set overlap, not an equality test. It answers "did the
                   model at least understand what the adversary was doing".
"""
from __future__ import annotations

import collections
import statistics


def ancestors(tid: str) -> set[str]:
    """{parent, self} for a sub-technique; {self} for a parent technique."""
    return {tid.split(".")[0], tid} if "." in tid else {tid}


def hierarchical_prf(y_true, y_pred) -> dict:
    inter = n_pred = n_true = 0
    per_true = collections.defaultdict(list)
    for t, p in zip(y_true, y_pred):
        at, ap = ancestors(t), ancestors(p)
        i = len(at & ap)
        inter += i
        n_pred += len(ap)
        n_true += len(at)
        hp = i / len(ap) if ap else 0.0
        hr = i / len(at) if at else 0.0
        per_true[t].append(2 * hp * hr / (hp + hr) if hp + hr else 0.0)
    hP = inter / n_pred if n_pred else 0.0
    hR = inter / n_true if n_true else 0.0
    return {
        "hP": hP, "hR": hR,
        "hF_micro": 2 * hP * hR / (hP + hR) if hP + hR else 0.0,
        "hF_macro": statistics.mean(statistics.mean(v) for v in per_true.values())
        if per_true else 0.0,
    }


def parent_accuracy(y_true, y_pred) -> float:
    return sum(t.split(".")[0] == p.split(".")[0] for t, p in zip(y_true, y_pred)) / len(y_true)


def tactic_jaccard(y_true, y_pred, tactics_of: dict[str, set]) -> float:
    out = []
    for t, p in zip(y_true, y_pred):
        a, b = tactics_of.get(t, set()), tactics_of.get(p, set())
        out.append(len(a & b) / len(a | b) if (a | b) else 0.0)
    return statistics.mean(out) if out else 0.0


def exact_accuracy(y_true, y_pred) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def full_report(y_true, y_pred, tactics_of=None) -> dict:
    d = hierarchical_prf(y_true, y_pred)
    d["exact_acc"] = exact_accuracy(y_true, y_pred)
    d["parent_acc"] = parent_accuracy(y_true, y_pred)
    if tactics_of:
        d["tactic_jaccard"] = tactic_jaccard(y_true, y_pred, tactics_of)
    return d


def tactics_map(attack) -> dict[str, set]:
    """{technique ATT&CK id: {tactic shortnames}} from kill_chain_phases."""
    out = {}
    for o in attack.by_type["attack-pattern"]:
        aid = attack.attack_id(o)
        if aid:
            out[aid] = {p["phase_name"] for p in o.get("kill_chain_phases", [])}
    return out


if __name__ == "__main__":
    cases = [
        ("T1055.011", "T1055.011", "exact sub-technique hit"),
        ("T1055.011", "T1055.013", "right parent, wrong sub-technique"),
        ("T1055.011", "T1055",     "predicted the parent, truth is a sub"),
        ("T1055",     "T1055.011", "predicted a sub, truth is the parent"),
        ("T1055.011", "T1566.001", "wrong parent entirely"),
    ]
    print(f"  {'true':<12} {'pred':<12} {'hP':>5} {'hR':>5} {'hF':>5}  case")
    for t, p, why in cases:
        d = hierarchical_prf([t], [p])
        print(f"  {t:<12} {p:<12} {d['hP']:>5.2f} {d['hR']:>5.2f} "
              f"{d['hF_micro']:>5.2f}  {why}")
