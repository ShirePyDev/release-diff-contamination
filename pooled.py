"""Pooled training sets A / B / C. The TEST SET IS NEVER TOUCHED (R6).

  A  group -> technique, train groups only            (the run-A baseline)
  B  A + campaign -> technique                        (closure-eligible only)
  C  B + malware -> technique + tool -> technique     (closure-eligible only)

Eligibility comes from split.closure_eligibility (R9): an object may enter
train only if none of the groups linked to it sit in val or test. Objects
linked to no group are safe; objects spanning train and val/test are dropped.
"""
from __future__ import annotations

import collections

import split as S
from attack import Attack, GROUP, TECHNIQUE
from dataset import clean, load_task_a

SETS = {
    "A": (),
    "B": ("campaign",),
    "C": ("campaign", "malware", "tool"),
}


def _extra_examples(a: Attack, elig: dict, source_types) -> list[dict]:
    out = []
    for r in a.rels:
        if r["relationship_type"] != "uses":
            continue
        if not r["target_ref"].startswith(TECHNIQUE + "--"):
            continue
        src = a.by_id[r["source_ref"]]
        if src["type"] not in source_types:
            continue
        if elig.get(src["id"]) != "train":          # R9
            continue
        if not a.edge_is_live(r):
            continue
        text = (r.get("description") or "").strip()
        if not text:
            continue
        t = a.by_id[r["target_ref"]]
        tid = a.stix2attack[t["id"]]
        out.append({
            "rel_id": r["id"], "source_type": src["type"], "source_name": src["name"],
            "technique_id": tid, "parent_id": tid.split(".")[0],
            "text": clean(text, mask=False), "text_masked": clean(text, mask=True),
        })
    out.sort(key=lambda r: r["rel_id"])
    return out


def build(attack: Attack | None = None):
    """Returns (sets, test_rows, payload). sets = {'A': rows, 'B': rows, 'C': rows}."""
    a = attack or Attack()
    payload = S.load()
    asg = payload["group_to_split"]
    elig = payload.get("closure_eligibility") or S.closure_eligibility(a, payload)

    task_a = load_task_a(a)
    for r in task_a:
        r["source_type"] = GROUP
        r["source_name"] = r["group_name"]
    base = [r for r in task_a if asg[r["group_id"]] == "train"]
    test = [r for r in task_a if asg[r["group_id"]] == "test"]
    val = [r for r in task_a if asg[r["group_id"]] == "val"]

    cache = {}
    sets = {}
    for name, extra_types in SETS.items():
        rows = list(base)
        for t in extra_types:
            if t not in cache:
                cache[t] = _extra_examples(a, elig, (t,))
            rows = rows + cache[t]
        sets[name] = rows
    return sets, val, test, payload


if __name__ == "__main__":
    sets, val, test, payload = build()
    print(f"TEST SET IS FIXED: {len(test)} examples, "
          f"{len({r['technique_id'] for r in test})} labels  (R6)")
    print(f"VAL  SET IS FIXED: {len(val)} examples\n")
    print(f"  {'set':<4} {'train ex':>9} {'labels':>7} {'singletons':>11} "
          f"{'>=10 ex':>8} {'test labels w/ support':>23}")
    test_labels = {r["technique_id"] for r in test}
    for name, rows in sets.items():
        c = collections.Counter(r["technique_id"] for r in rows)
        ones = sum(1 for v in c.values() if v == 1)
        sup = sum(1 for l in test_labels if c.get(l, 0) > 0)
        print(f"  {name:<4} {len(rows):>9} {len(c):>7} {ones:>11} "
              f"{sum(1 for v in c.values() if v >= 10):>8} "
              f"{sup:>13}/{len(test_labels)}")
    print(f"\n  composition by source type:")
    for name, rows in sets.items():
        c = collections.Counter(r["source_type"] for r in rows)
        print(f"    {name}: " + "  ".join(f"{k}={v}" for k, v in c.most_common()))
    sup_a = collections.Counter(r["technique_id"] for r in sets["A"])
    zero = [l for l in test_labels if sup_a.get(l, 0) == 0]
    for name in ("B", "C"):
        c = collections.Counter(r["technique_id"] for r in sets[name])
        gained = [l for l in zero if c.get(l, 0) > 0]
        n_ex = sum(1 for r in test if r["technique_id"] in set(gained))
        print(f"\n  R7 COVERAGE DELTA {name}: {len(gained)} of the {len(zero)} "
              f"zero-support test labels gain support ({n_ex} test examples)")
