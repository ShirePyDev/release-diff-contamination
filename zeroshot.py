"""Step 3 - induced zero-shot protocol.

WHAT "INDUCED ZERO-SHOT" MEANS HERE
Rather than evaluating on the 118 naturally-unsupported labels (which have one
test example each and are unmeasurable), we take labels that ARE well supported,
delete every trace of them from training, and evaluate on their test examples.
That gives enough test mass per label to measure, while guaranteeing the model
has never seen the label.

THE HOLDOUT RULE  (the question this file exists to answer)
------------------------------------------------------------------
H1  Remove EVERY training example carrying a held-out label, from EVERY source
    type - group, campaign, malware, tool - and from BOTH train and val.
    Removing only the group->technique edges leaves the label reachable through
    the pooled data and silently turns zero-shot into few-shot.

H2  ASSERT post-holdout support == 0 for every held-out label, in train and in
    val, in every pooled set. This is a hard assertion, not a print. Something
    will eventually make it non-zero.

H3  Near-duplicate leakage is asserted too: no surviving training text may be a
    >= 0.9 Jaccard near-duplicate of a held-out test example.

H4  Sibling and parent support are LOGGED, not asserted. Holding out T1055.011
    while T1055.013 remains is still zero-shot for that label, but it is a
    weaker claim than one where the whole neighbourhood is absent. The reader
    must be able to tell those apart, so every held-out label reports how many
    training examples its siblings and its parent retain.

H5  Label-side text. A classifier cannot predict a class it has no output unit
    for. Induced zero-shot is only runnable if the model is told the label space
    another way - here, each technique's ATT&CK name and description. That is
    public reference knowledge, not test data, and it is what an analyst would
    have. Provided by `label_space()`.

SELECTION is deterministic: candidates need enough test mass to measure and
enough train support for the holdout to be meaningful, and are drawn
round-robin across tactics so the holdout is not concentrated in one part of
the matrix. Frozen by sha256.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os

from attack import Attack
from minhash import shingles

MIN_TRAIN_SUPPORT = 10     # holding it out must cost the model something real
MAX_TRAIN_SUPPORT = 80     # ...but not so much that the holdout guts training.
                           # Uncapped selection took the highest-support labels
                           # in every tactic and removed 53% of set C. The cap
                           # was chosen on a frontier sweep against three
                           # stated requirements: >=200 zero-shot test
                           # examples, <=30% training cost, and all 70 labels
                           # reachable. Cap 80 is the only point meeting all
                           # three (278 ZS examples, 21% cost, 18 strict
                           # labels); cap 120 buys 17 more examples for 5%
                           # more training loss and no extra strict labels.
MIN_TEST_SUPPORT = 2       # must be measurable on the test side
N_HOLDOUT = 70
ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "artifacts", "zeroshot_holdout.json")


def select_holdout(train_rows, test_rows, attack, n=N_HOLDOUT, label_field="technique_id",
                   min_train=MIN_TRAIN_SUPPORT, max_train=MAX_TRAIN_SUPPORT):
    """Deterministic, tactic-stratified selection. No RNG."""
    tr = collections.Counter(r[label_field] for r in train_rows)
    te = collections.Counter(r[label_field] for r in test_rows)
    tactics = {}
    for o in attack.by_type["attack-pattern"]:
        aid = attack.attack_id(o)
        if aid:
            ph = sorted(p["phase_name"] for p in o.get("kill_chain_phases", []))
            tactics[aid] = ph[0] if ph else "none"

    cands = [l for l in te
             if min_train <= tr.get(l, 0) <= (max_train or 10 ** 9)
             and te[l] >= MIN_TEST_SUPPORT]
    by_tactic = collections.defaultdict(list)
    for l in cands:
        by_tactic[tactics.get(l, "none")].append(l)
    for k in by_tactic:                      # deterministic order inside a tactic
        by_tactic[k].sort(key=lambda l: (-tr[l], l))

    chosen, i = [], 0
    order = sorted(by_tactic)
    while len(chosen) < n:
        added = False
        for t in order:
            if i < len(by_tactic[t]) and len(chosen) < n:
                chosen.append(by_tactic[t][i])
                added = True
        if not added:
            break
        i += 1
    return sorted(chosen)


def apply_holdout(rows, held: set, label_field="technique_id"):
    """H1 - drop every example carrying a held-out label, whatever its source."""
    return [r for r in rows if r[label_field] not in held]


def assert_zero_support(held: set, train_rows, val_rows, test_rows,
                        label_field="technique_id", near_dup_threshold=0.9,
                        verbose=True):
    """H2 + H3. Raises AssertionError rather than printing a warning."""
    tr = collections.Counter(r[label_field] for r in train_rows)
    va = collections.Counter(r[label_field] for r in val_rows)

    bad_tr = {l: tr[l] for l in held if tr.get(l, 0) != 0}
    bad_va = {l: va[l] for l in held if va.get(l, 0) != 0}
    assert not bad_tr, f"H2 VIOLATED - held-out labels still in train: {bad_tr}"
    assert not bad_va, f"H2 VIOLATED - held-out labels still in val: {bad_va}"

    # H3: near-duplicate text leakage between train and held-out test examples
    held_test = [r for r in test_rows if r[label_field] in held]
    tr_sh = [shingles(r["text_masked"], 5) for r in train_rows]
    index = collections.defaultdict(set)
    for i, sh in enumerate(tr_sh):
        for g in sh:
            index[g].add(i)
    leaks = []
    for r in held_test:
        sh = shingles(r["text_masked"], 5)
        cand = collections.Counter()
        for g in sh:
            for i in index.get(g, ()):
                cand[i] += 1
        for i, inter in cand.most_common(10):
            u = len(sh) + len(tr_sh[i]) - inter
            if u and inter / u >= near_dup_threshold:
                leaks.append((r[label_field], round(inter / u, 3),
                              train_rows[i][label_field]))
                break
    assert not leaks, (f"H3 VIOLATED - {len(leaks)} held-out test examples have a "
                       f">= {near_dup_threshold} near-duplicate in train: {leaks[:5]}")

    if verbose:
        print(f"  H2 OK: all {len(held)} held-out labels have exactly 0 train and "
              f"0 val examples")
        print(f"  H3 OK: none of the {len(held_test)} held-out test examples has a "
              f">= {near_dup_threshold} near-duplicate in train")
    return True


def neighbourhood_support(held: set, train_rows, label_field="technique_id"):
    """H4 - sibling and parent support that SURVIVES the holdout. Logged, not asserted."""
    tr = collections.Counter(r[label_field] for r in train_rows)
    out = {}
    for l in sorted(held):
        parent = l.split(".")[0]
        sib = {k: v for k, v in tr.items()
               if k != l and k.split(".")[0] == parent and v > 0}
        out[l] = {"parent": parent, "parent_support": tr.get(parent, 0),
                  "n_siblings_present": len(sib),
                  "sibling_support": sum(sib.values())}
    return out


def label_space(attack: Attack, labels) -> dict:
    """H5 - the name and description a zero-shot model is allowed to condition on."""
    out = {}
    for l in labels:
        o = attack.get(l, "attack-pattern")
        if o is None:
            continue
        desc = (o.get("description") or "").split("(Citation")[0].strip()
        out[l] = {"name": o["name"],
                  "description": " ".join(desc.split())[:1200],
                  "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])],
                  "is_subtechnique": bool(o.get("x_mitre_is_subtechnique"))}
    return out


def freeze(held, extra=None):
    payload = {"n": len(held), "labels": sorted(held),
               "min_train_support": MIN_TRAIN_SUPPORT,
               "max_train_support": MAX_TRAIN_SUPPORT,
               "min_test_support": MIN_TEST_SUPPORT, **(extra or {})}
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload["labels"], sort_keys=True).encode()).hexdigest()
    os.makedirs(os.path.dirname(ARTIFACT), exist_ok=True)
    with open(ARTIFACT, "w") as fh:
        json.dump(payload, fh, indent=1)
    return payload


def load():
    with open(ARTIFACT) as fh:
        return json.load(fh)
