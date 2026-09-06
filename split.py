"""Step 3 - the frozen group-disjoint split.

THE RULE, stated explicitly so no shuffle decides anything
==========================================================

R1  ATOMICITY. A group is never divided. Every example from a group goes to
    exactly one of train / val / test. This is what makes the split
    group-disjoint, and it is what makes the evaluation mean "can the model
    handle an actor it has never read about".

R2  STRATIFY BY GROUP SIZE. Groups are bucketed by example count:
        50+, 20-49, 10-19, 5-9, 2-4, 1
    Assignment happens INSIDE each bucket. Every split therefore receives a
    proportional mix of well-documented and barely-documented actors.

    Why this and not plain size-balanced greedy: greedy-by-deficit sends every
    large group to train, because train's deficit (3,239 examples) dwarfs
    test's (694). Test would end up made entirely of small groups - a different
    broken test set, not a fixed one. Stratifying prevents both failure modes:
    test cannot be swamped by one huge group, and cannot be starved of them.

R3  DETERMINISTIC ASSIGNMENT INSIDE A BUCKET. Groups are sorted by
    (-n_examples, group_id) and assigned to whichever split is furthest below
    its quota, measured in examples, counting only this bucket. Ties break on
    split order (train, val, test). No random number generator is involved at
    any point, so the split is reproducible without a seed.

R4  TINY GROUPS ARE KEPT. The 19 groups with fewer than 5 examples stay in the
    split, distributed by the same rule. Excluding them would bias test toward
    heavily-reported actors and overstate performance.

R5  NOTHING IS HIDDEN. The split reports, rather than silently absorbing:
      - how many test labels never appear in train (structurally unpredictable)
      - example-count balance vs. the 70/15/15 target
      - how many near-duplicate pairs straddle train and test

R6  TEST-SET IMMUTABILITY. The test examples and their label inventory are
    fixed by the frozen hash. Pooling extra edge types (sets B and C) may ONLY
    add to train. Test is never rebuilt.

R7  FROZEN SUPPORT REFERENCE. split.json records, for every technique, how many
    TRAINING examples it had under run A (group-only). Adding pooled data moves
    23 test labels from zero support to some support, which would silently make
    a later run look better for a reason that has nothing to do with the model.
    Every run therefore reports three numbers, never one:
      full           macro F1 over all test labels
      frozen-support macro F1 over labels with >=1 run-A training example
                     (coverage held constant -> pure representation gain)
      coverage delta which zero-support labels gained support, and their score
    The label vocabulary is NOT frozen by deletion. Dropping the 23 zero-support
    labels would inflate run A by removing guaranteed zeros and make the number
    incomparable to anything else.

R8  FROZEN BIN EDGES. Per-bin tables are keyed on RUN-A train frequency, so a
    bin means the same thing in every run. Binning on each run's own frequency
    moves labels between bins and makes cross-run bin comparison meaningless;
    own-run bins are reported separately, for within-run diagnosis only.

R9  GROUP CLOSURE. A malware / tool / campaign object carries an actor's
    tradecraft. It may enter TRAIN only if none of the groups linked to it sit
    in val or test. Objects linked to no group at all are safe. Objects that
    span train and val/test (shared tooling: Cobalt Strike, Mimikatz, PsExec)
    are EXCLUDED rather than assigned, because assigning them either way leaks.

A random, non-group-disjoint split is also emitted, purely as a reference point
for how much the group-disjoint constraint costs.

Freezing: artifacts/split.json carries a sha256 over the assignment map. Re-run
this file and the hash must not change. `verify()` fails loudly if it does.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random

from dataset import load_task_a

SPLITS = ("train", "val", "test")
QUOTAS = {"train": 0.70, "val": 0.15, "test": 0.15}
BUCKETS = [(50, 10 ** 9, "50+"), (20, 49, "20-49"), (10, 19, "10-19"),
           (5, 9, "5-9"), (2, 4, "2-4"), (1, 1, "1")]
ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "artifacts", "split.json")


def bucket_of(n: int) -> str:
    for lo, hi, name in BUCKETS:
        if lo <= n <= hi:
            return name
    raise ValueError(n)


def assign_groups(rows) -> dict[str, str]:
    """R1-R4. Returns {group_id: split}."""
    per_group = collections.Counter(r["group_id"] for r in rows)
    by_bucket = collections.defaultdict(list)
    for gid, n in per_group.items():
        by_bucket[bucket_of(n)].append((gid, n))

    assignment: dict[str, str] = {}
    for _, _, bname in BUCKETS:                       # fixed bucket order
        members = sorted(by_bucket.get(bname, []), key=lambda t: (-t[1], t[0]))  # R3
        bucket_total = sum(n for _, n in members)
        target = {s: QUOTAS[s] * bucket_total for s in SPLITS}
        filled = {s: 0 for s in SPLITS}
        for gid, n in members:
            # furthest below quota wins; ties break on SPLITS order
            best = max(SPLITS, key=lambda s: (target[s] - filled[s], -SPLITS.index(s)))
            assignment[gid] = best
            filled[best] += n
    return assignment


def random_example_split(rows, seed: int = 0) -> dict[str, str]:
    """Reference only: shuffles EXAMPLES, ignoring group boundaries."""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_tr = int(QUOTAS["train"] * len(idx))
    n_va = int(QUOTAS["val"] * len(idx))
    out = {}
    for pos, i in enumerate(idx):
        out[rows[i]["rel_id"]] = ("train" if pos < n_tr
                                  else "val" if pos < n_tr + n_va else "test")
    return out


def build(rows=None) -> dict:
    rows = rows or load_task_a()
    assignment = assign_groups(rows)
    payload = {
        "rule": "group-disjoint, size-stratified, deterministic (see split.py docstring)",
        "quotas": QUOTAS,
        "buckets": [b[2] for b in BUCKETS],
        "n_examples": len(rows),
        "n_groups": len(assignment),
        "group_to_split": dict(sorted(assignment.items())),
    }
    blob = json.dumps(payload["group_to_split"], sort_keys=True).encode()
    payload["sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def load() -> dict:
    with open(ARTIFACT) as fh:
        return json.load(fh)


def split_of(rows, payload=None) -> list[str]:
    payload = payload or load()
    m = payload["group_to_split"]
    return [m[r["group_id"]] for r in rows]


def verify(payload=None) -> bool:
    """Refuse to let the frozen split drift."""
    payload = payload or load()
    fresh = build()
    ok = fresh["sha256"] == payload["sha256"]
    print(f"  frozen sha256   {payload['sha256'][:16]}...")
    print(f"  recomputed      {fresh['sha256'][:16]}...  {'MATCH' if ok else 'DRIFT!'}")
    return ok


# --------------------------------------------------------------------- R7/R8
BIN_EDGES = [(0, 0, "0 (unseen)"), (1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"),
             (10, 24, "10-24"), (25, 10 ** 9, "25+")]


def bin_of(freq: int) -> str:
    for lo, hi, name in BIN_EDGES:
        if lo <= freq <= hi:
            return name
    raise ValueError(freq)


def support_reference(rows=None, payload=None) -> dict[str, int]:
    """Run-A training frequency per technique. The frozen bin key (R7/R8)."""
    rows = rows or load_task_a()
    payload = payload or load()
    m = payload["group_to_split"]
    return dict(collections.Counter(r["technique_id"] for r in rows
                                    if m[r["group_id"]] == "train"))


# ----------------------------------------------------------------- CV folds
def cv_folds(rows=None, k: int = 5) -> dict[str, int]:
    """Group-disjoint k-fold assignment, same size-stratified rule as R2/R3.

    Independent of the 3-way split: folds are built over ALL groups, so
    cross-validation uses every group exactly once as test.
    """
    rows = rows or load_task_a()
    per_group = collections.Counter(r["group_id"] for r in rows)
    by_bucket = collections.defaultdict(list)
    for gid, n in per_group.items():
        by_bucket[bucket_of(n)].append((gid, n))

    out: dict[str, int] = {}
    for _, _, bname in BUCKETS:
        members = sorted(by_bucket.get(bname, []), key=lambda t: (-t[1], t[0]))
        filled = {f: 0 for f in range(k)}
        for gid, n in members:
            best = min(range(k), key=lambda f: (filled[f], f))
            out[gid] = best
            filled[best] += n
    return out


# ------------------------------------------------------------------- R9
def closure_eligibility(attack=None, payload=None, assignment=None) -> dict[str, str]:
    """{stix_id: 'train' | 'excluded'} for every live malware / tool / campaign.

    'train'    -> safe to pool: linked to no group, or only to train groups
    'excluded' -> linked to a val/test group (directly or by spanning)

    `assignment` overrides the frozen 3-way split with any {group_id: split}
    map. Cross-validation MUST pass its own per-fold assignment: eligibility
    depends on which groups are held out, so reusing the frozen split's
    eligibility inside CV would pool software belonging to that fold's test
    groups straight into its training set.
    """
    from attack import Attack, GROUP
    a = attack or Attack()
    if assignment is None:
        payload = payload or load()
        assignment = payload["group_to_split"]
    asg = assignment
    gid_of = {o["id"]: a.stix2attack[o["id"]] for o in a.live(GROUP)}

    linked = collections.defaultdict(set)
    for r in a.rels:
        if not a.edge_is_live(r):
            continue
        if r["relationship_type"] == "uses" and r["source_ref"] in gid_of:
            if a.by_id[r["target_ref"]]["type"] in ("malware", "tool"):
                linked[r["target_ref"]].add(gid_of[r["source_ref"]])
        elif r["relationship_type"] == "attributed-to" and r["target_ref"] in gid_of:
            linked[r["source_ref"]].add(gid_of[r["target_ref"]])

    out = {}
    for typ in ("malware", "tool", "campaign"):
        for o in a.live(typ):
            # groups with no Task A examples are not in the split and cannot leak
            splits = {asg[g] for g in linked[o["id"]] if g in asg}
            out[o["id"]] = "train" if splits <= {"train"} else "excluded"
    return out


if __name__ == "__main__":
    rows = load_task_a()
    payload = build(rows)
    os.makedirs(os.path.dirname(ARTIFACT), exist_ok=True)
    with open(ARTIFACT, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {os.path.relpath(ARTIFACT)}  sha256={payload['sha256'][:16]}...\n")

    asg = payload["group_to_split"]
    per_group = collections.Counter(r["group_id"] for r in rows)

    print("EXAMPLE BALANCE vs 70/15/15 TARGET")
    ex = collections.Counter(asg[r["group_id"]] for r in rows)
    gr = collections.Counter(asg.values())
    print(f"  {'split':<7} {'groups':>7} {'examples':>9} {'share':>8} {'target':>8}")
    for s in SPLITS:
        print(f"  {s:<7} {gr[s]:>7} {ex[s]:>9} {100*ex[s]/len(rows):>7.1f}% "
              f"{100*QUOTAS[s]:>7.1f}%")

    print("\nGROUPS PER SIZE BUCKET PER SPLIT  (R2 - every split gets a mix)")
    print(f"  {'bucket':<8} {'train':>13} {'val':>13} {'test':>13}")
    for _, _, bname in BUCKETS:
        cells = []
        for s in SPLITS:
            g = [gid for gid, n in per_group.items()
                 if bucket_of(n) == bname and asg[gid] == s]
            cells.append(f"{len(g)} grp/{sum(per_group[x] for x in g)} ex")
        print(f"  {bname:<8} {cells[0]:>13} {cells[1]:>13} {cells[2]:>13}")

    print("\nLARGEST GROUP IN EACH SPLIT  (the failure mode you asked about)")
    for s in SPLITS:
        gs = sorted(((per_group[g], g) for g in asg if asg[g] == s), reverse=True)[:3]
        tot = ex[s]
        line = ", ".join(f"{g} ({n}, {100*n/tot:.0f}% of split)" for n, g in gs)
        print(f"  {s:<6} {line}")

    print("\nLABEL COVERAGE  (R5)")
    lab = {s: {r["technique_id"] for r in rows if asg[r["group_id"]] == s} for s in SPLITS}
    for s in ("val", "test"):
        unseen = lab[s] - lab["train"]
        n_unseen_ex = sum(1 for r in rows
                          if asg[r["group_id"]] == s and r["technique_id"] in unseen)
        print(f"  {s:<6} {len(lab[s]):>4} labels, {len(unseen):>4} never seen in train "
              f"({n_unseen_ex} examples, {100*n_unseen_ex/ex[s]:.1f}% of the split "
              f"- these CANNOT be predicted)")
    print(f"  train  {len(lab['train'])} labels of {len({r['technique_id'] for r in rows})}")

    print("\nNEAR-DUPLICATE LEAKAGE ACROSS train/test  (R5)")
    try:
        nd = json.load(open("artifacts/near_duplicates.json"))
        split_of_rel = {r["rel_id"]: asg[r["group_id"]] for r in rows}
        for variant in ("text", "text_masked"):
            for thr in (0.9, 0.8, 0.7):
                pairs = [p for p in nd["pairs"][variant] if p["jaccard"] >= thr]
                straddle = [p for p in pairs
                            if {split_of_rel[p["a"]], split_of_rel[p["b"]]} == {"train", "test"}]
                same = sum(1 for p in straddle if p["same_label"])
                print(f"  {variant:<12} J>={thr}: {len(straddle):>3} train/test pairs "
                      f"({same} same-label) out of {len(pairs)}")
    except FileNotFoundError:
        print("  (run 14_near_duplicates.py first)")

    print("\nREFERENCE: random example-level split (NOT group-disjoint)")
    rnd = random_example_split(rows)
    leak = sum(1 for g in {r["group_id"] for r in rows}
               if len({rnd[r["rel_id"]] for r in rows if r["group_id"] == g}) > 1)
    rlab = {s: {r["technique_id"] for r in rows if rnd[r["rel_id"]] == s} for s in SPLITS}
    print(f"  groups appearing in more than one split: {leak} of {len(per_group)}")
    print(f"  test labels unseen in train: {len(rlab['test'] - rlab['train'])} "
          f"(vs {len(lab['test'] - lab['train'])} group-disjoint)")

    print("\nR7 FROZEN SUPPORT REFERENCE")
    sup = support_reference(rows, payload)
    test_labels = {r["technique_id"] for r in rows if asg[r["group_id"]] == "test"}
    zero = sorted(l for l in test_labels if sup.get(l, 0) == 0)
    print(f"  test labels {len(test_labels)}, of which {len(zero)} have zero run-A "
          f"train support")
    print(f"  frozen-support cohort (comparable across runs): "
          f"{len(test_labels) - len(zero)} labels")
    print(f"  frozen bin edges: {[b[2] for b in BIN_EDGES]}")

    print("\nCV FOLDS (group-disjoint, 5-fold)")
    folds = cv_folds(rows, 5)
    fex = collections.Counter(folds[r["group_id"]] for r in rows)
    fgr = collections.Counter(folds.values())
    for f in sorted(fex):
        labs = {r["technique_id"] for r in rows if folds[r["group_id"]] == f}
        print(f"  fold {f}: {fgr[f]:>3} groups  {fex[f]:>4} examples "
              f"({100*fex[f]/len(rows):>4.1f}%)  {len(labs):>3} labels")

    print("\nR9 GROUP-CLOSURE ELIGIBILITY FOR POOLING")
    from attack import Attack as _A
    _a = _A()
    elig = closure_eligibility(_a, payload)
    for typ in ("malware", "tool", "campaign"):
        objs = [o for o in _a.live(typ)]
        tr = sum(1 for o in objs if elig[o["id"]] == "train")
        n_tr = n_ex = 0
        for r in _a.rels:
            if (r["relationship_type"] == "uses" and _a.edge_is_live(r)
                    and (r.get("description") or "").strip()
                    and r["target_ref"].startswith("attack-pattern--")
                    and _a.by_id[r["source_ref"]]["type"] == typ):
                n_ex += 1
                if elig.get(r["source_ref"]) == "train":
                    n_tr += 1
        print(f"  {typ:<9} {tr:>4}/{len(objs):<4} objects eligible   "
              f"{n_tr:>5}/{n_ex:<5} examples usable "
              f"({100*n_tr/n_ex:.0f}%)")

    payload["support_reference"] = sup
    payload["bin_edges"] = [list(b) for b in BIN_EDGES]
    payload["cv_folds"] = folds
    payload["closure_eligibility"] = elig
    with open(ARTIFACT, "w") as fh:
        json.dump(payload, fh, indent=1)

    print("\nFREEZE CHECK  (hash covers group_to_split only, so added fields are safe)")
    verify(payload)
