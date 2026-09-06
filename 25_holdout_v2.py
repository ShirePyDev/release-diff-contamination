"""Steps 3 + 4 - strict-label test mass, and re-freeze with capped support.

Step 3: the 22 "fully isolated" labels (no parent, no sibling training data)
        are the strict zero-shot claim. How many test examples do they actually
        carry? If the answer is small, the strict claim is unmeasurable and
        must be reported as such rather than as a headline.

Step 4: re-select the holdout with train support capped to [10, 40]. The
        uncapped selection took the highest-support label in every tactic and
        removed 53% of set C's training data, which left the surviving metrics
        incomparable to everything else in the project.

Both holdouts are reported so the change is auditable.
"""
import collections
import json

import pooled
import zeroshot as Z
from attack import Attack

LABEL_FIELD = "technique_id"
a = Attack()
sets, val, test, payload = pooled.build(a)
teC = collections.Counter(r[LABEL_FIELD] for r in test)
trC = collections.Counter(r[LABEL_FIELD] for r in sets["C"])


def describe(held, tag):
    held = set(held)
    newC = Z.apply_holdout(sets["C"], held, LABEL_FIELD)
    newA = Z.apply_holdout(sets["A"], held, LABEL_FIELD)
    newV = Z.apply_holdout(val, held, LABEL_FIELD)
    nb = Z.neighbourhood_support(held, newC, LABEL_FIELD)
    strict = sorted(l for l, d in nb.items()
                    if d["parent_support"] == 0 and d["sibling_support"] == 0)
    zs = [r for r in test if r[LABEL_FIELD] in held]
    seen = [r for r in test if r[LABEL_FIELD] not in held]
    strict_ex = [r for r in test if r[LABEL_FIELD] in set(strict)]

    print(f"\n{'=' * 74}\n{tag}\n{'=' * 74}")
    print(f"  held-out labels                 {len(held)}")
    print(f"  train support range of holdout  "
          f"{min(trC[l] for l in held)} - {max(trC[l] for l in held)}")
    print(f"  set C train  {len(sets['C']):>6} -> {len(newC):>6}  "
          f"(-{len(sets['C'])-len(newC)}, {100*(len(sets['C'])-len(newC))/len(sets['C']):.0f}%)")
    print(f"  set A train  {len(sets['A']):>6} -> {len(newA):>6}  "
          f"(-{len(sets['A'])-len(newA)}, {100*(len(sets['A'])-len(newA))/len(sets['A']):.0f}%)")
    print(f"  val          {len(val):>6} -> {len(newV):>6}")
    print(f"  zero-shot test slice  {len(zs):>4} examples / {len(held)} labels")
    print(f"  seen test slice       {len(seen):>4} examples / "
          f"{len({r[LABEL_FIELD] for r in seen})} labels")
    print(f"\n  STEP 3 - STRICT COHORT (no parent, no sibling training data)")
    print(f"    labels        {len(strict)} of {len(held)}")
    print(f"    test examples {len(strict_ex)}")
    if strict_ex:
        per = collections.Counter(r[LABEL_FIELD] for r in strict_ex)
        v = sorted(per.values())
        print(f"    per label: min {v[0]}  median {v[len(v)//2]}  max {v[-1]}")
        print(f"    labels with >=5 test examples: {sum(1 for x in v if x >= 5)}")
    Z.assert_zero_support(held, newC, newV, test, LABEL_FIELD, verbose=False)
    Z.assert_zero_support(held, newA, newV, test, LABEL_FIELD, verbose=False)
    print(f"    H2/H3 assertions pass for set A and set C")
    return {"held": sorted(held), "strict": strict, "n_zs": len(zs),
            "n_seen": len(seen), "n_strict_ex": len(strict_ex),
            "trainC_after": len(newC), "trainA_after": len(newA),
            "neighbourhood": nb}


old = Z.load()["labels"]
info_v1 = describe(old, "HOLDOUT v1 (uncapped support, current frozen artifact)")

held_v2 = Z.select_holdout(sets["C"], test, a, n=Z.N_HOLDOUT, label_field=LABEL_FIELD,
                           min_train=10, max_train=Z.MAX_TRAIN_SUPPORT)
info_v2 = describe(held_v2, f"HOLDOUT v2 (train support capped to [10, {Z.MAX_TRAIN_SUPPORT}])")

overlap = len(set(old) & set(held_v2))
print(f"\n  overlap between v1 and v2 holdouts: {overlap} of {len(old)} labels")

frozen = Z.freeze(held_v2, {
    "label_field": LABEL_FIELD,
    "supersedes": Z.load().get("sha256"),
    "n_zero_shot_test_examples": info_v2["n_zs"],
    "n_seen_test_examples": info_v2["n_seen"],
    "strict_labels": info_v2["strict"],
    "n_strict_test_examples": info_v2["n_strict_ex"],
    "train_after": {"A": info_v2["trainA_after"], "C": info_v2["trainC_after"]},
    "neighbourhood": info_v2["neighbourhood"],
})
with open("artifacts/zeroshot_holdout_v1.json", "w") as fh:
    json.dump(info_v1, fh, indent=1)
print(f"\nRE-FROZEN artifacts/zeroshot_holdout.json  sha256={frozen['sha256'][:16]}...")
print(f"          (v1 archived to artifacts/zeroshot_holdout_v1.json)")
