"""Step 3 - build and freeze the induced zero-shot holdout.

Runs the H1-H5 rules in zeroshot.py and refuses to write the artifact unless
every assertion passes.
"""
import collections
import json

import pooled
import zeroshot as Z
from attack import Attack

LABEL_FIELD = "technique_id"

a = Attack()
sets, val, test, payload = pooled.build(a)

held = Z.select_holdout(sets["C"], test, a, n=Z.N_HOLDOUT, label_field=LABEL_FIELD)
print(f"SELECTED {len(held)} held-out labels "
      f"(train support >= {Z.MIN_TRAIN_SUPPORT} in set C, "
      f"test support >= {Z.MIN_TEST_SUPPORT})\n")

trC = collections.Counter(r[LABEL_FIELD] for r in sets["C"])
trA = collections.Counter(r[LABEL_FIELD] for r in sets["A"])
teC = collections.Counter(r[LABEL_FIELD] for r in test)
tact = {}
for o in a.by_type["attack-pattern"]:
    aid = a.attack_id(o)
    if aid:
        tact[aid] = sorted(p["phase_name"] for p in o.get("kill_chain_phases", []))

print(f"  {'label':<12} {'name':<38} {'trainC':>7} {'trainA':>7} {'test':>5}  tactic")
for l in held[:12]:
    o = a.get(l, "attack-pattern")
    print(f"  {l:<12} {o['name'][:36]:<38} {trC[l]:>7} {trA[l]:>7} {teC[l]:>5}  "
          f"{','.join(tact.get(l, []))[:26]}")
print(f"  ... {len(held)} total")

by_tac = collections.Counter(tact.get(l, ["none"])[0] for l in held)
print(f"\n  tactic spread of the holdout: "
      + "  ".join(f"{k}={v}" for k, v in by_tac.most_common()))

print(f"\nCOST OF THE HOLDOUT")
print(f"  {'set':<6} {'train before':>13} {'train after':>12} {'removed':>9} "
      f"{'labels left':>12}")
held_set = set(held)
new_sets = {}
for name in ("A", "C"):
    before = sets[name]
    after = Z.apply_holdout(before, held_set, LABEL_FIELD)
    new_sets[name] = after
    print(f"  {name:<6} {len(before):>13} {len(after):>12} "
          f"{len(before)-len(after):>9} {len(set(r[LABEL_FIELD] for r in after)):>12}")
new_val = Z.apply_holdout(val, held_set, LABEL_FIELD)
print(f"  val    {len(val):>13} {len(new_val):>12} {len(val)-len(new_val):>9}")

zs_test = [r for r in test if r[LABEL_FIELD] in held_set]
seen_test = [r for r in test if r[LABEL_FIELD] not in held_set]
print(f"\n  TEST SET IS UNCHANGED ({len(test)} examples) and splits into:")
print(f"    zero-shot slice : {len(zs_test):>4} examples over {len(held)} unseen labels")
print(f"    seen slice      : {len(seen_test):>4} examples over "
      f"{len(set(r[LABEL_FIELD] for r in seen_test))} labels")

print(f"\nASSERTIONS")
for name in ("A", "C"):
    Z.assert_zero_support(held_set, new_sets[name], new_val, test, LABEL_FIELD,
                          verbose=(name == "C"))
    print(f"  set {name}: passed")

print(f"\nH4 NEIGHBOURHOOD SUPPORT THAT SURVIVES (logged, not asserted)")
nb = Z.neighbourhood_support(held_set, new_sets["C"], LABEL_FIELD)
clean = [l for l, d in nb.items() if d["parent_support"] == 0 and d["sibling_support"] == 0]
withsib = [l for l, d in nb.items() if d["sibling_support"] > 0]
withpar = [l for l, d in nb.items() if d["parent_support"] > 0]
print(f"  fully isolated (no parent, no sibling training data): {len(clean)}/{len(held)}")
print(f"  parent technique still has training data            : {len(withpar)}")
print(f"  at least one sibling still has training data        : {len(withsib)}")
print(f"\n  {'label':<12} {'parent':<10} {'par sup':>8} {'sibs':>5} {'sib sup':>8}")
for l in sorted(nb, key=lambda x: -nb[x]["sibling_support"])[:6]:
    d = nb[l]
    print(f"  {l:<12} {d['parent']:<10} {d['parent_support']:>8} "
          f"{d['n_siblings_present']:>5} {d['sibling_support']:>8}")

print(f"\nH5 LABEL SPACE (what a zero-shot model may condition on)")
space = Z.label_space(a, sorted({r[LABEL_FIELD] for r in test}))
print(f"  {len(space)} candidate labels described "
      f"(name + ATT&CK description + tactics)")
ex = space[held[0]]
print(f"  example: {held[0]}  {ex['name']}")
print(f"    tactics: {ex['tactics']}")
print(f"    desc   : {ex['description'][:150]}...")

frozen = Z.freeze(held, {
    "label_field": LABEL_FIELD,
    "n_zero_shot_test_examples": len(zs_test),
    "n_seen_test_examples": len(seen_test),
    "train_removed": {n: len(sets[n]) - len(new_sets[n]) for n in ("A", "C")},
    "fully_isolated": sorted(clean),
    "neighbourhood": nb,
})
with open("artifacts/zeroshot_label_space.json", "w") as fh:
    json.dump(space, fh, indent=1)
print(f"\nFROZEN  artifacts/zeroshot_holdout.json  sha256={frozen['sha256'][:16]}...")
print(f"        artifacts/zeroshot_label_space.json ({len(space)} labels)")
