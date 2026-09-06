"""Task 2 - sweep K on the popularity baseline and report the maximum.

The popularity baseline predicts the same K techniques for every actor, using
no actor-specific information at all. Its best achievable score is the real bar
a model has to clear.
"""
from attack import Attack, GROUP
from baselines import sweep_k, oracle_k

a = Attack()

COHORTS = {
    "all live groups": a.actor_sets(GROUP, min_size=1),
    "groups with >=10 techniques": a.actor_sets(GROUP, min_size=10),
}

K_VALUES = list(range(1, 121)) + list(range(125, 501, 25))

for label, sets in COHORTS.items():
    sizes = sorted(len(s) for s in sets.values())
    n_tech = len(set().union(*sets.values()))
    print("=" * 74)
    print(f"COHORT: {label}   n={len(sets)} actors, {n_tech} distinct techniques")
    print(f"        set sizes: min {sizes[0]}  median {sizes[len(sizes) // 2]}  max {sizes[-1]}")
    print("=" * 74)

    for mode, loo in [("LEAVE-ONE-OUT (honest)", True), ("in-sample (leaky)", False)]:
        rows = list(sweep_k(sets, K_VALUES, leave_one_out=loo))
        best = max(rows, key=lambda r: r[1])
        print(f"\n  {mode}")
        print(f"    {'K':>5} {'macro F1':>9} {'precision':>10} {'recall':>8} {'micro F1':>9}")
        for k, mf, p, r, mi in rows:
            if k in (5, 10, 20, 30, 40, 50, 60, 80, 100) or k == best[0]:
                mark = "  <-- MAX" if k == best[0] else ""
                print(f"    {k:>5} {mf:>9.3f} {p:>10.3f} {r:>8.3f} {mi:>9.3f}{mark}")
        print(f"    BEST: K={best[0]}  macro F1={best[1]:.3f}  "
              f"(precision {best[2]:.3f}, recall {best[3]:.3f}, micro F1={best[4]:.3f})")

    print(f"\n  Reference: per-actor K=|true set| (uses the answer's size) "
          f"-> macro F1 {oracle_k(sets, True):.3f} LOO / {oracle_k(sets, False):.3f} in-sample")
    print()
