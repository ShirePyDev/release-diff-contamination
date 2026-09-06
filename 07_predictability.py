"""Step 6b - is a group's technique set predictable from part of itself?

Two baselines, compared at several context sizes:
  popularity  - ignore the group, predict the globally most-used techniques
  neighbour   - find the groups most similar to the seed set, predict what they use
"""
import collections
import random
import statistics
from attack import Attack, GROUP

MIN_SET = 10
TRIALS = 5
N_NEIGHBOURS = 5

a = Attack()
sets = a.actor_sets(GROUP, min_size=MIN_SET)
print(f"Groups with >= {MIN_SET} direct techniques: {len(sets)}")

pop = collections.Counter()
for s in sets.values():
    pop.update(s)

print(f"\nTop 12 most-used techniques across those groups:")
for t, n in pop.most_common(12):
    print(f"   {n:>4} groups ({100 * n / len(sets):>4.1f}%)  {t}")


def f1(pred, true):
    if not pred or not true:
        return 0.0
    hit = len(pred & true)
    p, r = hit / len(pred), hit / len(true)
    return 2 * p * r / (p + r) if p + r else 0.0


def sweep(n_seed, trials=TRIALS):
    """Hold out part of each group's set; predict it two ways."""
    nn, base = [], []
    for t in range(trials):
        rng = random.Random(t)
        for name, true in sets.items():
            if len(true) < n_seed + 5:
                continue
            seeds = set(rng.sample(sorted(true), n_seed))
            rest = true - seeds
            k = len(rest)

            scored = sorted(
                ((len(seeds & s) / len(seeds | s), n) for n, s in sets.items() if n != name),
                reverse=True,
            )
            vote = collections.Counter()
            for _, n in scored[:N_NEIGHBOURS]:
                vote.update(sets[n] - seeds)
            nn.append(f1({x for x, _ in vote.most_common(k)}, rest))
            base.append(f1({x for x, _ in pop.most_common(k + n_seed)} - seeds, rest))
    return statistics.mean(base), statistics.mean(nn), len(nn) // trials


print(f"\n{'seeds':>6} {'groups':>7} {'popularity F1':>14} {'neighbour F1':>13} {'lift':>8}")
print("-" * 54)
for k in [2, 4, 8, 16, 24, 32]:
    b, n, g = sweep(k)
    print(f"{k:>6} {g:>7} {b:>14.3f} {n:>13.3f} {n - b:>+8.3f}")

print("\nMaximum context: seed with all but 5 techniques, predict those 5.")
scores = []
for name, true in sets.items():
    if len(true) < 15:
        continue
    rng = random.Random(1)
    rest = set(rng.sample(sorted(true), 5))
    seeds = true - rest
    scored = sorted(
        ((len(seeds & s) / len(seeds | s), n) for n, s in sets.items() if n != name),
        reverse=True,
    )
    vote = collections.Counter()
    for _, n in scored[:N_NEIGHBOURS]:
        vote.update(sets[n] - seeds)
    scores.append(f1({x for x, _ in vote.most_common(5)}, rest))
print(f"   mean F1 = {statistics.mean(scores):.3f}  (n={len(scores)})")

js = []
names = sorted(sets)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        x, y = sets[names[i]], sets[names[j]]
        js.append(len(x & y) / len(x | y))
print(f"\nPairwise Jaccard between groups: mean {statistics.mean(js):.3f} "
      f"median {statistics.median(js):.3f} max {max(js):.3f}")

once = sum(1 for t, n in pop.items() if n == 1)
print(f"Techniques used by exactly one group: {once}/{len(pop)} ({100 * once / len(pop):.1f}%)")
