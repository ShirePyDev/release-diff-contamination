"""Task 4 - repeat the Step 6 predictability test on campaigns.

Campaigns are time-bounded and single-intrusion, so their technique sets should
in principle be more coherent than a group's decade-long bibliography. This
checks whether that shows up in the numbers.
"""
import collections
import random
import statistics

from attack import Attack, GROUP, CAMPAIGN
from baselines import f1, sweep_k, oracle_k

MIN_SET = 10
TRIALS = 5
N_NEIGHBOURS = 5
K_VALUES = list(range(1, 121)) + list(range(125, 501, 25))

a = Attack()

camp_all = a.actor_sets(CAMPAIGN, min_size=1)
camp = a.actor_sets(CAMPAIGN, min_size=MIN_SET)
grp = a.actor_sets(GROUP, min_size=MIN_SET)

print("SET SIZES")
for label, sets in [("campaigns (>=1)", camp_all), (f"campaigns (>={MIN_SET})", camp),
                    (f"groups (>={MIN_SET})", grp)]:
    sizes = sorted(len(s) for s in sets.values())
    print(f"  {label:<22} n={len(sets):>4}  min {sizes[0]:>3}  median {sizes[len(sizes)//2]:>3}  "
          f"max {sizes[-1]:>3}  distinct techniques {len(set().union(*sets.values()))}")

# campaigns carry first_seen/last_seen; show how short they are
spans = []
for c in a.live(CAMPAIGN):
    if c.get("first_seen") and c.get("last_seen"):
        import datetime
        f = datetime.datetime.fromisoformat(c["first_seen"].replace("Z", "+00:00"))
        l = datetime.datetime.fromisoformat(c["last_seen"].replace("Z", "+00:00"))
        spans.append((l - f).days / 365.25)
if spans:
    print(f"\n  campaign duration (first_seen -> last_seen), years: "
          f"median {statistics.median(spans):.2f}  mean {statistics.mean(spans):.2f}  max {max(spans):.2f}")


def report(label, sets):
    print("\n" + "=" * 74)
    print(f"COHORT: {label}  (n={len(sets)})")
    print("=" * 74)

    rows = list(sweep_k(sets, K_VALUES, leave_one_out=True))
    best = max(rows, key=lambda r: r[1])
    print(f"  popularity baseline, best K={best[0]}: macro F1={best[1]:.3f} "
          f"(P {best[2]:.3f}, R {best[3]:.3f}, micro {best[4]:.3f})")
    print(f"  popularity with per-actor K=|true set|: macro F1={oracle_k(sets, True):.3f}")

    pop = collections.Counter()
    for s in sets.values():
        pop.update(s)

    print(f"\n  {'seeds':>6} {'actors':>7} {'popularity F1':>14} {'neighbour F1':>13} {'lift':>8}")
    print("  " + "-" * 52)
    for n_seed in [2, 4, 8, 16]:
        nn, base = [], []
        for t in range(TRIALS):
            rng = random.Random(t)
            for name, true in sets.items():
                if len(true) < n_seed + 5:
                    continue
                seeds = set(rng.sample(sorted(true), n_seed))
                rest = true - seeds
                k = len(rest)
                scored = sorted(
                    ((len(seeds & s) / len(seeds | s), n) for n, s in sets.items() if n != name),
                    reverse=True)
                vote = collections.Counter()
                for _, n in scored[:N_NEIGHBOURS]:
                    vote.update(sets[n] - seeds)
                nn.append(f1({x for x, _ in vote.most_common(k)}, rest)[2])
                base.append(f1({x for x, _ in pop.most_common(k + n_seed)} - seeds, rest)[2])
        if nn:
            print(f"  {n_seed:>6} {len(nn)//TRIALS:>7} {statistics.mean(base):>14.3f} "
                  f"{statistics.mean(nn):>13.3f} {statistics.mean(nn)-statistics.mean(base):>+8.3f}")

    names = sorted(sets)
    js = [len(sets[names[i]] & sets[names[j]]) / len(sets[names[i]] | sets[names[j]])
          for i in range(len(names)) for j in range(i + 1, len(names))]
    once = sum(1 for _, n in pop.items() if n == 1)
    print(f"\n  pairwise Jaccard: mean {statistics.mean(js):.3f} median {statistics.median(js):.3f} "
          f"max {max(js):.3f}")
    print(f"  techniques used by exactly one actor: {once}/{len(pop)} "
          f"({100*once/len(pop):.1f}%)")


report(f"campaigns with >={MIN_SET} techniques", camp)
report(f"groups with >={MIN_SET} techniques (for comparison)", grp)

# Cross-check: are campaigns just echoing their parent group?
print("\n" + "=" * 74)
print("CAMPAIGN vs ITS ATTRIBUTED GROUP")
print("=" * 74)
overlaps = []
for c in a.live(CAMPAIGN):
    cs = a.technique_ids_of(c, "direct")
    for r in a.out[c["id"]]:
        if r["relationship_type"] == "attributed-to":
            g = a.by_id[r["target_ref"]]
            gs = a.technique_ids_of(g, "direct")
            if cs and gs:
                overlaps.append((len(cs & gs) / len(cs), c["name"], g["name"], len(cs), len(gs)))
overlaps.sort(reverse=True)
print(f"  {len(overlaps)} campaigns have an attributed group with techniques")
print(f"  share of the campaign's techniques also on the group: "
      f"mean {statistics.mean(o[0] for o in overlaps):.1%}  "
      f"median {statistics.median(o[0] for o in overlaps):.1%}")
print(f"\n  {'campaign':<34} {'group':<18} {'shared':>7}")
for o in overlaps[:5] + overlaps[-3:]:
    print(f"  {o[1][:34]:<34} {o[2][:18]:<18} {o[0]:>6.0%}  ({o[3]} vs {o[4]} techniques)")
