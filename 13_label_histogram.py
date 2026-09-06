"""Step 1 - examples per technique. This gates everything downstream.

Two distributions matter, not one:

  n_examples  how many procedure texts carry this label
  n_groups    how many DISTINCT groups contribute those texts

The second one is the gate. Under a group-disjoint split, a technique whose
examples all come from a single group lands entirely on one side of the split.
It can be trained on or tested on, never both. No amount of shuffling fixes it.
"""
import collections
import os
import statistics

from dataset import load_task_a

rows = load_task_a()
n_ex = collections.Counter(r["technique_id"] for r in rows)
n_gr = collections.defaultdict(set)
for r in rows:
    n_gr[r["technique_id"]].add(r["group_id"])
n_gr = {k: len(v) for k, v in n_gr.items()}

print(f"{len(rows)} examples / {len(n_ex)} distinct techniques / "
      f"{len({r['group_id'] for r in rows})} groups\n")

BINS = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 24), (25, 49), (50, 10 ** 9)]


def binname(lo, hi):
    return f"{lo}" if lo == hi else (f"{lo}+" if hi > 10 ** 8 else f"{lo}-{hi}")


print("A) EXAMPLES PER TECHNIQUE")
print(f"  {'bin':>7} {'techniques':>11} {'% of labels':>12} {'examples':>10} {'% of data':>10}")
cum_lab = cum_ex = 0
for lo, hi in BINS:
    labs = [t for t, c in n_ex.items() if lo <= c <= hi]
    ex = sum(n_ex[t] for t in labs)
    cum_lab += len(labs)
    cum_ex += ex
    print(f"  {binname(lo, hi):>7} {len(labs):>11} {100 * len(labs) / len(n_ex):>11.1f}% "
          f"{ex:>10} {100 * ex / len(rows):>9.1f}%")
print(f"  {'TOTAL':>7} {cum_lab:>11} {'':>12} {cum_ex:>10}")

counts = sorted(n_ex.values(), reverse=True)
print(f"\n  min {counts[-1]}  median {statistics.median(counts):.0f}  "
      f"mean {statistics.mean(counts):.1f}  max {counts[0]}")
for k in (10, 25, 50, 100):
    print(f"  top {k:>3} labels hold {100 * sum(counts[:k]) / len(rows):>5.1f}% of all examples")

print("\n  ASCII histogram (log-ish buckets, each # = 5 techniques)")
for lo, hi in BINS:
    n = sum(1 for c in n_ex.values() if lo <= c <= hi)
    print(f"  {binname(lo, hi):>7} | {'#' * max(1, round(n / 5)):<45} {n}")

print("\nB) DISTINCT GROUPS PER TECHNIQUE  <- the split gate")
gb = collections.Counter(n_gr.values())
print(f"  {'groups':>7} {'techniques':>11} {'examples held':>14}")
for g in sorted(gb):
    ex = sum(n_ex[t] for t, v in n_gr.items() if v == g)
    label = f"{g}" if g < 10 else f"{g}"
    print(f"  {label:>7} {gb[g]:>11} {ex:>14}")
    if g >= 12:
        break
single = [t for t, v in n_gr.items() if v == 1]
print(f"\n  techniques confined to ONE group : {len(single)} / {len(n_ex)} "
      f"({100 * len(single) / len(n_ex):.1f}%)")
print(f"  examples they hold               : {sum(n_ex[t] for t in single)} / {len(rows)} "
      f"({100 * sum(n_ex[t] for t in single) / len(rows):.1f}%)")
print(f"  techniques in >=2 groups (splittable): {len(n_ex) - len(single)}")
print(f"  techniques in >=5 groups             : {sum(1 for v in n_gr.values() if v >= 5)}")

print("\nC) DOES ROLLING UP TO PARENT TECHNIQUES HELP?")
p_ex = collections.Counter(r["parent_id"] for r in rows)
p_gr = collections.defaultdict(set)
for r in rows:
    p_gr[r["parent_id"]].add(r["group_id"])
p_single = sum(1 for k, v in p_gr.items() if len(v) == 1)
print(f"  label space           {len(n_ex):>5} sub-technique labels -> {len(p_ex):>5} parent labels")
print(f"  singleton labels      {sum(1 for c in n_ex.values() if c == 1):>5} -> "
      f"{sum(1 for c in p_ex.values() if c == 1):>5}")
print(f"  confined to one group {len(single):>5} -> {p_single:>5}")
print(f"  median examples/label {statistics.median(n_ex.values()):>5.0f} -> "
      f"{statistics.median(p_ex.values()):>5.0f}")

print("\nD) HEAD AND TAIL")
print("  most frequent labels:")
for t, c in n_ex.most_common(8):
    name = next(r["technique_name"] for r in rows if r["technique_id"] == t)
    print(f"    {c:>4} examples  {n_gr[t]:>3} groups  {t:<12} {name[:40]}")
print(f"  {sum(1 for c in n_ex.values() if c == 1)} labels have exactly one example; "
      f"of those, {sum(1 for t, c in n_ex.items() if c == 1 and n_gr[t] == 1)} come from a single group")

# optional PNG
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(list(n_ex.values()), bins=range(1, 60), color="#4a6fa5")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("examples per technique")
    ax[0].set_ylabel("techniques (log)")
    ax[0].set_title(f"Task A label frequency (n={len(rows)}, {len(n_ex)} labels)")
    ax[1].plot(range(1, len(counts) + 1),
               [sum(counts[:i]) / len(rows) for i in range(1, len(counts) + 1)],
               color="#a5504a")
    ax[1].set_xlabel("labels, ranked by frequency")
    ax[1].set_ylabel("cumulative share of examples")
    ax[1].set_title("Label concentration")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("figures/label_histogram.png", dpi=130)
    print("\n  wrote figures/label_histogram.png")
except Exception as e:
    print(f"\n  (plot skipped: {e})")
