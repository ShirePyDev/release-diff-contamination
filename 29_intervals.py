"""Day 1 - restate every headline number at @697 and attach confidence intervals.

TWO BOOTSTRAPS, and the wider one is reported.

  example bootstrap  resamples test examples independently. Assumes examples
                     are independent, which they are not.
  cluster bootstrap  resamples GROUPS, carrying all of a group's examples
                     together. Test examples are clustered by group (31 groups
                     over 701 examples) and by label, so the naive interval is
                     too narrow.

The strict-cohort number is the one this matters for: at n=73 over 18 labels
it cannot function as a threshold, and the interval is what makes that visible
rather than arguable.
"""
import collections
import json
import warnings

import numpy as np

import pooled
import zeroshot as Z
from attack import Attack
from embed import embed_texts
from metrics import full_report

warnings.filterwarnings("ignore")
TEXT_FIELD, LABEL_FIELD = "text_masked", "technique_id"
N_BOOT = 2000
RNG = np.random.default_rng(0)

a = Attack()
sets, val, test, payload = pooled.build(a)
frozen = Z.load()
held = set(frozen["labels"])
strict = set(frozen["strict_labels"])

test_labels = sorted({r[LABEL_FIELD] for r in test})
all_labels = sorted({a.attack_id(o) for o in a.live("attack-pattern")} - {None})
space = Z.label_space(a, sorted(set(test_labels) | set(all_labels)))


def desc_predict(rows, cands):
    cands = [c for c in cands if c in space]
    L = embed_texts([f"{space[c]['name']}. {space[c]['description']}" for c in cands],
                    verbose=False)
    X = embed_texts([r[TEXT_FIELD] for r in rows], verbose=False)
    return list(np.array(cands)[(X @ L.T).argmax(1)])


def boot(rows, pred, metric="hF_micro", cluster=True):
    """Percentile bootstrap. cluster=True resamples groups, not examples."""
    y = [r[LABEL_FIELD] for r in rows]
    if cluster:
        by_g = collections.defaultdict(list)
        for i, r in enumerate(rows):
            by_g[r.get("group_id", r["rel_id"])].append(i)
        keys = list(by_g)
        draws = []
        for _ in range(N_BOOT):
            pick = RNG.choice(len(keys), len(keys), replace=True)
            idx = [i for k in pick for i in by_g[keys[k]]]
            if not idx:
                continue
            draws.append(full_report([y[i] for i in idx], [pred[i] for i in idx])[metric])
    else:
        n = len(rows)
        draws = []
        for _ in range(N_BOOT):
            idx = RNG.integers(0, n, n)
            draws.append(full_report([y[i] for i in idx], [pred[i] for i in idx])[metric])
    d = np.array(draws)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(d.std())


zs = [r for r in test if r[LABEL_FIELD] in held]
strict_rows = [r for r in test if r[LABEL_FIELD] in strict]
seen = [r for r in test if r[LABEL_FIELD] not in held]

print(f"zero-shot {len(zs)} ex / {len(held)} labels   "
      f"strict {len(strict_rows)} ex / {len(strict)} labels   seen {len(seen)} ex\n")

out = {}
print("=" * 94)
print("HEADLINE NUMBERS WITH INTERVALS  (95% percentile bootstrap, 2000 draws)")
print("=" * 94)
print(f"  {'slice':<10} {'cands':>6} {'metric':<10} {'point':>7}   "
      f"{'95% CI (cluster)':>22}  {'95% CI (example)':>22}")
for slice_name, rows in (("zero-shot", zs), ("strict", strict_rows), ("seen", seen)):
    for cand_name, cands in (("@261", test_labels), ("@697", all_labels)):
        pred = desc_predict(rows, cands)
        rep = full_report([r[LABEL_FIELD] for r in rows], pred)
        for metric in ("hF_micro", "exact_acc"):
            lc, hc, sc = boot(rows, pred, metric, cluster=True)
            le, he, se = boot(rows, pred, metric, cluster=False)
            key = f"desc|{slice_name}|{cand_name}|{metric}"
            out[key] = {"point": rep[metric], "cluster_ci": [lc, hc],
                        "example_ci": [le, he], "n": len(rows)}
            print(f"  {slice_name:<10} {cand_name:>6} {metric:<10} {rep[metric]:>7.4f}   "
                  f"[{lc:>6.4f}, {hc:>6.4f}] ±{(hc-lc)/2:.3f}  "
                  f"[{le:>6.4f}, {he:>6.4f}] ±{(he-le)/2:.3f}")
    print()

print("=" * 94)
print("RESULT 5 - THE SIBLING-EXPLOITATION DROP, WITH AN INTERVAL")
print("=" * 94)
for cand_name, cands in (("@261", test_labels), ("@697", all_labels)):
    pz = desc_predict(zs, cands)
    ps = desc_predict(strict_rows, cands)
    z_pt = full_report([r[LABEL_FIELD] for r in zs], pz)["hF_micro"]
    s_pt = full_report([r[LABEL_FIELD] for r in strict_rows], ps)["hF_micro"]
    # difference of two disjoint slices -> bootstrap each, subtract draws
    yz = [r[LABEL_FIELD] for r in zs]
    ys = [r[LABEL_FIELD] for r in strict_rows]
    dz, ds = [], []
    for _ in range(N_BOOT):
        i1 = RNG.integers(0, len(zs), len(zs))
        i2 = RNG.integers(0, len(strict_rows), len(strict_rows))
        dz.append(full_report([yz[i] for i in i1], [pz[i] for i in i1])["hF_micro"])
        ds.append(full_report([ys[i] for i in i2], [ps[i] for i in i2])["hF_micro"])
    diff = np.array(dz) - np.array(ds)
    lo, hi = np.percentile(diff, 2.5), np.percentile(diff, 97.5)
    frac = s_pt / z_pt
    print(f"  {cand_name}: zero-shot {z_pt:.4f} -> strict {s_pt:.4f}   "
          f"drop {z_pt-s_pt:+.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    print(f"        strict retains {frac:.1%} of zero-shot hF "
          f"-> {1-frac:.0%} of apparent ability is sibling-assisted")
    out[f"result5|{cand_name}"] = {"zs": z_pt, "strict": s_pt,
                                   "drop": z_pt - s_pt, "ci": [float(lo), float(hi)]}

print("\n" + "=" * 94)
print("THE BARS, RESTATED IN THE OPEN SETTING")
print("=" * 94)
p = out["desc|zero-shot|@697|hF_micro"]
s = out["desc|strict|@697|hF_micro"]
print(f"  PRIMARY  hF_micro @697, zero-shot slice (n={p['n']})")
print(f"           {p['point']:.4f}  95% CI [{p['cluster_ci'][0]:.4f}, {p['cluster_ci'][1]:.4f}]")
print(f"           -> an LLM must clear ~{p['cluster_ci'][1]:.2f} to be credible, "
      f"not {p['point']:.2f}")
print(f"  STRICT   hF_micro @697, strict cohort (n={s['n']})")
print(f"           {s['point']:.4f}  95% CI [{s['cluster_ci'][0]:.4f}, {s['cluster_ci'][1]:.4f}]")
print(f"           -> interval width ±{(s['cluster_ci'][1]-s['cluster_ci'][0])/2:.3f}. "
      f"DESCRIPTIVE ONLY. Do not gate on this.")

with open("artifacts/intervals.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("\nwrote artifacts/intervals.json")
