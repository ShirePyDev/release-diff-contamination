"""Day 3 - pull every headline number from the artifacts, for the write-up.

Nothing in the report should rest on recollection. Every figure below is read
from a JSON artifact produced by a numbered script, so each one is traceable to
the run that generated it.
"""
import json, os

def load(n):
    p = f"artifacts/{n}"
    return json.load(open(p)) if os.path.exists(p) else None

print("=" * 78); print("DATASET"); print("=" * 78)
sp = load("split.json")
print(f"  split sha256            {sp['sha256'][:16]}...")
print(f"  groups/train/val/test   {sp['n_groups']} groups, {sp['n_examples']} examples")
zs = load("zeroshot_holdout.json")
print(f"  zero-shot holdout       {zs['sha256'][:16]}...  {zs['n']} labels, "
      f"support capped [{zs['min_train_support']},{zs['max_train_support']}]")
print(f"    zero-shot / seen test {zs['n_zero_shot_test_examples']} / {zs['n_seen_test_examples']}")
print(f"    strict labels/ex      {len(zs['strict_labels'])} / {zs['n_strict_test_examples']}")

print("\n" + "=" * 78); print("BASELINE LADDER (5-fold group-disjoint CV)"); print("=" * 78)
cv = load("cv_winner.json")
if cv:
    import statistics
    for k, v in cv.items():
        m = [r["macro_f1"] for r in v]; hf = [r["hF_micro"] for r in v]
        print(f"  {k:<26} macro {statistics.mean(m):.4f} +- {statistics.stdev(m):.4f}   "
              f"hF {statistics.mean(hf):.4f}")

print("\n" + "=" * 78); print("CALIBRATION / SELECTIVE CLASSIFIER"); print("=" * 78)
cal = load("calibration.json"); rc = load("risk_coverage.json")
print(f"  accuracy {cal['accuracy']:.4f}  mean confidence {cal['mean_confidence']:.4f}  "
      f"ECE {cal['ece']:.4f}  MCE {cal['mce']:.4f}")
for r in rc["rows"]:
    if r["target"] in (0.2, 0.3, 0.5, 0.7, 1.0):
        print(f"    target {r['target']:.0%}  tau {r['tau']:.4f}  actual cov "
              f"{r['actual_coverage']:.1%}  accuracy {r['accuracy']:.4f}")

print("\n" + "=" * 78); print("ZERO-SHOT / RESULT 5"); print("=" * 78)
iv = load("intervals.json")
for k in ("desc|zero-shot|@697|hF_micro", "desc|zero-shot|@697|exact_acc",
          "desc|strict|@697|hF_micro", "desc|strict|@697|exact_acc"):
    d = iv[k]
    print(f"  {k:<34} {d['point']:.4f}  95% CI [{d['cluster_ci'][0]:.4f}, "
          f"{d['cluster_ci'][1]:.4f}]  n={d['n']}")

print("\n" + "=" * 78); print("OUT OF DOMAIN"); print("=" * 78)
oe = load("ood_eval.json")
for k, v in oe.items():
    if k.startswith(("single|", "indomain|")):
        print(f"  {k:<36} exact {v['exact_acc']:.4f}  hF {v['hF_micro']:.4f}")

print("\n" + "=" * 78); print("CONTAMINATION PROBE"); print("=" * 78)
for name in ("Foundation-Sec-8B", "Qwen3-8B"):
    c = load(f"contamination_{name}.json")
    if not c: continue
    print(f"  {name}")
    print(f"    env: {c['env']['dtype']} transformers {c['env']['transformers']} "
          f"tokenizers {c['env']['tokenizers']} on {c['env']['gpu']}")
    print(f"    pair fingerprint {c['pair_fingerprint'][:16]}...")
    for p in ("P1", "P2", "P3", "P4"):
        d = c.get(p, {})
        if d and not d.get("skipped"):
            print(f"    {p}: seen {d['seen_mean']:.4f} unseen {d['unseen_mean']:.4f} "
                  f"delta {d['delta']:+.4f} p={d['wilcoxon_p']:.2e}")
    g = c.get("P1_recency_gradient", {})
    print(f"    recency slope {g.get('slope', float('nan')):+.5f} NLL/yr")
    print(f"    by gap: " + "  ".join(f"{k}:{v['delta']:+.4f}"
                                      for k, v in (c.get("P1_by_gap") or {}).items()))
    print(f"    cohorts: " + str(c["cohort_sizes"]))
