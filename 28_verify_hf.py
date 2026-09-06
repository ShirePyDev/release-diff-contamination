"""Day 1 - hand-verification of the hierarchical F implementation.

CLAIM UNDER TEST: "exact 0.3562 > hF_micro 0.3158 on the strict cohort is
impossible; partial-credit metrics cannot score below exact match."

This script does not argue. It prints, for five strict examples, the truth
ancestors, the prediction ancestors, their intersection, and the per-example
hP/hR/hF; then rebuilds the aggregate by hand and checks it against
metrics.hierarchical_prf, and against the closed form

    hF_micro = 2 * I / (n_pred + n_true)

If the implementation is wrong, the hand-computed aggregate will disagree with
the function. If it is right, the inversion has to be explained by the
composition of the cohort, which the decomposition at the end reports.
"""
import collections
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

import pooled
import zeroshot as Z
from attack import Attack
from embed import embed_texts
from metrics import ancestors, hierarchical_prf, full_report

warnings.filterwarnings("ignore")
TEXT_FIELD, LABEL_FIELD = "text_masked", "technique_id"

a = Attack()
sets, val, test, payload = pooled.build(a)
frozen = Z.load()
held = set(frozen["labels"])
strict = set(frozen["strict_labels"])
strict_rows = [r for r in test if r[LABEL_FIELD] in strict]
test_labels = sorted({r[LABEL_FIELD] for r in test})
space = Z.label_space(a, test_labels)

# reproduce desc[name+desc]@261 exactly as 26_desc_baseline.py did
L = embed_texts([f"{space[c]['name']}. {space[c]['description']}" for c in test_labels],
                verbose=False)
X = embed_texts([r[TEXT_FIELD] for r in strict_rows], verbose=False)
arr = np.array(test_labels)
pred = list(arr[(X @ L.T).argmax(1)])
truth = [r[LABEL_FIELD] for r in strict_rows]

print(f"strict cohort: {len(strict_rows)} examples over {len(strict)} labels\n")
print("=" * 96)
print("FIVE EXAMPLES BY HAND")
print("=" * 96)
shown = 0
for i, (t, p) in enumerate(zip(truth, pred)):
    if shown >= 5:
        break
    at, ap = ancestors(t), ancestors(p)
    inter = at & ap
    hp = len(inter) / len(ap) if ap else 0.0
    hr = len(inter) / len(at) if at else 0.0
    hf = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    print(f"\n[{shown+1}] truth {t:<12} ({a.get(t,'attack-pattern')['name'][:34]})")
    print(f"    pred  {p:<12} ({a.get(p,'attack-pattern')['name'][:34]})")
    print(f"    truth ancestors {sorted(at)}   |anc|={len(at)}")
    print(f"    pred  ancestors {sorted(ap)}   |anc|={len(ap)}")
    print(f"    intersection    {sorted(inter)}   |I|={len(inter)}")
    print(f"    hP {hp:.4f}  hR {hr:.4f}  hF {hf:.4f}   "
          f"exact={'HIT' if t == p else 'miss'}")
    shown += 1

print("\n" + "=" * 96)
print("AGGREGATE, COMPUTED BY HAND")
print("=" * 96)
I = n_pred = n_true = 0
for t, p in zip(truth, pred):
    at, ap = ancestors(t), ancestors(p)
    I += len(at & ap)
    n_pred += len(ap)
    n_true += len(at)
hP, hR = I / n_pred, I / n_true
hF = 2 * hP * hR / (hP + hR)
print(f"  I (total intersection)  {I}")
print(f"  n_pred                  {n_pred}")
print(f"  n_true                  {n_true}")
print(f"  hP = I/n_pred           {hP:.6f}")
print(f"  hR = I/n_true           {hR:.6f}")
print(f"  hF = 2hP·hR/(hP+hR)     {hF:.6f}")
print(f"  closed form 2I/(n_pred+n_true) = {2*I/(n_pred+n_true):.6f}   "
      f"{'AGREES' if abs(hF - 2*I/(n_pred+n_true)) < 1e-12 else 'DISAGREES'}")

fn = hierarchical_prf(truth, pred)
print(f"\n  metrics.hierarchical_prf hF_micro = {fn['hF_micro']:.6f}   "
      f"{'MATCHES hand computation' if abs(fn['hF_micro'] - hF) < 1e-12 else 'MISMATCH - BUG'}")

rep = full_report(truth, pred)
print(f"  exact accuracy      {rep['exact_acc']:.6f}")
print(f"  parent accuracy     {rep['parent_acc']:.6f}")
print(f"  -> partial credit present? "
      f"{'NO (parent_acc == exact)' if abs(rep['parent_acc']-rep['exact_acc']) < 1e-12 else 'YES'}")

print("\n" + "=" * 96)
print("WHY hF < exact HERE: THE DECOMPOSITION")
print("=" * 96)
hits = [(t, p) for t, p in zip(truth, pred) if t == p]
miss = [(t, p) for t, p in zip(truth, pred) if t != p]
A = sum(len(ancestors(t)) for t, _ in hits)
P = sum(len(ancestors(p)) for _, p in miss)
T = sum(len(ancestors(t)) for t, _ in miss)
Xp = sum(len(ancestors(t) & ancestors(p)) for t, p in miss)
print(f"  hits   {len(hits):>3}   sum|anc| = {A:>4}   mean |anc| = {A/len(hits):.3f}")
print(f"  misses {len(miss):>3}   sum|pred anc| = {P:>4}  sum|true anc| = {T:>4}  "
      f"mean = {(P+T)/(2*len(miss)):.3f}")
print(f"  partial credit from misses X = {Xp}")
print(f"\n  exact = {len(hits)}/{len(truth)} = {len(hits)/len(truth):.6f}")
print(f"  hF    = 2({A}+{Xp})/({A}+{P}+{A}+{T}) = {2*(A+Xp)/(2*A+P+T):.6f}")
print(f"\n  With X = {Xp}, hF < exact exactly when X·n < |hits|·|misses|:")
print(f"    X·n = {Xp*len(truth)}      |hits|·|misses| = {len(hits)*len(miss)}   "
      f"-> {'hF < exact' if Xp*len(truth) < len(hits)*len(miss) else 'hF >= exact'}")
print(f"\n  Misses carry {((P+T)/(2*len(miss)))/(A/len(hits)):.3f}x the ancestor mass of hits.")
print(f"  Micro-averaging weights by ancestor-set size, so a cohort with zero")
print(f"  partial credit and coarser-grained hits scores hF below exact. This is")
print(f"  a property of micro-averaged hierarchical F, not a defect.")

print("\n" + "=" * 96)
print("CONTROL: the same computation on the zero-shot slice (partial credit exists)")
print("=" * 96)
zs = [r for r in test if r[LABEL_FIELD] in held]
Xz = embed_texts([r[TEXT_FIELD] for r in zs], verbose=False)
pz = list(arr[(Xz @ L.T).argmax(1)])
tz = [r[LABEL_FIELD] for r in zs]
rz = full_report(tz, pz)
mz = [(t, p) for t, p in zip(tz, pz) if t != p]
Xz_partial = sum(len(ancestors(t) & ancestors(p)) for t, p in mz)
print(f"  exact {rz['exact_acc']:.4f}   parent {rz['parent_acc']:.4f}   "
      f"hF_micro {rz['hF_micro']:.4f}")
print(f"  partial credit from misses X = {Xz_partial}  (strict cohort had {Xp})")
print(f"  -> hF {'>' if rz['hF_micro'] > rz['exact_acc'] else '<'} exact, as expected "
      f"when siblings are reachable")
