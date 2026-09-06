"""Step 2 - confidence/support correlation and calibration.

DEPLOYABILITY IS THE QUESTION. The hybrid in 20_embed_pooled.py switches to kNN
when logistic-regression confidence falls below a threshold. That only works if
the confidence means something. Three things are checked:

1. CONFIDENCE vs SUPPORT. Does the model's confidence track how much training
   data the label had? If it does, low confidence is a usable proxy for "this
   is a rare label", which is exactly what the fallback needs.

2. CALIBRATION. When the model says 0.70, is it right 70% of the time?
   Reported as a reliability diagram plus expected and maximum calibration
   error (ECE / MCE). An overconfident model makes the threshold meaningless.

3. RISK-COVERAGE. If the system abstains below a confidence threshold, what
   accuracy does it reach at what coverage? For analyst triage, a tool that
   answers 60% of the time at high accuracy beats one that always guesses.
"""
import collections
import json
import os
import warnings

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

import pooled
from embed import embed_texts

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"
LABEL_FIELD = "technique_id"
TRAIN_SET = "C"

cfg = {}
if os.path.exists("artifacts/embed_pooled.json"):
    cfg = json.load(open("artifacts/embed_pooled.json"))
C_VAL = 100.0   # winner on val in 20_embed_pooled.py
K_VAL = 3
TAU = cfg.get(f"{LABEL_FIELD}|{TRAIN_SET}|hybrid", {}).get("tau")

sets, val, test, payload = pooled.build()
tr = sets[TRAIN_SET]
Xtr = embed_texts([r[TEXT_FIELD] for r in tr])
Xte = embed_texts([r[TEXT_FIELD] for r in test])
ytr = [r[LABEL_FIELD] for r in tr]
yte = [r[LABEL_FIELD] for r in test]
support = collections.Counter(ytr)

print(f"fitting logreg (C={C_VAL}) on set {TRAIN_SET}: {len(tr)} examples, "
      f"{len(set(ytr))} labels", flush=True)
lr = LogisticRegression(C=C_VAL, max_iter=5000).fit(Xtr, ytr)
proba = lr.predict_proba(Xte)
classes = np.array(lr.classes_)
pred = classes[proba.argmax(1)]
conf = proba.max(1)
correct = np.array([p == t for p, t in zip(pred, yte)])
print(f"  accuracy {correct.mean():.4f}   mean confidence {conf.mean():.4f}\n")

# ---------- 1. confidence vs support ----------
sup_pred = np.array([support.get(p, 0) for p in pred])
sup_true = np.array([support.get(t, 0) for t in yte])
print("1) CONFIDENCE vs TRAINING SUPPORT")
for name, s in (("support of PREDICTED label", sup_pred),
                ("support of TRUE label", sup_true)):
    r, p = stats.spearmanr(conf, s)
    pr, pp = stats.pearsonr(conf, np.log1p(s))
    print(f"   {name:<28} Spearman {r:>6.3f} (p={p:.1e})   "
          f"Pearson vs log(support) {pr:>6.3f}")
r, p = stats.pointbiserialr(correct.astype(int), conf)
print(f"   confidence vs correctness    point-biserial r = {r:.3f} (p={p:.1e})")

print(f"\n   mean confidence by TRUE-label support bin:")
BINS = [(0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"),
        (10, 24, "10-24"), (25, 10 ** 9, "25+")]
print(f"   {'bin':<8} {'n':>5} {'mean conf':>10} {'accuracy':>9} {'gap':>7}")
for lo, hi, nm in BINS:
    m = (sup_true >= lo) & (sup_true <= hi)
    if m.sum():
        print(f"   {nm:<8} {m.sum():>5} {conf[m].mean():>10.4f} "
              f"{correct[m].mean():>9.4f} {conf[m].mean()-correct[m].mean():>+7.4f}")

# ---------- 2. calibration ----------
print(f"\n2) CALIBRATION (reliability diagram, 10 equal-width bins)")
edges = np.linspace(0, 1, 11)
ece = mce = 0.0
print(f"   {'conf bin':<12} {'n':>5} {'mean conf':>10} {'accuracy':>9} {'gap':>8}")
rows_plot = []
for i in range(10):
    m = (conf >= edges[i]) & (conf < edges[i + 1] if i < 9 else conf <= 1.0)
    if not m.sum():
        continue
    c, acc = conf[m].mean(), correct[m].mean()
    gap = abs(c - acc)
    ece += m.sum() / len(conf) * gap
    mce = max(mce, gap)
    rows_plot.append((c, acc, int(m.sum())))
    print(f"   [{edges[i]:.1f},{edges[i+1]:.1f})  {m.sum():>5} {c:>10.4f} "
          f"{acc:>9.4f} {c-acc:>+8.4f}")
print(f"   ECE {ece:.4f}   MCE {mce:.4f}   "
      f"({'over' if conf.mean() > correct.mean() else 'under'}confident overall "
      f"by {conf.mean()-correct.mean():+.4f})")

# ---------- 3. risk-coverage ----------
print(f"\n3) RISK-COVERAGE (abstain below a confidence threshold)")
order = np.argsort(-conf)
print(f"   {'coverage':>9} {'n answered':>11} {'accuracy':>9} {'threshold':>10}")
for cov in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    k = max(1, int(cov * len(conf)))
    idx = order[:k]
    print(f"   {cov:>8.0%} {k:>11} {correct[idx].mean():>9.4f} "
          f"{conf[idx].min():>10.4f}")

# ---------- 4. is the hybrid deployable? ----------
print(f"\n4) HYBRID FALLBACK CHECK (tau from 20_embed_pooled.py: {TAU})")
kn = KNeighborsClassifier(n_neighbors=K_VAL, metric="cosine",
                          weights="distance").fit(Xtr, ytr)
kpred = kn.predict(Xte)
kcorrect = np.array([p == t for p, t in zip(kpred, yte)])
if TAU is not None:
    low = conf < TAU
    print(f"   examples below tau: {low.sum()} ({100*low.mean():.1f}%)")
    if low.sum():
        print(f"     logreg accuracy on that slice : {correct[low].mean():.4f}")
        print(f"     kNN    accuracy on that slice : {kcorrect[low].mean():.4f}")
        print(f"     -> fallback {'HELPS' if kcorrect[low].mean() > correct[low].mean() else 'HURTS'}")
    high = ~low
    print(f"   examples above tau: {high.sum()} ({100*high.mean():.1f}%)")
    print(f"     logreg accuracy on that slice : {correct[high].mean():.4f}")
    print(f"     kNN    accuracy on that slice : {kcorrect[high].mean():.4f}")
print(f"\n   where does kNN beat logreg, by true-label support?")
print(f"   {'bin':<8} {'n':>5} {'logreg':>8} {'kNN':>8} {'delta':>8}")
for lo, hi, nm in BINS:
    m = (sup_true >= lo) & (sup_true <= hi)
    if m.sum():
        print(f"   {nm:<8} {m.sum():>5} {correct[m].mean():>8.4f} "
              f"{kcorrect[m].mean():>8.4f} {kcorrect[m].mean()-correct[m].mean():>+8.4f}")

# ---------- plot ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    cs, accs, ns = zip(*rows_plot)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax[0].plot(cs, accs, "o-", color="#4a6fa5", label="model")
    ax[0].set_xlabel("mean confidence"); ax[0].set_ylabel("accuracy")
    ax[0].set_title(f"Reliability (ECE={ece:.3f})"); ax[0].legend(); ax[0].grid(alpha=.3)
    covs = np.arange(0.05, 1.001, 0.05)
    ax[1].plot(covs, [correct[order[:max(1, int(c*len(conf)))]].mean() for c in covs],
               color="#a5504a")
    ax[1].set_xlabel("coverage"); ax[1].set_ylabel("accuracy on answered")
    ax[1].set_title("Risk-coverage"); ax[1].grid(alpha=.3)
    xs = [nm for _, _, nm in BINS]
    lg = [correct[(sup_true >= lo) & (sup_true <= hi)].mean() if ((sup_true >= lo) & (sup_true <= hi)).sum() else 0 for lo, hi, _ in BINS]
    kv = [kcorrect[(sup_true >= lo) & (sup_true <= hi)].mean() if ((sup_true >= lo) & (sup_true <= hi)).sum() else 0 for lo, hi, _ in BINS]
    w = 0.38; x = np.arange(len(xs))
    ax[2].bar(x - w/2, lg, w, label="logreg", color="#4a6fa5")
    ax[2].bar(x + w/2, kv, w, label="kNN", color="#7a9a5a")
    ax[2].set_xticks(x); ax[2].set_xticklabels(xs)
    ax[2].set_xlabel("true-label training support"); ax[2].set_ylabel("accuracy")
    ax[2].set_title("Where kNN helps"); ax[2].legend(); ax[2].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig("figures/calibration.png", dpi=130)
    print(f"\n   wrote figures/calibration.png")
except Exception as e:
    print(f"\n   (plot skipped: {e})")

with open("artifacts/calibration.json", "w") as fh:
    json.dump({"train_set": TRAIN_SET, "C": C_VAL, "ece": ece, "mce": mce,
               "accuracy": float(correct.mean()),
               "mean_confidence": float(conf.mean())}, fh, indent=1)
print("wrote artifacts/calibration.json")
