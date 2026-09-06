"""Step 5 - risk-coverage threshold provenance.

THE DEFECT. 21_calibration.py produced its risk-coverage table by sorting the
TEST set by confidence and reporting accuracy at each coverage. That is a
descriptive curve, not a deployable one: the thresholds were read off the same
data they are scored on, so both the threshold and the accuracy at it are
optimistic. A deployed system has to pick its threshold before seeing the data
it will run on.

THE FIX. Choose the threshold on VAL to hit a target coverage, then apply that
fixed threshold to TEST and report the coverage and accuracy it ACTUALLY
achieves. The gap between the two tables is the size of the optimism.

Deployment configuration: MiniLM + logreg on the full pooled set C (no zero-shot
holdout - that is a separate experiment).
"""
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

import pooled
from embed import embed_texts

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"
LABEL_FIELD = "technique_id"
TARGETS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

sets, val, test, payload = pooled.build()
tr = sets["C"]
Xtr = embed_texts([r[TEXT_FIELD] for r in tr], verbose=False)
Xva = embed_texts([r[TEXT_FIELD] for r in val], verbose=False)
Xte = embed_texts([r[TEXT_FIELD] for r in test], verbose=False)
ytr = [r[LABEL_FIELD] for r in tr]
yva = [r[LABEL_FIELD] for r in val]
yte = [r[LABEL_FIELD] for r in test]

print(f"fitting on set C ({len(tr)} examples) ...", flush=True)
lr = LogisticRegression(C=100.0, max_iter=5000).fit(Xtr, ytr)

pv, pt = lr.predict_proba(Xva), lr.predict_proba(Xte)
cv, ct = pv.max(1), pt.max(1)
ok_v = np.array([c == t for c, t in zip(lr.classes_[pv.argmax(1)], yva)])
ok_t = np.array([c == t for c, t in zip(lr.classes_[pt.argmax(1)], yte)])
print(f"  val accuracy {ok_v.mean():.4f}   test accuracy {ok_t.mean():.4f}\n")

print("A) THE OLD TABLE - thresholds read off TEST (optimistic, not deployable)")
order = np.argsort(-ct)
oracle = {}
print(f"   {'target cov':>11} {'accuracy':>9} {'threshold':>10}")
for c in TARGETS:
    k = max(1, int(c * len(ct)))
    idx = order[:k]
    oracle[c] = float(ok_t[idx].mean())
    print(f"   {c:>10.0%} {ok_t[idx].mean():>9.4f} {ct[idx].min():>10.4f}")

print("\nB) DEPLOYABLE - threshold chosen on VAL, applied unchanged to TEST")
print(f"   {'target cov':>11} {'tau (val)':>10} {'actual cov':>11} {'accuracy':>9} "
      f"{'vs oracle':>10}")
rows = []
for c in TARGETS:
    tau = float(np.quantile(cv, 1 - c)) if c < 1.0 else 0.0
    m = ct >= tau
    acc = float(ok_t[m].mean()) if m.sum() else float("nan")
    cov = float(m.mean())
    rows.append({"target": c, "tau": tau, "actual_coverage": cov, "accuracy": acc,
                 "oracle_accuracy": oracle[c]})
    print(f"   {c:>10.0%} {tau:>10.4f} {cov:>10.1%} {acc:>9.4f} "
          f"{acc - oracle[c]:>+10.4f}")

gaps = [r["accuracy"] - r["oracle_accuracy"] for r in rows if r["accuracy"] == r["accuracy"]]
covgap = [abs(r["actual_coverage"] - r["target"]) for r in rows]
print(f"\n   mean optimism of the old table : {-np.mean(gaps):+.4f} accuracy")
print(f"   mean |target - actual| coverage : {np.mean(covgap):.3f}")
print(f"   worst coverage miss             : {max(covgap):.3f}")

print("\nC) VERDICT")
mg, worst = float(np.mean(gaps)), min(gaps)
print(f"   val-fitted thresholds transfer with mean accuracy difference "
      f"{mg:+.4f} (worst {worst:+.4f}), coverage within {max(covgap):.3f} of target.")
if mg < -0.01:
    print(f"   Table A was OPTIMISTIC by {-mg:.4f}. Report table B.")
elif abs(mg) <= 0.01:
    print(f"   Table A was NOT meaningfully optimistic here - the thresholds "
          f"transfer cleanly. Report table B anyway, because it is the one whose "
          f"provenance is defensible; the agreement is a finding, not a licence "
          f"to keep reading thresholds off test.")
else:
    print(f"   Table B scores HIGHER than table A ({mg:+.4f}); the val quantiles "
          f"land on a favourable part of the test distribution. Report table B "
          f"and treat the difference as noise, not improvement.")

with open("artifacts/risk_coverage.json", "w") as fh:
    json.dump({"val_accuracy": float(ok_v.mean()), "test_accuracy": float(ok_t.mean()),
               "rows": rows}, fh, indent=1)
print("\nwrote artifacts/risk_coverage.json")
