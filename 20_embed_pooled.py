"""Step 1 - MiniLM on pooled set C, plus a kNN fallback hybrid.

Two levers that were only ever tested separately:
  representation  frozen MiniLM instead of TF-IDF   (+0.055 frozen-support on A)
  data            pooled set C instead of A          (+0.084 frozen-support)

THE HYBRID. Logistic regression scores 0.0000 on labels with one training
example - it cannot draw a boundary from a single point. Cosine kNN scored
0.1034 there. So: take the logreg prediction unless its confidence falls below
a threshold, and fall back to kNN in that case. The threshold is tuned on val,
never on test.

All macro F1 is averaged over the FIXED test label set (see 18_pooled_tfidf.py).
"""
import collections
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier

import pooled
import split as S
from attack import Attack
from embed import embed_texts
from metrics import full_report, tactics_map

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"
BINS = S.BIN_EDGES

a = Attack()
TACTICS = tactics_map(a)
sets, val, test, payload = pooled.build(a)
support_a = collections.Counter(r["technique_id"] for r in sets["A"])

print("EMBEDDING (frozen MiniLM, inference only)")
E = {}
for name in ("A", "C"):
    E[name] = embed_texts([r[TEXT_FIELD] for r in sets[name]])
Eva = embed_texts([r[TEXT_FIELD] for r in val])
Ete = embed_texts([r[TEXT_FIELD] for r in test])


def macro_over(labels, per_label):
    labs = [l for l in labels if l in per_label and per_label[l][1] > 0]
    return float(np.mean([per_label[l][0] for l in labs])) if labs else float("nan")


def score(name, yte, pred, t_labels, sup_ref, label_field):
    labels_seen = sorted(set(yte) | set(pred))
    _, _, fpl, sup = precision_recall_fscore_support(yte, pred, labels=labels_seen,
                                                     zero_division=0)
    per_label = {l: (fpl[i], sup[i]) for i, l in enumerate(labels_seen)}
    rep = full_report(yte, pred, TACTICS if label_field == "technique_id" else None)
    rep["macro"] = f1_score(yte, pred, labels=t_labels, average="macro", zero_division=0)
    rep["micro"] = f1_score(yte, pred, average="micro", zero_division=0)
    rep["frozen_macro"] = macro_over([l for l in t_labels if sup_ref.get(l, 0) > 0],
                                     per_label)
    print(f"\n  {name}")
    print(f"    full macro {rep['macro']:.4f}  micro {rep['micro']:.4f}  "
          f"frozen-support macro {rep['frozen_macro']:.4f}  hF {rep['hF_micro']:.4f}")
    print(f"    {'frozen bin':<12} {'labels':>7} {'test ex':>8} {'macro F1':>9}")
    for lo, hi, bname in BINS:
        fl = [l for l in t_labels if lo <= sup_ref.get(l, 0) <= hi]
        m = macro_over(fl, per_label)
        n = sum(per_label.get(l, (0, 0))[1] for l in fl)
        print(f"    {bname:<12} {len(fl):>7} {n:>8} "
              f"{(f'{m:.4f}' if m == m else '   -'):>9}")
    return rep


results = {}
for label_field in ("technique_id", "parent_id"):
    yte = [r[label_field] for r in test]
    yva = [r[label_field] for r in val]
    t_labels = sorted(set(yte))
    sup_ref = collections.Counter(r[label_field] for r in sets["A"])
    print(f"\n{'=' * 78}\nLABEL={label_field}\n{'=' * 78}")

    for set_name in ("A", "C"):
        ytr = [r[label_field] for r in sets[set_name]]
        X = E[set_name]

        best_c, best = None, -1
        for c in (1.0, 10.0, 50.0, 100.0):
            m = LogisticRegression(C=c, max_iter=3000).fit(X, ytr)
            f = f1_score(yva, m.predict(Eva), average="macro", zero_division=0)
            if f > best:
                best_c, best = c, f
        lr = LogisticRegression(C=best_c, max_iter=5000).fit(X, ytr)

        best_k, best = None, -1
        for k in (1, 3, 5, 10):
            kn = KNeighborsClassifier(n_neighbors=k, metric="cosine",
                                      weights="distance").fit(X, ytr)
            f = f1_score(yva, kn.predict(Eva), average="macro", zero_division=0)
            if f > best:
                best_k, best = k, f
        kn = KNeighborsClassifier(n_neighbors=best_k, metric="cosine",
                                  weights="distance").fit(X, ytr)

        results[f"{label_field}|{set_name}|logreg"] = score(
            f"set {set_name}  MiniLM + logreg (C={best_c})",
            yte, list(lr.predict(Ete)), t_labels, sup_ref, label_field)
        results[f"{label_field}|{set_name}|knn"] = score(
            f"set {set_name}  MiniLM + kNN (k={best_k})",
            yte, list(kn.predict(Ete)), t_labels, sup_ref, label_field)

        # ---- hybrid: fall back to kNN when logreg is unconfident ----
        pv, pt = lr.predict_proba(Eva), lr.predict_proba(Ete)
        lv, lt = list(lr.classes_[pv.argmax(1)]), list(lr.classes_[pt.argmax(1)])
        kv, kt = list(kn.predict(Eva)), list(kn.predict(Ete))
        cv_conf, ct_conf = pv.max(1), pt.max(1)
        best_tau, best = None, -1
        for tau in np.arange(0.0, 0.85, 0.05):
            blend = [k if c < tau else l for l, k, c in zip(lv, kv, cv_conf)]
            f = f1_score(yva, blend, average="macro", zero_division=0)
            if f > best:
                best_tau, best = float(tau), f
        hyb = [k if c < best_tau else l for l, k, c in zip(lt, kt, ct_conf)]
        n_fb = sum(1 for c in ct_conf if c < best_tau)
        results[f"{label_field}|{set_name}|hybrid"] = score(
            f"set {set_name}  HYBRID logreg->kNN (tau={best_tau:.2f}, "
            f"{n_fb}/{len(hyb)} fell back)",
            yte, hyb, t_labels, sup_ref, label_field)
        results[f"{label_field}|{set_name}|hybrid"]["tau"] = best_tau
        results[f"{label_field}|{set_name}|hybrid"]["n_fallback"] = int(n_fb)

print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
print(f"  {'config':<34} {'macro':>8} {'micro':>8} {'frozen':>8} {'hF':>8}")
for k, v in results.items():
    print(f"  {k:<34} {v['macro']:>8.4f} {v['micro']:>8.4f} "
          f"{v['frozen_macro']:>8.4f} {v['hF_micro']:>8.4f}")
with open("artifacts/embed_pooled.json", "w") as fh:
    json.dump(results, fh, indent=1)
print("\nwrote artifacts/embed_pooled.json")
