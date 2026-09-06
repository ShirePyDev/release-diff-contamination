"""Day 1 - out-of-domain evaluation on Security-TTP-Mapping.

WHY THIS MATTERS MORE THAN THE INDUCED ZERO-SHOT SLICE
Every Task A evaluation so far scores MITRE-authored sentences in MITRE's house
style ("X has used Y to do Z"). The induced zero-shot holdout changes which
LABELS are unseen; it does not change the prose. This set is different prose:
`expert` and `derived_procedures` from Security-TTP-Mapping, verified in
16_ood_dataset.py to have ZERO exact or near-duplicate overlap with Task A.
Labels were remapped v12 -> v19.2 by version_map.py.

It is multi-label (up to 18 techniques per row) while Task A is single-label, so:
  PRIMARY   the 485 single-label rows, scored exactly like Task A
  SECONDARY all 678 rows, scored as set prediction at k = |true labels|

Models are trained on full set C (no zero-shot holdout) - this is a
generalisation test, not a zero-shot test.
"""
import collections
import json
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

import pooled
import zeroshot as Z
from attack import Attack
from dataset import clean
from embed import embed_texts
from metrics import ancestors, full_report

warnings.filterwarnings("ignore")
TEXT_FIELD, LABEL_FIELD = "text_masked", "technique_id"

a = Attack()
sets, val, test, payload = pooled.build(a)
ood = json.load(open("artifacts/ood_test.json"))["rows"]
for r in ood:
    r["text_masked"] = clean(r["text"], mask=True)

single = [r for r in ood if len(r["labels_v19"]) == 1]
print(f"OOD rows {len(ood)}  single-label {len(single)}  "
      f"multi-label {len(ood)-len(single)}")
by_sub = collections.Counter(r["subset"] for r in ood)
print(f"  subsets: " + "  ".join(f"{k}={v}" for k, v in by_sub.most_common()))

train_labels = {r[LABEL_FIELD] for r in sets["C"]}
ood_labels = {l for r in ood for l in r["labels_v19"]}
print(f"  OOD labels {len(ood_labels)}, of which {len(ood_labels & train_labels)} "
      f"are in set C's training vocabulary "
      f"({100*len(ood_labels & train_labels)/len(ood_labels):.0f}%)")
in_vocab = [r for r in single if r["labels_v19"][0] in train_labels]
print(f"  single-label rows whose label is trainable: {len(in_vocab)}/{len(single)}\n")

# ---------------- models ----------------
Xtr = embed_texts([r[TEXT_FIELD] for r in sets["C"]], verbose=False)
ytr = [r[LABEL_FIELD] for r in sets["C"]]
lr = LogisticRegression(C=100.0, max_iter=5000).fit(Xtr, ytr)

v = make_union(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                    strip_accents="unicode", lowercase=True),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                    sublinear_tf=True, lowercase=True))
Ta = v.fit_transform([r[TEXT_FIELD] for r in sets["A"]])
tf = LogisticRegression(C=25.0, max_iter=1000).fit(Ta, [r[LABEL_FIELD] for r in sets["A"]])

all_labels = sorted({a.attack_id(o) for o in a.live("attack-pattern")} - {None})
space = Z.label_space(a, all_labels)
cands = [c for c in all_labels if c in space]
L = embed_texts([f"{space[c]['name']}. {space[c]['description']}" for c in cands],
                verbose=False)
arr = np.array(cands)

# ---------------- PRIMARY: single-label ----------------
Xs = embed_texts([r[TEXT_FIELD] for r in single], verbose=False)
ys = [r["labels_v19"][0] for r in single]
preds = {
    "miniLM+C logreg": list(lr.predict(Xs)),
    "tfidf+A logreg": list(tf.predict(v.transform([r[TEXT_FIELD] for r in single]))),
    "desc[name+desc]@697": list(arr[(Xs @ L.T).argmax(1)]),
}

print("=" * 88)
print(f"PRIMARY - {len(single)} SINGLE-LABEL OOD ROWS (scored exactly like Task A)")
print("=" * 88)
print(f"  {'method':<24} {'exact':>7} {'hF_micro':>9} {'hF_macro':>9} {'parent':>8}")
results = {}
for name, p in preds.items():
    rep = full_report(ys, p)
    results[f"single|{name}"] = rep
    print(f"  {name:<24} {rep['exact_acc']:>7.4f} {rep['hF_micro']:>9.4f} "
          f"{rep['hF_macro']:>9.4f} {rep['parent_acc']:>8.4f}")

print(f"\n  reference - the SAME models on the in-domain Task A test set:")
Xt = embed_texts([r[TEXT_FIELD] for r in test], verbose=False)
yt = [r[LABEL_FIELD] for r in test]
for name, p in (("miniLM+C logreg", list(lr.predict(Xt))),
                ("tfidf+A logreg", list(tf.predict(v.transform([r[TEXT_FIELD] for r in test])))),
                ("desc[name+desc]@697", list(arr[(Xt @ L.T).argmax(1)]))):
    rep = full_report(yt, p)
    results[f"indomain|{name}"] = rep
    print(f"  {name:<24} {rep['exact_acc']:>7.4f} {rep['hF_micro']:>9.4f} "
          f"{rep['hF_macro']:>9.4f} {rep['parent_acc']:>8.4f}")

print(f"\n  IN-DOMAIN -> OOD DROP (hF_micro)")
for name in preds:
    d = results[f"indomain|{name}"]["hF_micro"] - results[f"single|{name}"]["hF_micro"]
    print(f"    {name:<24} {results[f'indomain|{name}']['hF_micro']:.4f} -> "
          f"{results[f'single|{name}']['hF_micro']:.4f}   {-d:+.4f}")

# ---------------- SECONDARY: multi-label ----------------
print("\n" + "=" * 88)
print(f"SECONDARY - ALL {len(ood)} ROWS AS SET PREDICTION (k = |true labels|)")
print("=" * 88)
Xa = embed_texts([r[TEXT_FIELD] for r in ood], verbose=False)
Sd = Xa @ L.T
Pl = lr.predict_proba(Xa)
lrc = np.array(lr.classes_)
print(f"  {'method':<24} {'top1 in true':>13} {'set F1@k':>10} {'hier set F1@k':>14}")
for name, scores, classes in (("miniLM+C logreg", Pl, lrc),
                              ("desc[name+desc]@697", Sd, arr)):
    top1 = setf1 = hsetf1 = 0.0
    for i, r in enumerate(ood):
        true = set(r["labels_v19"])
        k = len(true)
        order = np.argsort(-scores[i])[:k]
        pk = set(classes[order])
        top1 += classes[np.argmax(scores[i])] in true
        inter = len(pk & true)
        pr, rc = inter / len(pk), inter / len(true)
        setf1 += 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        at = set().union(*(ancestors(t) for t in true))
        ap = set().union(*(ancestors(t) for t in pk))
        hi = len(at & ap)
        hp, hr = hi / len(ap), hi / len(at)
        hsetf1 += 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    n = len(ood)
    results[f"multi|{name}"] = {"top1_in_true": top1 / n, "set_f1": setf1 / n,
                                "hier_set_f1": hsetf1 / n}
    print(f"  {name:<24} {top1/n:>13.4f} {setf1/n:>10.4f} {hsetf1/n:>14.4f}")

with open("artifacts/ood_eval.json", "w") as fh:
    json.dump(results, fh, indent=1)
print("\nwrote artifacts/ood_eval.json")
