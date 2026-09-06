"""Laptop items 2 + 3 - the OOD 2x2, and OOD sentence-splitting.

ITEM 2: THE 2x2. The OOD result showed tfidf+A (0.3344) BEATING miniLM+C
(0.3015), reversing the in-domain order. But only two of four cells were run,
so the inversion could be representation overfitting (MiniLM is worse OOD) or
pooling amplification (set C is worse OOD) or both. All four cells separate them.

ITEM 3: SENTENCE-SPLITTING. Task A text is 14 words median; OOD is 49. If the
OOD collapse is a LENGTH mismatch, splitting OOD text into sentences and
predicting per sentence should recover much of it - and the headline becomes
"length mismatch", which is far more mundane than "style-fitting".
"""
import json
import re
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

import pooled
from attack import Attack
from dataset import clean
from embed import embed_texts
from metrics import full_report

warnings.filterwarnings("ignore")
TF, LF = "text_masked", "technique_id"

a = Attack()
sets, val, test, payload = pooled.build(a)
ood = json.load(open("artifacts/ood_test.json"))["rows"]
for r in ood:
    r["text_masked"] = clean(r["text"], mask=True)
single = [r for r in ood if len(r["labels_v19"]) == 1]
ys = [r["labels_v19"][0] for r in single]
yt = [r[LF] for r in test]


def vec():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, lowercase=True))


print("ITEM 2 - THE OOD 2x2  (rows = representation, cols = training set)")
print(f"  {'':<10} {'in-domain hF':>26}   {'OOD hF':>22}")
print(f"  {'':<10} {'set A':>12} {'set C':>12}   {'set A':>10} {'set C':>10}")
cells = {}
for rep in ("tfidf", "miniLM"):
    row_id, row_ood = [], []
    for st in ("A", "C"):
        ytr = [r[LF] for r in sets[st]]
        if rep == "tfidf":
            v = vec()
            Xtr = v.fit_transform([r[TF] for r in sets[st]])
            m = LogisticRegression(C=25.0, max_iter=1000).fit(Xtr, ytr)
            pid = list(m.predict(v.transform([r[TF] for r in test])))
            pod = list(m.predict(v.transform([r[TF] for r in single])))
        else:
            Xtr = embed_texts([r[TF] for r in sets[st]], verbose=False)
            m = LogisticRegression(C=100.0, max_iter=5000).fit(Xtr, ytr)
            pid = list(m.predict(embed_texts([r[TF] for r in test], verbose=False)))
            pod = list(m.predict(embed_texts([r[TF] for r in single], verbose=False)))
        hid = full_report(yt, pid)["hF_micro"]
        hod = full_report(ys, pod)["hF_micro"]
        cells[(rep, st)] = (hid, hod)
        row_id.append(hid); row_ood.append(hod)
    print(f"  {rep:<10} {row_id[0]:>12.4f} {row_id[1]:>12.4f}   "
          f"{row_ood[0]:>10.4f} {row_ood[1]:>10.4f}")

print("\n  MAIN EFFECTS on OOD hF:")
rep_eff = ((cells[("miniLM","A")][1] + cells[("miniLM","C")][1])
           - (cells[("tfidf","A")][1] + cells[("tfidf","C")][1])) / 2
set_eff = ((cells[("tfidf","C")][1] + cells[("miniLM","C")][1])
           - (cells[("tfidf","A")][1] + cells[("miniLM","A")][1])) / 2
print(f"    representation (miniLM - tfidf): {rep_eff:+.4f}")
print(f"    training set   (C - A)         : {set_eff:+.4f}")
print(f"  -> the OOD inversion is driven by "
      f"{'REPRESENTATION' if abs(rep_eff) > abs(set_eff) else 'POOLING'}")

print("\nITEM 3 - SENTENCE-SPLITTING ON OOD")
SENT = re.compile(r"(?<=[.!?])\s+")
Xtr = embed_texts([r[TF] for r in sets["C"]], verbose=False)
m = LogisticRegression(C=100.0, max_iter=5000).fit(Xtr, [r[LF] for r in sets["C"]])
classes = np.array(m.classes_)

whole = embed_texts([r[TF] for r in single], verbose=False)
base = full_report(ys, list(m.predict(whole)))
print(f"  whole-document (baseline)     exact {base['exact_acc']:.4f}  "
      f"hF {base['hF_micro']:.4f}")

sents, owner = [], []
for i, r in enumerate(single):
    parts = [p.strip() for p in SENT.split(r[TF]) if len(p.split()) >= 4] or [r[TF]]
    for p in parts:
        sents.append(p); owner.append(i)
print(f"  split into {len(sents)} sentences "
      f"({len(sents)/len(single):.1f} per document, median words "
      f"{int(np.median([len(s.split()) for s in sents]))})")
Xs = embed_texts(sents, verbose=False)
P = m.predict_proba(Xs)
for agg in ("max", "mean"):
    pred = []
    for i in range(len(single)):
        idx = [j for j, o in enumerate(owner) if o == i]
        sc = P[idx].max(0) if agg == "max" else P[idx].mean(0)
        pred.append(classes[sc.argmax()])
    rep = full_report(ys, pred)
    print(f"  sentence-split, {agg:<4} agg      exact {rep['exact_acc']:.4f}  "
          f"hF {rep['hF_micro']:.4f}   ({rep['hF_micro']-base['hF_micro']:+.4f} vs whole)")

id_hf = cells[("miniLM", "C")][0]
print(f"\n  in-domain reference (miniLM+C)  hF {id_hf:.4f}")
print(f"  -> splitting recovers "
      f"{100*max(0,(full_report(ys,pred)['hF_micro']-base['hF_micro']))/(id_hf-base['hF_micro']):.0f}% "
      f"of the in-domain/OOD gap")
