"""Step 4 - TF-IDF + logistic regression baseline on the frozen split.

Reported deliberately:
  * macro AND micro F1. For single-label multiclass, micro F1 == accuracy.
  * PER FREQUENCY BIN, binned by the label's frequency IN TRAIN. One headline
    number over 498 labels hides that half of them have <5 training examples;
    the bins show where the model actually works and where it cannot.
  * two text variants (group/software names kept vs masked)
  * two label granularities (498 sub-techniques vs 203 parent techniques)
  * a majority-class floor, and a "clean test" excluding the near-duplicate
    contamination measured in step 2, so the headline has context on both sides.

Cost note: this is a few minutes of CPU on a laptop. Vectorisers are fit ONCE
per text variant and reused across the C grid and both label granularities.
"""
import collections
import json
import time
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_union

import split as S
from dataset import load_task_a

warnings.filterwarnings("ignore")

C_GRID = [1.0, 10.0, 25.0]
BINS = [(0, 0, "0 (unseen)"), (1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"),
        (10, 24, "10-24"), (25, 10 ** 9, "25+")]

rows = load_task_a()
payload = S.load()
for r in rows:
    r["split"] = payload["group_to_split"][r["group_id"]]

tr = [r for r in rows if r["split"] == "train"]
va = [r for r in rows if r["split"] == "val"]
te = [r for r in rows if r["split"] == "test"]
print(f"split sha256 {payload['sha256'][:16]}...  "
      f"train {len(tr)} / val {len(va)} / test {len(te)}", flush=True)

nd = json.load(open("artifacts/near_duplicates.json"))
sor = {r["rel_id"]: r["split"] for r in rows}
contaminated = {p["a"] if sor[p["a"]] == "test" else p["b"]
                for p in nd["pairs"]["text_masked"]
                if p["jaccard"] >= 0.9 and {sor[p["a"]], sor[p["b"]]} == {"train", "test"}}
print(f"contaminated test examples (masked J>=0.9 dup in train): {len(contaminated)}",
      flush=True)


def build_vectorizer():
    """Word n-grams catch phrasing; char n-grams catch tool names and spellings."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, lowercase=True),
    )


def evaluate(Xtr, Xva, Xte, label_field, tag):
    ytr = [r[label_field] for r in tr]
    yva = [r[label_field] for r in va]
    yte = [r[label_field] for r in te]

    best_c, best_f1 = None, -1.0
    for c in C_GRID:
        t0 = time.time()
        m = LogisticRegression(C=c, max_iter=400).fit(Xtr, ytr)
        f = f1_score(yva, m.predict(Xva), average="macro", zero_division=0)
        print(f"    C={c:<5} val macro F1 {f:.4f}   ({time.time()-t0:.0f}s)", flush=True)
        if f > best_f1:
            best_c, best_f1 = c, f

    model = LogisticRegression(C=best_c, max_iter=1000).fit(Xtr, ytr)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    classes = list(model.classes_)
    top5 = np.argsort(-proba, axis=1)[:, :5]
    top5_acc = float(np.mean([yte[i] in [classes[j] for j in top5[i]]
                              for i in range(len(yte))]))

    macro = f1_score(yte, pred, average="macro", zero_division=0)
    micro = f1_score(yte, pred, average="micro", zero_division=0)

    keep = [i for i, r in enumerate(te) if r["rel_id"] not in contaminated]
    clean_macro = f1_score([yte[i] for i in keep], [pred[i] for i in keep],
                           average="macro", zero_division=0)
    clean_micro = f1_score([yte[i] for i in keep], [pred[i] for i in keep],
                           average="micro", zero_division=0)
    maj = collections.Counter(ytr).most_common(1)[0][0]
    maj_micro = f1_score(yte, [maj] * len(yte), average="micro", zero_division=0)

    train_freq = collections.Counter(ytr)
    labels = sorted(set(yte) | set(pred))
    _, _, f_per, sup = precision_recall_fscore_support(yte, pred, labels=labels,
                                                       zero_division=0)
    per_label = {lab: (f_per[i], sup[i]) for i, lab in enumerate(labels)}

    print(f"\n  {tag}  C={best_c}  ({len(set(ytr))} train labels, {len(set(yte))} test labels)")
    print(f"    macro F1 {macro:.4f}   micro F1 (=accuracy) {micro:.4f}   "
          f"top-5 acc {top5_acc:.4f}")
    print(f"    clean test (n={len(keep)}, -{len(te)-len(keep)} contaminated): "
          f"macro {clean_macro:.4f}  micro {clean_micro:.4f}")
    print(f"    majority-class floor: micro {maj_micro:.4f}")
    print(f"\n    {'train-freq bin':<14} {'labels':>7} {'test ex':>8} {'macro F1':>9} "
          f"{'accuracy':>9}")
    for lo, hi, name in BINS:
        labs = [l for l in labels if lo <= train_freq.get(l, 0) <= hi and per_label[l][1] > 0]
        if not labs:
            print(f"    {name:<14} {0:>7} {0:>8} {'-':>9} {'-':>9}")
            continue
        idx = [i for i, y in enumerate(yte) if y in set(labs)]
        mf = float(np.mean([per_label[l][0] for l in labs]))
        acc = float(np.mean([yte[i] == pred[i] for i in idx]))
        print(f"    {name:<14} {len(labs):>7} {len(idx):>8} {mf:>9.4f} {acc:>9.4f}")
    return {"macro": macro, "micro": micro, "top5": top5_acc, "C": best_c,
            "clean_macro": clean_macro, "clean_micro": clean_micro,
            "majority_micro": maj_micro}


results = {}
for text_field in ("text", "text_masked"):
    print(f"\n{'=' * 78}\nVECTORISING text_field={text_field}\n{'=' * 78}", flush=True)
    vec = build_vectorizer()
    Xtr = vec.fit_transform([r[text_field] for r in tr])
    Xva = vec.transform([r[text_field] for r in va])
    Xte = vec.transform([r[text_field] for r in te])
    print(f"  features: {Xtr.shape[1]}", flush=True)
    for label_field in ("technique_id", "parent_id"):
        print(f"\n  --- label_field={label_field} ---", flush=True)
        results[f"{text_field}|{label_field}"] = evaluate(Xtr, Xva, Xte, label_field,
                                                          f"{text_field} / {label_field}")

print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
print(f"  {'config':<28} {'macro F1':>9} {'micro F1':>9} {'top-5':>8} {'floor':>8}")
for k, v in results.items():
    print(f"  {k:<28} {v['macro']:>9.4f} {v['micro']:>9.4f} {v['top5']:>8.4f} "
          f"{v['majority_micro']:>8.4f}")
with open("artifacts/baseline_tfidf.json", "w") as fh:
    json.dump({"split_sha256": payload["sha256"], "results": results}, fh, indent=1)
print("\nwrote artifacts/baseline_tfidf.json")
