"""Step 1 - 5-fold group-disjoint CV on TF-IDF + logistic regression.

This is the comparison baseline everything later is measured against, so it
reports mean +- std across folds, not a single number from a single split.

Binning note: within CV, each fold has its OWN training set, so a label's
support genuinely differs per fold. Bins here are keyed on the fold's own train
frequency - that is the honest choice for this experiment. The FROZEN bin key
(R8 in split.py) is for comparing runs A/B/C on the SAME split, a different
comparison; 18_pooled_tfidf.py uses that one.

C is fixed at the value selected on val in 15_baseline_tfidf.py rather than
re-tuned inside every fold. Re-tuning per fold would need a nested split and
would triple the runtime for a baseline whose job is to be a stable reference.
"""
import collections
import json
import statistics
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_union

import split as S
from attack import Attack
from dataset import load_task_a
from metrics import full_report, tactics_map

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"     # won in step 4, and cannot use actor-name shortcuts
C_FIXED = 25.0
K = 5

a = Attack()
TACTICS = tactics_map(a)
rows = load_task_a(a)
folds = S.cv_folds(rows, K)
for r in rows:
    r["fold"] = folds[r["group_id"]]

print(f"5-fold group-disjoint CV   text={TEXT_FIELD}  C={C_FIXED}")
for f in range(K):
    te = [r for r in rows if r["fold"] == f]
    n_groups = len({r["group_id"] for r in te})
    print(f"  fold {f}: test {len(te):>4} examples / {n_groups} groups")


def vec():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, lowercase=True),
    )


BINS = [(0, 0, "0 (unseen)"), (1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"),
        (10, 24, "10-24"), (25, 10 ** 9, "25+")]

out = {}
for label_field in ("technique_id", "parent_id"):
    per_fold = []
    per_bin = collections.defaultdict(list)
    per_bin_n = collections.defaultdict(list)
    for f in range(K):
        tr = [r for r in rows if r["fold"] != f]
        te = [r for r in rows if r["fold"] == f]
        v = vec()
        Xtr = v.fit_transform([r[TEXT_FIELD] for r in tr])
        Xte = v.transform([r[TEXT_FIELD] for r in te])
        ytr = [r[label_field] for r in tr]
        yte = [r[label_field] for r in te]
        m = LogisticRegression(C=C_FIXED, max_iter=1000).fit(Xtr, ytr)
        pred = list(m.predict(Xte))

        rep = full_report(yte, pred, TACTICS if label_field == "technique_id" else None)
        # macro over the fold's TRUE label set, so predicted-only labels do not
        # inflate the denominator (same convention as 18/19)
        rep["macro_f1"] = f1_score(yte, pred, labels=sorted(set(yte)),
                                   average="macro", zero_division=0)
        rep["micro_f1"] = f1_score(yte, pred, average="micro", zero_division=0)
        per_fold.append(rep)

        freq = collections.Counter(ytr)
        labels = sorted(set(yte) | set(pred))
        from sklearn.metrics import precision_recall_fscore_support
        _, _, fpl, sup = precision_recall_fscore_support(yte, pred, labels=labels,
                                                         zero_division=0)
        pl = {l: (fpl[i], sup[i]) for i, l in enumerate(labels)}
        for lo, hi, name in BINS:
            labs = [l for l in labels if lo <= freq.get(l, 0) <= hi and pl[l][1] > 0]
            if labs:
                per_bin[name].append(float(np.mean([pl[l][0] for l in labs])))
                per_bin_n[name].append(sum(pl[l][1] for l in labs))
        print(f"  [{label_field}] fold {f}: macro {rep['macro_f1']:.4f} "
              f"micro {rep['micro_f1']:.4f} hF {rep['hF_micro']:.4f}", flush=True)

    def ms(key):
        v = [r[key] for r in per_fold]
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

    print(f"\n{'=' * 74}\n{label_field}  -  5-fold mean +- std\n{'=' * 74}")
    keys = ["macro_f1", "micro_f1", "exact_acc", "parent_acc",
            "hF_micro", "hF_macro", "hP", "hR"]
    if label_field == "technique_id":
        keys.append("tactic_jaccard")
    for k in keys:
        mu, sd = ms(k)
        print(f"  {k:<16} {mu:.4f} +- {sd:.4f}")

    print(f"\n  PER TRAIN-FREQUENCY BIN (macro F1, mean +- std over folds)")
    print(f"  {'bin':<12} {'folds':>6} {'test ex/fold':>13} {'macro F1':>18}")
    for _, _, name in BINS:
        if name not in per_bin:
            print(f"  {name:<12} {0:>6} {'-':>13} {'-':>18}")
            continue
        v = per_bin[name]
        mu = statistics.mean(v)
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        print(f"  {name:<12} {len(v):>6} {statistics.mean(per_bin_n[name]):>13.0f} "
              f"{mu:>10.4f} +- {sd:.4f}")
    out[label_field] = {"folds": per_fold,
                        "bins": {k: v for k, v in per_bin.items()}}
    print()

with open("artifacts/cv_tfidf.json", "w") as fh:
    json.dump({"text_field": TEXT_FIELD, "C": C_FIXED, "k": K, "results": out}, fh, indent=1)
print("wrote artifacts/cv_tfidf.json")
