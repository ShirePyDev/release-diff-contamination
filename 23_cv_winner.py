"""Step 5 - 5-fold group-disjoint CV on the winning config.

Winner from 20_embed_pooled.py: frozen MiniLM embeddings + logistic regression,
trained on pooled set C. The kNN fallback is dropped - val chose tau=0.00 in
three of four configurations, i.e. "never fall back".

CRITICAL: closure eligibility is RECOMPUTED PER FOLD. Which malware, tools and
campaigns may enter training depends on which groups are held out. Reusing the
frozen split's eligibility here would pool software belonging to the fold's own
test groups into its training set - a silent leak that would inflate every
number in this table.

The TF-IDF set-A baseline is re-run inside the same folds so the comparison is
paired, not cross-referenced from another experiment.
"""
import collections
import json
import statistics
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_union

import split as S
from attack import Attack, GROUP, TECHNIQUE
from dataset import clean, load_task_a
from embed import embed_texts
from metrics import full_report, tactics_map

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"
C_EMB = 100.0
C_TFIDF = 25.0
K = 5
BINS = S.BIN_EDGES

a = Attack()
TACTICS = tactics_map(a)
rows = load_task_a(a)
folds = S.cv_folds(rows, K)
for r in rows:
    r["fold"] = folds[r["group_id"]]

# pre-index every poolable example once; eligibility is applied per fold
pool_src = []
for r in a.rels:
    if r["relationship_type"] != "uses" or not a.edge_is_live(r):
        continue
    if not r["target_ref"].startswith(TECHNIQUE + "--"):
        continue
    src = a.by_id[r["source_ref"]]
    if src["type"] not in ("malware", "tool", "campaign"):
        continue
    text = (r.get("description") or "").strip()
    if not text:
        continue
    tid = a.stix2attack[r["target_ref"]]
    pool_src.append({"src_id": src["id"], "technique_id": tid,
                     "parent_id": tid.split(".")[0],
                     "text_masked": clean(text, mask=True)})
print(f"poolable non-group examples: {len(pool_src)}")

# Embed every text ONCE and index by position; folds then slice the matrix
# instead of re-encoding ~10k texts five times.
all_rows = rows + pool_src
X_ALL = embed_texts([r[TEXT_FIELD] for r in all_rows])
POS = {id(r): i for i, r in enumerate(all_rows)}
print(f"embedded {X_ALL.shape[0]} unique texts once -> {X_ALL.shape}")


def vec():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, lowercase=True))


def evaluate(yte, pred, label_field, sup):
    labs = sorted(set(yte))
    _, _, fpl, sp = precision_recall_fscore_support(yte, pred, labels=sorted(set(yte) | set(pred)),
                                                    zero_division=0)
    pl = {l: (fpl[i], sp[i]) for i, l in enumerate(sorted(set(yte) | set(pred)))}
    rep = full_report(yte, pred, TACTICS if label_field == "technique_id" else None)
    rep["macro_f1"] = f1_score(yte, pred, labels=labs, average="macro", zero_division=0)
    rep["micro_f1"] = f1_score(yte, pred, average="micro", zero_division=0)
    bins = {}
    for lo, hi, nm in BINS:
        fl = [l for l in labs if lo <= sup.get(l, 0) <= hi and pl.get(l, (0, 0))[1] > 0]
        if fl:
            bins[nm] = float(np.mean([pl[l][0] for l in fl]))
    return rep, bins


results = collections.defaultdict(list)
bin_acc = collections.defaultdict(lambda: collections.defaultdict(list))

for label_field in ("technique_id", "parent_id"):
    for f in range(K):
        tr_rows = [r for r in rows if r["fold"] != f]
        te_rows = [r for r in rows if r["fold"] == f]
        # per-fold assignment -> per-fold closure eligibility
        asg = {g: ("test" if fd == f else "train") for g, fd in folds.items()}
        elig = S.closure_eligibility(a, assignment=asg)
        extra = [p for p in pool_src if elig.get(p["src_id"]) == "train"]
        pooled_rows = tr_rows + extra

        ytr_pool = [r[label_field] for r in pooled_rows]
        ytr_a = [r[label_field] for r in tr_rows]
        yte = [r[label_field] for r in te_rows]
        sup_a = collections.Counter(ytr_a)

        Xp = X_ALL[[POS[id(r)] for r in pooled_rows]]
        Xt = X_ALL[[POS[id(r)] for r in te_rows]]
        m = LogisticRegression(C=C_EMB, max_iter=5000).fit(Xp, ytr_pool)
        rep, bins = evaluate(yte, list(m.predict(Xt)), label_field, sup_a)
        results[f"{label_field}|miniLM+C"].append(rep)
        for k, v in bins.items():
            bin_acc[f"{label_field}|miniLM+C"][k].append(v)

        v = vec()
        Xa = v.fit_transform([r[TEXT_FIELD] for r in tr_rows])
        Xb = v.transform([r[TEXT_FIELD] for r in te_rows])
        m2 = LogisticRegression(C=C_TFIDF, max_iter=1000).fit(Xa, ytr_a)
        rep2, bins2 = evaluate(yte, list(m2.predict(Xb)), label_field, sup_a)
        results[f"{label_field}|tfidf+A"].append(rep2)
        for k, val_ in bins2.items():
            bin_acc[f"{label_field}|tfidf+A"][k].append(val_)

        print(f"  [{label_field}] fold {f}: pooled train {len(pooled_rows):>6} "
              f"(+{len(extra)} eligible)  miniLM+C macro {rep['macro_f1']:.4f}  "
              f"tfidf+A macro {rep2['macro_f1']:.4f}", flush=True)

print(f"\n{'=' * 78}\n5-FOLD MEAN +- STD\n{'=' * 78}")
keys = ["macro_f1", "micro_f1", "hF_micro", "hF_macro", "parent_acc"]
for cfg in results:
    print(f"\n  {cfg}")
    for k in keys + (["tactic_jaccard"] if "technique" in cfg else []):
        v = [r[k] for r in results[cfg]]
        print(f"    {k:<16} {statistics.mean(v):.4f} +- "
              f"{statistics.stdev(v) if len(v) > 1 else 0:.4f}")
    print(f"    per-bin macro F1 (mean +- std):")
    for _, _, nm in BINS:
        v = bin_acc[cfg].get(nm)
        if v:
            print(f"      {nm:<12} {statistics.mean(v):.4f} +- "
                  f"{statistics.stdev(v) if len(v) > 1 else 0:.4f}  (n folds={len(v)})")

print(f"\n{'=' * 78}\nPAIRED COMPARISON (same folds)\n{'=' * 78}")
for label_field in ("technique_id", "parent_id"):
    A = [r["macro_f1"] for r in results[f"{label_field}|tfidf+A"]]
    B = [r["macro_f1"] for r in results[f"{label_field}|miniLM+C"]]
    d = [b - a_ for a_, b in zip(A, B)]
    print(f"  {label_field}: tfidf+A {statistics.mean(A):.4f}  ->  "
          f"miniLM+C {statistics.mean(B):.4f}   delta {statistics.mean(d):+.4f} "
          f"+- {statistics.stdev(d) if len(d) > 1 else 0:.4f}  "
          f"(positive in {sum(1 for x in d if x > 0)}/{len(d)} folds)")

with open("artifacts/cv_winner.json", "w") as fh:
    json.dump({k: v for k, v in results.items()}, fh, indent=1, default=float)
print("\nwrote artifacts/cv_winner.json")
