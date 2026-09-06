"""Step 4 - train on pooled sets A / B / C, evaluate on the FROZEN test set.

Reporting follows R7/R8 in split.py. Three numbers per run, never one:

  full            macro F1 over all 261 test labels
  frozen-support  macro F1 over the 238 labels that had >=1 RUN-A training
                  example. Coverage is held constant, so a change here is a
                  representation gain and nothing else.
  coverage delta  the 23 labels that had zero run-A support: how many gained
                  support in this run, and what they scored.

Bins are keyed on RUN-A train frequency (R8) so a bin means the same thing in
every run. Own-run bins are printed too, but only for within-run diagnosis.
"""
import collections
import json
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_union

import pooled
import split as S
from attack import Attack
from metrics import full_report, tactics_map

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"
C_FIXED = 25.0
BINS = S.BIN_EDGES

a = Attack()
TACTICS = tactics_map(a)
sets, val, test, payload = pooled.build(a)
support_a = collections.Counter(r["technique_id"] for r in sets["A"])   # R7 reference

test_labels = sorted({r["technique_id"] for r in test})
frozen_cohort = {l for l in test_labels if support_a.get(l, 0) > 0}
zero_cohort = {l for l in test_labels if support_a.get(l, 0) == 0}
print(f"FROZEN TEST: {len(test)} examples, {len(test_labels)} labels")
print(f"  frozen-support cohort (run-A support >0): {len(frozen_cohort)} labels")
print(f"  zero-support cohort:                      {len(zero_cohort)} labels\n")


def vec():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        sublinear_tf=True, lowercase=True),
    )


def macro_over(labels, per_label):
    labs = [l for l in labels if l in per_label and per_label[l][1] > 0]
    return float(np.mean([per_label[l][0] for l in labs])) if labs else float("nan")


results = {}
for label_field in ("technique_id", "parent_id"):
    print(f"{'=' * 78}\nLABEL={label_field}\n{'=' * 78}")
    if label_field == "parent_id":
        sup_ref = collections.Counter(r["parent_id"] for r in sets["A"])
        t_labels = sorted({r["parent_id"] for r in test})
        frozen = {l for l in t_labels if sup_ref.get(l, 0) > 0}
        zero = {l for l in t_labels if sup_ref.get(l, 0) == 0}
    else:
        sup_ref, t_labels, frozen, zero = support_a, test_labels, frozen_cohort, zero_cohort

    for name in ("A", "B", "C"):
        rows = sets[name]
        v = vec()
        Xtr = v.fit_transform([r[TEXT_FIELD] for r in rows])
        Xte = v.transform([r[TEXT_FIELD] for r in test])
        ytr = [r[label_field] for r in rows]
        yte = [r[label_field] for r in test]
        m = LogisticRegression(C=C_FIXED, max_iter=1000).fit(Xtr, ytr)
        pred = list(m.predict(Xte))

        labels_seen = sorted(set(yte) | set(pred))
        _, _, fpl, sup = precision_recall_fscore_support(yte, pred, labels=labels_seen,
                                                         zero_division=0)
        per_label = {l: (fpl[i], sup[i]) for i, l in enumerate(labels_seen)}

        rep = full_report(yte, pred, TACTICS if label_field == "technique_id" else None)
        # Macro is averaged over the FROZEN test label set, not over
        # set(y_true) | set(y_pred). The default would let predicted-but-never-
        # true labels into the denominator, and that denominator differs
        # between A/B/C -- which silently breaks the comparability R6-R8 exist
        # to guarantee.
        full_macro = f1_score(yte, pred, labels=t_labels, average="macro",
                              zero_division=0)
        micro = f1_score(yte, pred, average="micro", zero_division=0)
        frozen_macro = macro_over(frozen, per_label)

        own = collections.Counter(ytr)
        gained = sorted(l for l in zero if own.get(l, 0) > 0)
        gained_macro = macro_over(gained, per_label) if gained else float("nan")

        print(f"\n  SET {name}  ({len(rows)} train examples, {len(set(ytr))} train labels, "
              f"{Xtr.shape[1]} features)")
        print(f"    full           macro {full_macro:.4f}   micro {micro:.4f}")
        print(f"    frozen-support macro {frozen_macro:.4f}   "
              f"({len(frozen)} labels, coverage held constant)")
        print(f"    coverage delta {len(gained):>3} of {len(zero)} zero-support labels "
              f"gained support" + (f", macro {gained_macro:.4f}" if gained else ""))
        print(f"    hierarchical   hF_micro {rep['hF_micro']:.4f}  "
              f"parent_acc {rep['parent_acc']:.4f}" +
              (f"  tactic_J {rep['tactic_jaccard']:.4f}" if 'tactic_jaccard' in rep else ""))

        print(f"    FROZEN BINS (run-A frequency, R8)   |   own-run bins")
        for lo, hi, bname in BINS:
            fl = [l for l in t_labels if lo <= sup_ref.get(l, 0) <= hi]
            ol = [l for l in t_labels if lo <= own.get(l, 0) <= hi]
            fm, om = macro_over(fl, per_label), macro_over(ol, per_label)
            nf = sum(per_label.get(l, (0, 0))[1] for l in fl)
            no = sum(per_label.get(l, (0, 0))[1] for l in ol)
            f_s = f"{fm:.4f}" if fm == fm else "  -   "
            o_s = f"{om:.4f}" if om == om else "  -   "
            print(f"      {bname:<12} {len(fl):>3} lab {nf:>4} ex  {f_s}   |  "
                  f"{len(ol):>3} lab {no:>4} ex  {o_s}")

        results[f"{label_field}|{name}"] = {
            "n_train": len(rows), "full_macro": full_macro, "micro": micro,
            "frozen_macro": frozen_macro, "n_gained": len(gained),
            "gained_macro": None if gained_macro != gained_macro else gained_macro,
            **{k: v for k, v in rep.items()},
        }
    print()

print(f"{'=' * 78}\nSUMMARY\n{'=' * 78}")
print(f"  {'run':<22} {'n_train':>8} {'full macro':>11} {'frozen macro':>13} "
      f"{'micro':>7} {'hF':>7}")
for k, v in results.items():
    print(f"  {k:<22} {v['n_train']:>8} {v['full_macro']:>11.4f} "
          f"{v['frozen_macro']:>13.4f} {v['micro']:>7.4f} {v['hF_micro']:>7.4f}")
with open("artifacts/pooled_tfidf.json", "w") as fh:
    json.dump({"split_sha256": payload["sha256"], "text_field": TEXT_FIELD,
               "C": C_FIXED, "results": results}, fh, indent=1)
print("\nwrote artifacts/pooled_tfidf.json")
