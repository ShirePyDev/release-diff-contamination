"""Steps 1 + 2 - technique-description embedding baseline, hF on both slices.

THE BASELINE. Embed the procedure text and every candidate technique's
ATT&CK name + description with the SAME frozen encoder, and take the nearest
label by cosine. No training at all, so it works identically on held-out labels
- which is the whole point. This is the cheapest thing that can possibly do
zero-shot, and it is the number the pre-registered criterion is about.

WHY hF ON BOTH SLICES. A supervised model has no output unit for a held-out
label, so its EXACT accuracy on the zero-shot slice is 0 by construction. But
hF gives partial credit for landing in the right parent, so a supervised model
that predicts T1055.013 when the answer is the held-out T1055.011 scores 0.5.
That is a real, measurable ability and flat accuracy hides it entirely. Scoring
both slices with hF is what makes the methods comparable.

CANDIDATE SETS. Reported over the 261 test labels and over all 697 live
enterprise techniques. The second is the realistic deployment setting; the
first is the charitable one. Supervised models are restricted to their own
training vocabulary by construction, which EXCLUDES the 70 held-out labels.

LIMITATION, stated rather than hidden: an open-set hybrid needs a confidence
threshold, and it cannot be tuned here - val has the same holdout applied, so
it contains no unseen labels to tune against. The hybrid is therefore reported
across a threshold grid as a descriptive curve, with the best point marked as
an ORACLE upper bound. Fixing this properly needs a second, disjoint label
holdout on the dev side.
"""
import collections
import json
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

import pooled
import split as S
import zeroshot as Z
from attack import Attack
from embed import embed_texts
from metrics import ancestors, full_report

warnings.filterwarnings("ignore")

TEXT_FIELD = "text_masked"
LABEL_FIELD = "technique_id"

a = Attack()
sets, val, test, payload = pooled.build(a)
frozen = Z.load()
held = set(frozen["labels"])
strict = set(frozen.get("strict_labels", []))

trC = Z.apply_holdout(sets["C"], held, LABEL_FIELD)
trA = Z.apply_holdout(sets["A"], held, LABEL_FIELD)
va = Z.apply_holdout(val, held, LABEL_FIELD)
zs = [r for r in test if r[LABEL_FIELD] in held]
seen = [r for r in test if r[LABEL_FIELD] not in held]
strict_rows = [r for r in test if r[LABEL_FIELD] in strict]
print(f"holdout {frozen['sha256'][:16]}...  {len(held)} labels")
print(f"  zero-shot {len(zs)}   seen {len(seen)}   strict {len(strict_rows)} "
      f"({len(strict)} labels)")
Z.assert_zero_support(held, trC, va, test, LABEL_FIELD, verbose=False)
print("  H2/H3 assertions pass\n")

# ---------------- label-side text ----------------
test_labels = sorted({r[LABEL_FIELD] for r in test})
all_labels = sorted({a.attack_id(o) for o in a.live("attack-pattern")} - {None})
space = Z.label_space(a, sorted(set(test_labels) | set(all_labels)))

VARIANTS = {
    "name": lambda d: d["name"],
    "name+desc": lambda d: f"{d['name']}. {d['description']}",
    "name+tactic+desc": lambda d: (f"{d['name']}. Tactics: "
                                   f"{', '.join(d['tactics'])}. {d['description']}"),
}

Xzs = embed_texts([r[TEXT_FIELD] for r in zs], verbose=False)
Xseen = embed_texts([r[TEXT_FIELD] for r in seen], verbose=False)
Xstrict = embed_texts([r[TEXT_FIELD] for r in strict_rows], verbose=False)


def score_slice(name, rows, pred):
    y = [r[LABEL_FIELD] for r in rows]
    rep = full_report(y, pred)
    return {"n": len(rows), "exact": rep["exact_acc"], "hF_micro": rep["hF_micro"],
            "hF_macro": rep["hF_macro"], "parent_acc": rep["parent_acc"]}


results = collections.defaultdict(dict)

print("=" * 88)
print("1) TECHNIQUE-DESCRIPTION EMBEDDING BASELINE (no training)")
print("=" * 88)
for cand_name, cands in (("261 test labels", test_labels),
                         ("697 live techniques", all_labels)):
    cands = [c for c in cands if c in space]
    for vname, fmt in VARIANTS.items():
        L = embed_texts([fmt(space[c]) for c in cands], verbose=False)
        arr = np.array(cands)
        out = {}
        for sl, rows, X in (("zero-shot", zs, Xzs), ("seen", seen, Xseen),
                            ("strict", strict_rows, Xstrict)):
            pred = list(arr[(X @ L.T).argmax(1)])
            out[sl] = score_slice(sl, rows, pred)
        key = f"desc[{vname}]@{cand_name}"
        results[key] = out
        print(f"\n  {key}")
        print(f"    {'slice':<11} {'n':>5} {'exact':>7} {'hF_micro':>9} "
              f"{'hF_macro':>9} {'parent':>7}")
        for sl in ("zero-shot", "seen", "strict"):
            d = out[sl]
            print(f"    {sl:<11} {d['n']:>5} {d['exact']:>7.4f} {d['hF_micro']:>9.4f} "
                  f"{d['hF_macro']:>9.4f} {d['parent_acc']:>7.4f}")

print("\n" + "=" * 88)
print("2) SUPERVISED METHODS (trained WITHOUT the held-out labels)")
print("=" * 88)


def add_supervised(key, pred_zs, pred_seen, pred_strict):
    out = {"zero-shot": score_slice("zs", zs, pred_zs),
           "seen": score_slice("seen", seen, pred_seen),
           "strict": score_slice("strict", strict_rows, pred_strict)}
    results[key] = out
    print(f"\n  {key}")
    print(f"    {'slice':<11} {'n':>5} {'exact':>7} {'hF_micro':>9} "
          f"{'hF_macro':>9} {'parent':>7}")
    for sl in ("zero-shot", "seen", "strict"):
        d = out[sl]
        print(f"    {sl:<11} {d['n']:>5} {d['exact']:>7.4f} {d['hF_micro']:>9.4f} "
              f"{d['hF_macro']:>9.4f} {d['parent_acc']:>7.4f}")
    return out


XtrC = embed_texts([r[TEXT_FIELD] for r in trC], verbose=False)
lr = LogisticRegression(C=100.0, max_iter=5000).fit(XtrC, [r[LABEL_FIELD] for r in trC])
sup = add_supervised("miniLM+C(holdout) logreg",
                     list(lr.predict(Xzs)), list(lr.predict(Xseen)), list(lr.predict(Xstrict)))

v = make_union(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                    strip_accents="unicode", lowercase=True),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                    sublinear_tf=True, lowercase=True))
Ta = v.fit_transform([r[TEXT_FIELD] for r in trA])
tf = LogisticRegression(C=25.0, max_iter=1000).fit(Ta, [r[LABEL_FIELD] for r in trA])
add_supervised("tfidf+A(holdout) logreg",
               list(tf.predict(v.transform([r[TEXT_FIELD] for r in zs]))),
               list(tf.predict(v.transform([r[TEXT_FIELD] for r in seen]))),
               list(tf.predict(v.transform([r[TEXT_FIELD] for r in strict_rows]))))

print("\n" + "=" * 88)
print("3) OPEN-SET HYBRID (threshold NOT tuned - descriptive curve + oracle point)")
print("=" * 88)
L = embed_texts([f"{space[c]['name']}. {space[c]['description']}" for c in test_labels],
                verbose=False)
arr = np.array(test_labels)
best = None
print(f"  {'tau':>5} {'zs hF':>8} {'seen hF':>8} {'overall hF':>11} {'% routed to desc':>17}")
for tau in np.arange(0.0, 1.01, 0.1):
    rowsets, preds = [], []
    for rows, X in ((zs, Xzs), (seen, Xseen)):
        p = lr.predict_proba(X)
        conf = p.max(1)
        sup_pred = lr.classes_[p.argmax(1)]
        desc_pred = arr[(X @ L.T).argmax(1)]
        preds.append([d if c < tau else s for s, d, c in zip(sup_pred, desc_pred, conf)])
        rowsets.append(rows)
    zf = full_report([r[LABEL_FIELD] for r in rowsets[0]], preds[0])["hF_micro"]
    sf = full_report([r[LABEL_FIELD] for r in rowsets[1]], preds[1])["hF_micro"]
    allrows = rowsets[0] + rowsets[1]
    af = full_report([r[LABEL_FIELD] for r in allrows], preds[0] + preds[1])["hF_micro"]
    pr = lr.predict_proba(np.vstack([Xzs, Xseen])).max(1)
    routed = 100 * float((pr < tau).mean())
    print(f"  {tau:>5.1f} {zf:>8.4f} {sf:>8.4f} {af:>11.4f} {routed:>16.1f}%")
    if best is None or af > best[1]:
        best = (float(tau), af, zf, sf)
print(f"  ORACLE best tau={best[0]:.1f}: overall hF {best[1]:.4f} "
      f"(zs {best[2]:.4f}, seen {best[3]:.4f})  <- upper bound, not achievable without tuning")

with open("artifacts/desc_baseline.json", "w") as fh:
    json.dump({"holdout_sha256": frozen["sha256"], "results": dict(results),
               "hybrid_oracle": {"tau": best[0], "overall_hF": best[1]}}, fh, indent=1)
print("\nwrote artifacts/desc_baseline.json")
