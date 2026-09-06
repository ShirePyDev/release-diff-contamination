"""Step 2 - near-duplicate rate at Jaccard 0.9 / 0.8 / 0.7.

Run on two text variants:
  text         cleaned prose, group and software names intact
  text_masked  group/software names replaced by placeholders

The masked variant is the one that matters for leakage. Two examples that
differ only in the actor's name ("APT28 has used X" / "Turla has used X") are
distinct strings but the same training signal, and they sit in DIFFERENT groups
- so a group-disjoint split puts one in train and one in test.

MinHash is what was asked for. At n=4,628 exact all-pairs Jaccard is also
affordable, so it is computed as ground truth and MinHash is scored against it.
"""
import collections
import json
import os

import numpy as np
from scipy import sparse

from dataset import load_task_a
from minhash import MinHasher, lsh_candidates, shingles

K = 5
NUM_PERM = 128
BANDS = 32
THRESHOLDS = [0.9, 0.8, 0.7]

rows = load_task_a()
n = len(rows)


def exact_jaccard_pairs(docs, thresh_min):
    """All pairs with Jaccard >= thresh_min, computed exactly via sparse dot."""
    vocab = {}
    indptr, indices = [0], []
    for d in docs:
        for s in d:
            indices.append(vocab.setdefault(s, len(vocab)))
        indptr.append(len(indices))
    X = sparse.csr_matrix((np.ones(len(indices), dtype=np.int32), indices, indptr),
                          shape=(len(docs), len(vocab)))
    sizes = np.asarray(X.sum(axis=1)).ravel()
    out = []
    CH = 512
    for start in range(0, len(docs), CH):
        stop = min(start + CH, len(docs))
        inter = (X[start:stop] @ X.T).toarray()
        union = sizes[start:stop, None] + sizes[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        for i in range(stop - start):
            gi = start + i
            jac[i, :gi + 1] = 0.0        # upper triangle only
            for gj in np.nonzero(jac[i] >= thresh_min)[0]:
                out.append((gi, int(gj), float(jac[i, gj])))
    return out


artifacts = {}

for field in ("text", "text_masked"):
    print("=" * 78)
    print(f"TEXT VARIANT: {field}")
    print("=" * 78)
    docs = [shingles(r[field], K) for r in rows]
    sizes = [len(d) for d in docs]
    print(f"  {n} docs, word-{K}-gram shingles: "
          f"min {min(sizes)} median {int(np.median(sizes))} max {max(sizes)}")

    exact = exact_jaccard_pairs(docs, min(THRESHOLDS))
    print(f"  exact pairs with Jaccard >= {min(THRESHOLDS)}: {len(exact)}")

    mh = MinHasher(NUM_PERM, seed=0)
    sigs = mh.signatures(docs)
    cand = lsh_candidates(sigs, BANDS)
    est = {}
    for i, j in cand:
        est[(i, j)] = float((sigs[i] == sigs[j]).mean())
    print(f"  MinHash: {NUM_PERM} perms, {BANDS} bands x {NUM_PERM // BANDS} rows "
          f"-> {len(cand)} candidate pairs")

    print(f"\n  {'thresh':>7} {'exact pairs':>12} {'minhash pairs':>14} {'recall':>8} "
          f"{'precision':>10} {'docs affected':>14} {'rate':>7}")
    for t in THRESHOLDS:
        ex_pairs = {(i, j) for i, j, s in exact if s >= t}
        mh_pairs = {p for p, s in est.items() if s >= t}
        tp = len(ex_pairs & mh_pairs)
        rec = tp / len(ex_pairs) if ex_pairs else float("nan")
        prec = tp / len(mh_pairs) if mh_pairs else float("nan")
        docs_hit = {x for p in ex_pairs for x in p}
        print(f"  {t:>7.1f} {len(ex_pairs):>12} {len(mh_pairs):>14} {rec:>8.3f} "
              f"{prec:>10.3f} {len(docs_hit):>14} {100 * len(docs_hit) / n:>6.1f}%")

    print(f"\n  WHAT THE NEAR-DUPLICATE PAIRS LOOK LIKE (exact Jaccard)")
    print(f"  {'thresh':>7} {'pairs':>7} {'same label':>11} {'diff label':>11} "
          f"{'cross-group':>12} {'clusters':>9} {'largest':>8}")
    for t in THRESHOLDS:
        ep = [(i, j, s) for i, j, s in exact if s >= t]
        same = sum(1 for i, j, _ in ep if rows[i]["technique_id"] == rows[j]["technique_id"])
        cross = sum(1 for i, j, _ in ep if rows[i]["group_id"] != rows[j]["group_id"])
        parent = collections.defaultdict(lambda: -1)

        def find(x, p={}):
            while p.get(x, x) != x:
                x = p[x]
            return x

        p = {}
        def union(x, y):
            rx, ry = x, y
            while p.get(rx, rx) != rx: rx = p[rx]
            while p.get(ry, ry) != ry: ry = p[ry]
            if rx != ry: p[rx] = ry
        for i, j, _ in ep:
            union(i, j)
        comp = collections.defaultdict(list)
        for x in {v for i, j, _ in ep for v in (i, j)}:
            r = x
            while p.get(r, r) != r: r = p[r]
            comp[r].append(x)
        largest = max((len(v) for v in comp.values()), default=0)
        print(f"  {t:>7.1f} {len(ep):>7} {same:>11} {len(ep) - same:>11} "
              f"{cross:>12} {len(comp):>9} {largest:>8}")

    if field == "text_masked":
        print(f"\n  SAMPLE PAIRS AT >= 0.8 (masked)")
        shown = 0
        for i, j, s in sorted(exact, key=lambda x: -x[2]):
            if s < 0.8 or shown >= 4:
                continue
            if rows[i]["group_id"] == rows[j]["group_id"]:
                continue
            print(f"\n   J={s:.2f}  {rows[i]['group_id']}/{rows[i]['technique_id']} vs "
                  f"{rows[j]['group_id']}/{rows[j]['technique_id']}"
                  f"{'  [SAME LABEL]' if rows[i]['technique_id'] == rows[j]['technique_id'] else '  [DIFFERENT LABEL]'}")
            print(f"     A: {rows[i][field][:110]}")
            print(f"     B: {rows[j][field][:110]}")
            shown += 1
    artifacts[field] = [
        {"a": rows[i]["rel_id"], "b": rows[j]["rel_id"], "jaccard": round(s, 4),
         "same_label": rows[i]["technique_id"] == rows[j]["technique_id"],
         "cross_group": rows[i]["group_id"] != rows[j]["group_id"]}
        for i, j, s in exact
    ]
    print()

os.makedirs("artifacts", exist_ok=True)
with open("artifacts/near_duplicates.json", "w") as fh:
    json.dump({"shingle_k": K, "min_threshold": min(THRESHOLDS), "pairs": artifacts},
              fh, indent=1)
print(f"wrote artifacts/near_duplicates.json  "
      f"({len(artifacts['text'])} text pairs, {len(artifacts['text_masked'])} masked pairs)")
