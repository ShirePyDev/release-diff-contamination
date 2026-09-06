"""Step 5 - frozen sentence embeddings + logistic regression and kNN.

"Frozen" means the encoder is never fine-tuned: it runs in inference mode and
only the classifier head is trained. That keeps this rung on the laptop, and it
isolates one question - how much of the TF-IDF gap is representation rather
than data.

MODEL CHOICE. all-MiniLM-L6-v2 (22.7M params, 384-dim), a general-purpose
encoder. Domain encoders exist (SecureBERT, ATTACK-BERT) and would likely score
higher, but ATTACK-BERT in particular is trained on ATT&CK text and would be
CONTAMINATED against this test set. A general encoder is the honest baseline;
a domain encoder should only be added once its training corpus is checked
against the frozen test split.

Two heads, because they fail differently:
  logreg  one discriminative boundary per class - needs examples per class
  kNN     cosine nearest neighbours - can in principle fire on a class with a
          single training example, which is exactly where logreg scores 0.00

Bins are the FROZEN run-A bins (R8), so these numbers line up with 18's.
"""
import collections
import json
import os
import warnings

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from transformers import AutoModel, AutoTokenizer

import split as S
from attack import Attack
from dataset import load_task_a
from metrics import full_report, tactics_map

warnings.filterwarnings("ignore")

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_FIELD = "text_masked"
CACHE = f"artifacts/emb_{MODEL.split('/')[-1]}_{TEXT_FIELD}.npz"
BINS = S.BIN_EDGES

a = Attack()
TACTICS = tactics_map(a)
rows = load_task_a(a)
payload = S.load()
for r in rows:
    r["split"] = payload["group_to_split"][r["group_id"]]


def embed(texts):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    mod = AutoModel.from_pretrained(MODEL).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True,
                    max_length=256, return_tensors="pt").to(dev)
            h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)                       # mean pooling
            e = torch.nn.functional.normalize(e, dim=1)         # cosine-ready
            out.append(e.cpu().numpy())
    return np.vstack(out).astype(np.float32)


if os.path.exists(CACHE):
    X = np.load(CACHE)["X"]
    print(f"loaded cached embeddings {X.shape} from {CACHE}")
else:
    import time
    t0 = time.time()
    X = embed([r[TEXT_FIELD] for r in rows])
    os.makedirs("artifacts", exist_ok=True)
    np.savez_compressed(CACHE, X=X)
    print(f"embedded {len(rows)} texts -> {X.shape} in {time.time()-t0:.1f}s")

idx = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "val", "test")}
support_a = collections.Counter(rows[i]["technique_id"] for i in idx["train"])


def macro_over(labels, per_label):
    labs = [l for l in labels if l in per_label and per_label[l][1] > 0]
    return float(np.mean([per_label[l][0] for l in labs])) if labs else float("nan")


def report(name, yte, pred, label_field, sup_ref, t_labels):
    labels_seen = sorted(set(yte) | set(pred))
    _, _, fpl, sup = precision_recall_fscore_support(yte, pred, labels=labels_seen,
                                                     zero_division=0)
    per_label = {l: (fpl[i], sup[i]) for i, l in enumerate(labels_seen)}
    rep = full_report(yte, pred, TACTICS if label_field == "technique_id" else None)
    # averaged over the frozen test label set (see 18_pooled_tfidf.py)
    macro = f1_score(yte, pred, labels=t_labels, average="macro", zero_division=0)
    micro = f1_score(yte, pred, average="micro", zero_division=0)
    frozen = macro_over([l for l in t_labels if sup_ref.get(l, 0) > 0], per_label)
    print(f"\n  {name}")
    print(f"    full macro {macro:.4f}   micro {micro:.4f}   "
          f"frozen-support macro {frozen:.4f}")
    print(f"    hF_micro {rep['hF_micro']:.4f}  parent_acc {rep['parent_acc']:.4f}" +
          (f"  tactic_J {rep['tactic_jaccard']:.4f}" if "tactic_jaccard" in rep else ""))
    print(f"    {'frozen bin':<12} {'labels':>7} {'test ex':>8} {'macro F1':>9}")
    for lo, hi, bname in BINS:
        fl = [l for l in t_labels if lo <= sup_ref.get(l, 0) <= hi]
        m = macro_over(fl, per_label)
        n = sum(per_label.get(l, (0, 0))[1] for l in fl)
        print(f"    {bname:<12} {len(fl):>7} {n:>8} "
              f"{(f'{m:.4f}' if m == m else '   -'):>9}")
    return {"macro": macro, "micro": micro, "frozen_macro": frozen, **rep}


results = {}
for label_field in ("technique_id", "parent_id"):
    y = [r[label_field] for r in rows]
    ytr = [y[i] for i in idx["train"]]
    yva = [y[i] for i in idx["val"]]
    yte = [y[i] for i in idx["test"]]
    sup_ref = collections.Counter(ytr)
    t_labels = sorted(set(yte))
    print(f"\n{'=' * 78}\nLABEL={label_field}  ({len(set(ytr))} train labels)\n{'=' * 78}")

    best_c, best = None, -1
    for c in (1.0, 10.0, 50.0, 100.0):
        m = LogisticRegression(C=c, max_iter=3000).fit(X[idx["train"]], ytr)
        f = f1_score(yva, m.predict(X[idx["val"]]), average="macro", zero_division=0)
        if f > best:
            best_c, best = c, f
    m = LogisticRegression(C=best_c, max_iter=5000).fit(X[idx["train"]], ytr)
    results[f"{label_field}|logreg"] = report(
        f"logreg (C={best_c})", yte, list(m.predict(X[idx["test"]])),
        label_field, sup_ref, t_labels)

    best_k, best = None, -1
    for k in (1, 3, 5, 10, 20):
        kn = KNeighborsClassifier(n_neighbors=k, metric="cosine",
                                  weights="distance").fit(X[idx["train"]], ytr)
        f = f1_score(yva, kn.predict(X[idx["val"]]), average="macro", zero_division=0)
        if f > best:
            best_k, best = k, f
    kn = KNeighborsClassifier(n_neighbors=best_k, metric="cosine",
                              weights="distance").fit(X[idx["train"]], ytr)
    results[f"{label_field}|knn"] = report(
        f"kNN (k={best_k}, cosine)", yte, list(kn.predict(X[idx["test"]])),
        label_field, sup_ref, t_labels)

print(f"\n{'=' * 78}\nSUMMARY  (frozen split, frozen bins)\n{'=' * 78}")
print(f"  {'model':<26} {'macro':>8} {'micro':>8} {'frozen macro':>13} {'hF':>8}")
for k, v in results.items():
    print(f"  {k:<26} {v['macro']:>8.4f} {v['micro']:>8.4f} "
          f"{v['frozen_macro']:>13.4f} {v['hF_micro']:>8.4f}")
with open("artifacts/embeddings.json", "w") as fh:
    json.dump({"model": MODEL, "text_field": TEXT_FIELD, "results": results}, fh, indent=1)
print("\nwrote artifacts/embeddings.json")
