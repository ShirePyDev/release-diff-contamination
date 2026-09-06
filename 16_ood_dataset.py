"""Step 5b - load Security-TTP-Mapping as the out-of-domain test set.

Source: https://huggingface.co/datasets/tumeteor/Security-TTP-Mapping
Public, CC licensed, TSV. Cached under .cache/sttm/ (gitignored).

The card states the labels were remapped to ATT&CK v12.0, which is why
version_map.py exists. Everything here is translated to v19.2 before use.

TWO THINGS TO CHECK BEFORE TRUSTING IT AS "OUT OF DOMAIN"
  1. The `procedures` subset appears to be ATT&CK's own procedure examples -
     the same source as Task A. If so it is contaminated, not OOD. Measured
     below by exact and near-duplicate text overlap against Task A.
  2. It is MULTI-LABEL (a row can carry several techniques) while Task A is
     single-label. The cardinality distribution is reported so the evaluation
     protocol can be chosen honestly rather than silently.
"""
import ast
import collections
import csv
import json
import os
import subprocess
import sys

from dataset import load_task_a
from minhash import shingles
from version_map import VersionMap

BASE = ("https://huggingface.co/datasets/tumeteor/Security-TTP-Mapping"
        "/resolve/main/datasets")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "sttm")
SUBSETS = {
    "procedures": ("procedures", "procedure"),
    "derived_procedures": ("derived_procedures", "derived_procedure"),
    "expert": ("expert", "expert"),
    "tram": ("tram", "tram"),
}
SPLITS = ("train", "dev", "test")


def ensure(subset: str, split: str) -> str:
    folder, stem = SUBSETS[subset]
    path = os.path.join(CACHE, f"{stem}_{split}.tsv")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        url = f"{BASE}/{folder}/{stem}_{split}.tsv"
        print(f"  fetching {url}", file=sys.stderr)
        subprocess.run(["curl", "-sL", "-m", "120", "-o", path, url], check=True)
    return path


def read(subset: str, split: str):
    out = []
    with open(ensure(subset, split), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            text = (row.get("text1") or "").strip()
            raw = row.get("labels") or "[]"
            try:
                labels = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                labels = []
            labels = sorted({str(x).strip() for x in labels if str(x).strip()})
            if text and labels:
                out.append({"text": text, "labels": labels,
                            "subset": subset, "split": split})
    return out


data = {s: {sp: read(s, sp) for sp in SPLITS} for s in SUBSETS}

print("A) SIZE AND LABEL SHAPE")
print(f"  {'subset':<20} {'train':>7} {'dev':>7} {'test':>7} {'labels/row':>11} "
      f"{'vocab':>7} {'multi-label rows':>17}")
for s in SUBSETS:
    rows = [r for sp in SPLITS for r in data[s][sp]]
    card = [len(r["labels"]) for r in rows]
    vocab = {l for r in rows for l in r["labels"]}
    multi = sum(1 for c in card if c > 1)
    print(f"  {s:<20} {len(data[s]['train']):>7} {len(data[s]['dev']):>7} "
          f"{len(data[s]['test']):>7} {sum(card)/len(card):>11.2f} {len(vocab):>7} "
          f"{multi:>10} ({100*multi/len(rows):>4.1f}%)")

print("\nB) LABEL VERSION TRANSLATION  v12 -> v19.2")
vm = VersionMap()
print(f"  {'subset':<20} {'vocab':>6} {'unchanged':>10} {'moved':>7} {'renamed':>8} "
      f"{'deprecated':>11} {'unknown':>8}")
translation = {}
for s in SUBSETS:
    rows = [r for sp in SPLITS for r in data[s][sp]]
    vocab = sorted({l for r in rows for l in r["labels"]})
    c = collections.Counter(vm.translate(l)["status"] for l in vocab)
    translation[s] = c
    print(f"  {s:<20} {len(vocab):>6} {c['unchanged']:>10} {c['revoked_to']:>7} "
          f"{c['renamed']:>8} {c['deprecated']:>11} {c['unknown']:>8}")

print("\n  examples of labels that CANNOT be carried to v19.2:")
allvocab = sorted({l for s in SUBSETS for sp in SPLITS
                   for r in data[s][sp] for l in r["labels"]})
bad = [l for l in allvocab if vm.usable(l) is None]
for l in bad[:8]:
    e = vm.translate(l)
    print(f"    {l:<12} status={e['status']:<11} {e['old_name'] or ''}")
print(f"    ... {len(bad)} of {len(allvocab)} distinct labels unusable")

print("\nC) OVERLAP WITH TASK A  (is this really out of domain?)")
task_a = load_task_a()


def norm(t):
    return " ".join(t.lower().split())


ta_exact = {norm(r["text"]) for r in task_a}
ta_shingles = [shingles(r["text"], 5) for r in task_a]
ta_index = collections.defaultdict(set)
for i, sh in enumerate(ta_shingles):
    for g in sh:
        ta_index[g].add(i)

print(f"  {'subset':<20} {'rows':>7} {'exact dup':>11} {'near dup >=0.7':>15} "
      f"{'total contaminated':>19}")
overlap_detail = {}
for s in SUBSETS:
    rows = [r for sp in SPLITS for r in data[s][sp]]
    exact = near = 0
    hits = set()
    for j, r in enumerate(rows):
        n = norm(r["text"])
        if n in ta_exact:
            exact += 1
            hits.add(j)
            continue
        sh = shingles(r["text"], 5)
        cand = collections.Counter()
        for g in sh:
            for i in ta_index.get(g, ()):
                cand[i] += 1
        best = 0.0
        for i, inter in cand.most_common(20):
            u = len(sh) + len(ta_shingles[i]) - inter
            best = max(best, inter / u if u else 0.0)
        if best >= 0.7:
            near += 1
            hits.add(j)
    overlap_detail[s] = hits
    print(f"  {s:<20} {len(rows):>7} {exact:>11} {near:>15} "
          f"{len(hits):>12} ({100*len(hits)/len(rows):>5.1f}%)")

print("\nD) RECOMMENDED OOD TEST SET")
usable_subsets = [s for s in SUBSETS
                  if len(overlap_detail[s]) / max(1, sum(len(data[s][sp]) for sp in SPLITS)) < 0.05]
print(f"  subsets with <5% overlap with Task A: {usable_subsets}")

ood = []
for s in usable_subsets:
    for r in data[s]["test"]:
        mapped = sorted({vm.usable(l) for l in r["labels"]} - {None})
        if mapped:
            ood.append({"text": r["text"], "labels_v12": r["labels"],
                        "labels_v19": mapped, "subset": s})
print(f"  OOD test rows (test splits only, labels remapped to v19.2): {len(ood)}")
card = collections.Counter(len(r["labels_v19"]) for r in ood)
print(f"  labels per row: " + "  ".join(f"{k}:{v}" for k, v in sorted(card.items())))
single = [r for r in ood if len(r["labels_v19"]) == 1]
print(f"  single-label rows (directly comparable to Task A): {len(single)}")
ta_labels = {r["technique_id"] for r in task_a}
cov = {l for r in ood for l in r["labels_v19"]}
print(f"  distinct v19 labels in OOD set: {len(cov)}; "
      f"also present in Task A: {len(cov & ta_labels)}")

os.makedirs("artifacts", exist_ok=True)
with open("artifacts/ood_test.json", "w") as fh:
    json.dump({"source": "tumeteor/Security-TTP-Mapping",
               "label_version": "v12 -> v19.2 via version_map.py",
               "subsets": usable_subsets, "n": len(ood), "rows": ood}, fh, indent=1)
print(f"\n  wrote artifacts/ood_test.json ({len(ood)} rows)")
