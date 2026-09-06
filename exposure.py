"""Exposure cohorts for contamination probing, built from ATT&CK version history.

THE PROBLEM WITH DATE FIELDS
A relationship's `created` date says when MITRE first published it, but
`modified` is bulk re-stamped on every release - 100% of pre-2025 rows in
v19.2 carry a 2026 `modified` date. So dates cannot tell you whether the TEXT a
model may have crawled is the text you are scoring today.

THE FIX: DIFF THE RELEASES
This repository ships every published bundle. Foundation-Sec-8B's stated
training cutoff is 2025-04-10. ATT&CK v16.1 shipped 2024-11-12; v17.0 shipped
2025-04-22, twelve days AFTER that cutoff. So v16.1 is the last release the
model could possibly have crawled, and comparing v16.1 to v19.2 gives exposure
as ground truth rather than inference:

  SEEN     description present in v16.1 with byte-identical normalised text
           -> the model could have seen exactly this string
  UNSEEN   description absent from v16.1, present in v19.2
           -> published after the last crawlable release; could not have seen it
  CHANGED  present in v16.1 but the text differs
           -> ambiguous, excluded from every probe

Both arms are MITRE-authored ATT&CK procedure prose. Same corpus, same authors,
same register, same generator. The ONLY systematic difference is availability.
That is what makes the loss differential interpretable - the earlier design,
which used external security reports as controls, was confounded because a
security-pretrained model plausibly ingested those too.
"""
from __future__ import annotations

import collections
import hashlib
import os
import random
import re

from attack import Attack, TECHNIQUE, bundle_path
from dataset import clean

PRE_CUTOFF_BUNDLE = bundle_path("16.1")

# release timeline, from each bundle's x-mitre-collection `modified` field
RELEASES = {"16.0": "2024-10-31", "16.1": "2024-11-12", "17.0": "2025-04-22",
            "17.1": "2025-05-06", "18.0": "2025-10-28", "19.2": "2026-08-05"}
MODEL_CUTOFFS = {
    "fdtn-ai/Foundation-Sec-8B": "2025-04-10",   # stated on the model card
    "Qwen/Qwen3-8B": None,                       # undisclosed; released 2025-05
}
WS = re.compile(r"\s+")


def _procedures(attack: Attack) -> dict:
    out = {}
    for r in attack.rels:
        if r["relationship_type"] != "uses":
            continue
        if not r["target_ref"].startswith(TECHNIQUE + "--"):
            continue
        d = (r.get("description") or "").strip()
        if not d:
            continue
        out[r["id"]] = {
            "rel_id": r["id"],                       # stable key -> pair fingerprint
            "created": r["created"][:10],            # publication date -> recency control
            "text": clean(d, mask=False),
            "text_masked": clean(d, mask=True),
            "technique_id": attack.stix2attack.get(r["target_ref"]),
            "source_type": attack.by_id[r["source_ref"]]["type"],
        }
    return out


def norm(t: str) -> str:
    return WS.sub(" ", t).strip().lower()


def build(current: Attack | None = None, old_path: str = PRE_CUTOFF_BUNDLE):
    cur = _procedures(current or Attack())
    old = _procedures(Attack(old_path))
    seen, unseen, changed = [], [], []
    for k, v in cur.items():
        if k not in old:
            unseen.append(v)
        elif norm(v["text"]) == norm(old[k]["text"]):
            seen.append(v)
        else:
            changed.append(v)
    return {"seen": seen, "unseen": unseen, "changed": changed}


def matched_pairs(cohorts: dict, n: int = 400, length_tol: float = 0.3, seed: int = 0):
    """Pair each UNSEEN example with a SEEN example of the SAME technique.

    Matching within technique removes technique difficulty as a confound
    entirely - both arms describe the same behaviour, so any loss or accuracy
    difference is attributable to exposure, not to one cohort being intrinsically
    harder. Source type is matched too, and length within `length_tol`.
    """
    rng = random.Random(seed)
    pool = collections.defaultdict(list)
    for v in cohorts["seen"]:
        pool[(v["technique_id"], v["source_type"])].append(v)
    for k in pool:
        pool[k].sort(key=lambda v: v["text"])

    pairs, used = [], set()
    for u in sorted(cohorts["unseen"], key=lambda v: v["text"]):
        key = (u["technique_id"], u["source_type"])
        nu = len(u["text"].split())
        for cand in pool.get(key, ()):
            if id(cand) in used:
                continue
            nc = len(cand["text"].split())
            if abs(nc - nu) <= max(3, length_tol * nu):
                pairs.append({"unseen": u, "seen": cand})
                used.add(id(cand))
                break
    rng.shuffle(pairs)
    return pairs[:n]


def fingerprint(pairs: list) -> str:
    """SHA256 over the ORDERED (seen rel_id, unseen rel_id) list.

    The cross-model differential D_A - D_B is only meaningful if both runs
    scored the SAME pairs. Selection is deterministic today (fixed seed, fixed
    bundles), but nothing enforced it. Each probe run records this fingerprint
    and 31_compare_models.py refuses to compute the differential unless the two
    fingerprints match - so a changed --n-pairs, a re-shuffle, or a bundle
    update fails loudly instead of silently producing a meaningless number.
    """
    h = hashlib.sha256()
    for p in pairs:
        h.update(p["seen"]["rel_id"].encode())
        h.update(b"|")
        h.update(p["unseen"]["rel_id"].encode())
        h.update(b"\n")
    return h.hexdigest()


def recency_buckets(records: list, n_buckets: int = 6) -> dict:
    """Group records by publication year. Input to the within-SEEN control."""
    out = collections.defaultdict(list)
    for r in records:
        out[r["created"][:4]].append(r)
    return dict(sorted(out.items()))


if __name__ == "__main__":
    import statistics
    c = build()
    print("ATT&CK release timeline: " +
          "  ".join(f"v{k}={v}" for k, v in sorted(RELEASES.items())))
    print(f"Foundation-Sec-8B cutoff {MODEL_CUTOFFS['fdtn-ai/Foundation-Sec-8B']} "
          f"-> last crawlable release v16.1 (v17.0 shipped 12 days later)\n")
    for k in ("seen", "unseen", "changed"):
        v = c[k]
        L = [len(x["text"].split()) for x in v]
        print(f"  {k.upper():<8} n={len(v):>6}  techniques {len({x['technique_id'] for x in v}):>3}  "
              f"words median {statistics.median(L):>3.0f} mean {statistics.mean(L):>5.1f}")
        print(f"           sources {dict(collections.Counter(x['source_type'] for x in v))}")
    p = matched_pairs(c, n=10 ** 9)
    print(f"\n  MATCHED PAIRS (same technique, same source type, length within 30%): {len(p)}")
    if p:
        du = [len(x["unseen"]["text"].split()) for x in p]
        ds = [len(x["seen"]["text"].split()) for x in p]
        print(f"    unseen words mean {statistics.mean(du):.1f}   "
              f"seen words mean {statistics.mean(ds):.1f}  "
              f"(residual length gap {statistics.mean(du)-statistics.mean(ds):+.2f})")
        print(f"    distinct techniques covered: "
              f"{len({x['unseen']['technique_id'] for x in p})}")
        print(f"    pair-set fingerprint: {fingerprint(p)[:16]}...")
    print(f"\n  WITHIN-SEEN RECENCY BUCKETS (the control cohort for P1)")
    rb = recency_buckets(c["seen"])
    for yr, rows in rb.items():
        print(f"    {yr}: {len(rows):>6} examples")
    ru = recency_buckets(c["unseen"])
    print(f"  UNSEEN by year: " + "  ".join(f"{y}={len(v)}" for y, v in ru.items()))
