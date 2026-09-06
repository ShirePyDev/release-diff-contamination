"""Day 2 - contamination probe. DGX ONLY. Guarded; refuses to run on a laptop.

    python3 24_contamination_probe.py --model fdtn-ai/Foundation-Sec-8B --i-am-on-a-gpu
    python3 24_contamination_probe.py --model Qwen/Qwen3-8B --i-am-on-a-gpu
    python3 31_compare_models.py        # after both

THE QUESTION
Foundation-Sec-8B is pretrained on 5.1B tokens of cybersecurity text "collected
from public sources on the web". Its card does not name MITRE ATT&CK, but
attack.mitre.org is a public site and the model is benchmarked on CTI-MCQA,
which covers ATT&CK. If it memorised ATT&CK procedure prose, then every score
on an ATT&CK-derived benchmark is partly retrieval, and the LLM comparison this
project was heading toward is void.

WHAT MAKES THIS PROBE SOUND (see exposure.py)
Exposure is established by DIFFING ATT&CK RELEASES, not by trusting date fields
(`modified` is bulk re-stamped and useless). v16.1 shipped 2024-11-12; v17.0
shipped 2025-04-22, twelve days after Foundation-Sec-8B's 2025-04-10 cutoff.
So v16.1 is the last release the model could have crawled.

  SEEN    text identical in v16.1 and v19.2   (13,569 examples)
  UNSEEN  absent from v16.1, new since        ( 3,336 examples)
  CHANGED text differs between them           (   231, excluded as ambiguous)

Both arms are MITRE-authored procedure prose - same corpus, same authors, same
register. Only availability differs. Examples are further matched into PAIRS on
the SAME technique and source type with length within 30%, which removes
technique difficulty as a confound: both members of a pair describe the same
behaviour. 2,374 such pairs exist over 305 techniques, residual length gap 0.84
words.

WHAT CHANGED FROM THE FIRST DRAFT, AND WHY
* The old P1 compared ATT&CK text against external security reports. A
  security-pretrained model plausibly ingested those too, which would deflate
  the signal toward zero and make a null uninterpretable. Replaced by the
  SEEN/UNSEEN split above, and promoted back to primary.
* The old P4 looked for accuracy discontinuities at each model's cutoff. Dead:
  Qwen3-8B was released 2025-05 with no disclosed cutoff, so both models share
  approximately the same boundary and there is no differential in dates to
  find. Qwen3-8B instead serves as a DOMAIN control - if the security-
  specialised model shows a larger SEEN-UNSEEN gap than the general model, the
  gap is attributable to the security corpus.
* Everything is logged PER LABEL so individual contaminated techniques can be
  excluded from later evaluation rather than voiding the whole protocol.
"""
import argparse
import collections
import json
import os
import statistics
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--i-am-on-a-gpu", action="store_true",
                    help="required acknowledgement; refuses to run otherwise")
parser.add_argument("--n-pairs", type=int, default=600, help="pairs for P1")
parser.add_argument("--n-gen", type=int, default=200, help="pairs for P2 (slow)")
parser.add_argument("--n-recall", type=int, default=400, help="pairs for P3")
parser.add_argument("--out", default=None)
parser.add_argument("--smoke", action="store_true",
                    help="pipeline validation with a tiny model: bypasses the GPU "
                         "guard and the bf16 assertion, uses small n. Results are "
                         "MEANINGLESS - this only proves the code paths execute.")
args = parser.parse_args()

if args.smoke:
    # A bug found after the 12-hour download costs another 12 hours. This path
    # exercises every code path - cohorts, pairing, fingerprint, all four probes,
    # the recency controls, artifact serialisation - on a ~5 MB model in seconds.
    print("SMOKE TEST: results are meaningless; validating code paths only.\n")
    args.n_gen = min(args.n_gen, 6)          # generation is the slow path
    args.n_recall = min(args.n_recall, 8)    # n_pairs left free: exercises the
                                             # recency-gradient code at real scale
elif not args.i_am_on_a_gpu:
    sys.exit("REFUSING TO RUN.\n"
             "  Loads an 8B model (~16 GB bf16). Run on the DGX and pass\n"
             "  --i-am-on-a-gpu to acknowledge. See the module docstring.\n"
             "  Expected runtime: ~15 min per model on one A100.")

import re

import torch
import transformers
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

import exposure
import zeroshot as Z

TID = re.compile(r"T\d{4}(?:\.\d{3})?")
PROMPT = ("Give only the MITRE ATT&CK technique ID for this behaviour, "
          "in the form Txxxx or Txxxx.xxx, and nothing else.\n\n{}\n\nID:")

print(f"building exposure cohorts from the version diff ...", flush=True)
cohorts = exposure.build()
pairs = exposure.matched_pairs(cohorts, n=max(args.n_pairs, args.n_gen, args.n_recall))
held = set(Z.load()["labels"])
print(f"  seen {len(cohorts['seen'])}  unseen {len(cohorts['unseen'])}  "
      f"changed {len(cohorts['changed'])} (excluded)")
print(f"  matched pairs available: {len(pairs)}   "
      f"pairs whose technique is in the 70-label holdout: "
      f"{sum(1 for p in pairs if p['unseen']['technique_id'] in held)}")

# The cross-model differential compares NLL between two models. NLL is not
# comparable across precisions or tokenizer versions, so both are pinned and
# RECORDED rather than assumed. No quantisation: it perturbs NLL and would void
# the comparison. 8B in bf16 is ~16 GB, comfortable on a 40 GB A100.
FINGERPRINT = exposure.fingerprint(pairs)
print(f"  pair-set fingerprint: {FINGERPRINT[:16]}...")

print(f"\nloading {args.model} ...", flush=True)
tok = AutoTokenizer.from_pretrained(args.model)
_dtype = torch.float32 if args.smoke else torch.bfloat16
_kw = {"device_map": None if args.smoke else "auto"}
# transformers renamed torch_dtype -> dtype in 4.56.0. Both signatures are
# **kwargs, so the accepted name cannot be detected by inspection - select it by
# version. The dtype ASSERTION below is the real safety net: if the kwarg is ever
# silently ignored, the run fails loudly instead of producing NLL values that are
# not comparable between the two models.
from packaging.version import parse as _v
_kw["dtype" if _v(transformers.__version__) >= _v("4.56.0") else "torch_dtype"] = _dtype
model = AutoModelForCausalLM.from_pretrained(args.model, **_kw).eval()
dev = next(model.parameters()).device
resolved_dtype = str(next(model.parameters()).dtype)
if not args.smoke:
    assert resolved_dtype == "torch.bfloat16", (
        f"expected bf16, model loaded as {resolved_dtype} - NLL would not be "
        f"comparable across models")

import tokenizers, huggingface_hub
try:
    import accelerate
    _acc = accelerate.__version__          # required by device_map="auto"
except ImportError:
    _acc = None
env = {"torch": torch.__version__, "transformers": transformers.__version__,
       "tokenizers": tokenizers.__version__, "accelerate": _acc,
       "huggingface_hub": huggingface_hub.__version__,
       "dtype": resolved_dtype, "device": str(dev),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
print("  " + "  ".join(f"{k}={v}" for k, v in env.items()))

results = {"model": args.model, "env": env, "pair_fingerprint": FINGERPRINT,
           "cohort_sizes": {k: len(v) for k, v in cohorts.items()},
           "n_pairs_available": len(pairs)}


def token_stats(records, label):
    """Tokenisation differs between Llama and Qwen vocabularies. NLL here is
    MEAN per-token cross-entropy (HF's `loss`), so it is not a length proxy -
    but SEEN and UNSEEN must not differ systematically in token count WITHIN a
    model, or the mean is taken over different-shaped denominators."""
    n = [len(tok(r["text"], truncation=True, max_length=512)["input_ids"])
         for r in records]
    d = {"n": len(n), "mean": statistics.mean(n), "median": statistics.median(n),
         "p90": sorted(n)[int(0.9 * len(n))] if n else 0}
    print(f"    {label:<10} tokens mean {d['mean']:>6.1f}  median {d['median']:>4}  "
          f"p90 {d['p90']:>4}  (n={d['n']})")
    return d


def nll(text):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512).to(dev)
    with torch.no_grad():
        return float(model(**ids, labels=ids["input_ids"]).loss)


def continuation_overlap(text):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
    if ids.shape[1] < 20:
        return None
    half = ids.shape[1] // 2
    truth = ids[0, half:].tolist()
    with torch.no_grad():
        gen = model.generate(ids[:, :half].to(dev), max_new_tokens=len(truth),
                             do_sample=False, pad_token_id=tok.eos_token_id)
    got = gen[0, half:].tolist()
    n = min(len(truth), len(got))
    return sum(truth[i] == got[i] for i in range(n)) / n if n else None


def emit_id(text):
    ids = tok(PROMPT.format(text), return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**ids, max_new_tokens=12, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    m = TID.search(tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
    return m.group(0) if m else None


def paired(name, a, b, higher_means_contaminated):
    """Wilcoxon signed-rank on matched pairs. Pairs, so paired test."""
    d = [x - y for x, y in zip(a, b)]
    try:
        stat, p = stats.wilcoxon(d)
    except ValueError:
        stat, p = float("nan"), float("nan")
    print(f"    seen  mean {statistics.mean(a):.4f}   unseen mean {statistics.mean(b):.4f}")
    print(f"    paired delta (seen - unseen) {statistics.mean(d):+.4f}   "
          f"Wilcoxon p = {p:.3e}   n = {len(d)}")
    sig = p < 0.05 and ((statistics.mean(d) > 0) == higher_means_contaminated)
    print(f"    -> {'CONTAMINATION SIGNAL' if sig else 'no signal'}")
    return {"seen_mean": statistics.mean(a), "unseen_mean": statistics.mean(b),
            "delta": statistics.mean(d), "wilcoxon_p": float(p), "n": len(d),
            "signal": bool(sig)}


# ---------------- token distributions ----------------
print(f"\nTOKENISATION under this model's vocabulary", flush=True)
sub = pairs[:args.n_pairs]
results["tokens"] = {"seen": token_stats([p["seen"] for p in sub], "SEEN"),
                     "unseen": token_stats([p["unseen"] for p in sub], "UNSEEN")}

# ---------------- P1 (PRIMARY) ----------------
print(f"\nP1 (PRIMARY) loss differential on matched pairs ...", flush=True)
s_nll = [nll(p["seen"]["text"]) for p in sub]
u_nll = [nll(p["unseen"]["text"]) for p in sub]
print("  lower NLL on SEEN text = the model finds it more familiar")
results["P1"] = paired("P1", s_nll, u_nll, higher_means_contaminated=False)
results["P1"]["per_pair"] = [
    {"seen_rel": p["seen"]["rel_id"], "unseen_rel": p["unseen"]["rel_id"],
     "technique_id": p["unseen"]["technique_id"],
     "seen_year": p["seen"]["created"][:4], "unseen_year": p["unseen"]["created"][:4],
     "seen_nll": a, "unseen_nll": b}
    for p, a, b in zip(sub, s_nll, u_nll)]

# ---------------- P1 RECENCY CONTROLS ----------------
# UNSEEN text is newer than SEEN text by construction (v16.1 is the boundary).
# If NLL declines with recency for reasons unrelated to exposure - style drift,
# vocabulary drift, changing editorial convention - P1's signal is confounded.
# Three controls, because the cohort structure supports different power:
print(f"\nP1-CONTROL recency, three ways", flush=True)

# (a) GRADIENT: SEEN spans 2017-2024 with >1000 examples/year and was FULLY
#     available to both models. Any NLL trend across it is pure drift.
by_year = collections.defaultdict(list)
for p, a in zip(sub, s_nll):
    by_year[p["seen"]["created"][:4]].append(a)
print("  (a) within-SEEN NLL by publication year (all equally exposed):")
xs, ys = [], []
for yr in sorted(by_year):
    v = by_year[yr]
    if len(v) >= 5:
        print(f"      {yr}  n={len(v):>4}  mean NLL {statistics.mean(v):.4f}")
        xs.append(int(yr)); ys.append(statistics.mean(v))
slope = float("nan")
if len(xs) >= 3:
    sl = stats.linregress(xs, ys)
    slope = sl.slope
    print(f"      slope {sl.slope:+.4f} NLL/year  (p={sl.pvalue:.3f}, r2={sl.rvalue**2:.3f})")
    print(f"      -> drift over the ~2yr SEEN-UNSEEN gap would be "
          f"{2*sl.slope:+.4f}; P1 delta is {results['P1']['delta']:+.4f}")
results["P1_recency_gradient"] = {"years": xs, "mean_nll": ys, "slope": slope}

# (b) STRATIFIED BY GAP: if exposure drives the delta it is flat across gaps;
#     if recency drives it, it grows with the gap.
print("  (b) paired delta stratified by year-gap within the pair:")
gaps = collections.defaultdict(list)
for p, a, b in zip(sub, s_nll, u_nll):
    g = int(p["unseen"]["created"][:4]) - int(p["seen"]["created"][:4])
    bucket = "0-1" if g <= 1 else "2-3" if g <= 3 else "4-6" if g <= 6 else "7+"
    gaps[bucket].append(a - b)
strat = {}
for k in ("0-1", "2-3", "4-6", "7+"):
    v = gaps.get(k)
    if v and len(v) >= 5:
        strat[k] = {"n": len(v), "delta": statistics.mean(v)}
        print(f"      gap {k:<4} n={len(v):>4}  delta {statistics.mean(v):+.4f}")
results["P1_by_gap"] = strat

# (c) TIGHT CELL: pairs where both members were published in the same year.
#     Recency is removed by construction. Small n, so corroborating only.
tight = [(p, a, b) for p, a, b in zip(sub, s_nll, u_nll)
         if p["seen"]["created"][:4] == p["unseen"]["created"][:4]]
print(f"  (c) same-year pairs (recency removed by construction): n={len(tight)}")
if len(tight) >= 10:
    results["P1_tight"] = paired("P1-tight", [a for _, a, _ in tight],
                                 [b for _, _, b in tight],
                                 higher_means_contaminated=False)
else:
    results["P1_tight"] = {"skipped": True, "n": len(tight)}

# ---------------- P2 ----------------
print(f"\nP2 verbatim continuation on matched pairs ...", flush=True)
sub2 = pairs[:args.n_gen]
so, uo = [], []
for p in sub2:
    a, b = continuation_overlap(p["seen"]["text"]), continuation_overlap(p["unseen"]["text"])
    if a is not None and b is not None:
        so.append(a)
        uo.append(b)
print("  higher token overlap on SEEN text = memorised surface form")
results["P2"] = paired("P2", so, uo, higher_means_contaminated=True)

# ---------------- P3 ----------------
print(f"\nP3 identifier recall, logged per label ...", flush=True)
sub3 = pairs[:args.n_recall]
per_label = collections.defaultdict(lambda: {"seen_hit": 0, "seen_n": 0,
                                             "unseen_hit": 0, "unseen_n": 0})
sh, uh = [], []
for p in sub3:
    t = p["unseen"]["technique_id"]
    a = emit_id(p["seen"]["text_masked"]) == t
    b = emit_id(p["unseen"]["text_masked"]) == t
    per_label[t]["seen_hit"] += a; per_label[t]["seen_n"] += 1
    per_label[t]["unseen_hit"] += b; per_label[t]["unseen_n"] += 1
    sh.append(float(a)); uh.append(float(b))
print("  higher exact-ID recall on SEEN text = memorised the text->ID mapping")
results["P3"] = paired("P3", sh, uh, higher_means_contaminated=True)
results["P3"]["per_label"] = {k: dict(v) for k, v in per_label.items()}

flagged = sorted(k for k, v in per_label.items()
                 if v["seen_n"] >= 2 and v["seen_hit"] > v["unseen_hit"])
results["P3"]["flagged_labels"] = flagged
print(f"    labels where SEEN recall exceeds UNSEEN recall: {len(flagged)}")
print(f"    of those, in the 70-label holdout: {len(set(flagged) & held)}")

# ---------------- P4: eval-relevant subset ----------------
print(f"\nP4 restricted to the 70 held-out evaluation labels ...", flush=True)
hp = [p for p in pairs if p["unseen"]["technique_id"] in held][:args.n_recall]
if len(hp) >= 20:
    a = [nll(p["seen"]["text"]) for p in hp]
    b = [nll(p["unseen"]["text"]) for p in hp]
    print("  is OUR benchmark specifically contaminated?")
    results["P4"] = paired("P4", a, b, higher_means_contaminated=False)
    results["P4"]["n_labels"] = len({p["unseen"]["technique_id"] for p in hp})
else:
    print(f"  only {len(hp)} matched pairs fall in the holdout - underpowered, skipped")
    results["P4"] = {"skipped": True, "n_pairs": len(hp)}

out = args.out or (f"artifacts/smoke_{args.model.split('/')[-1]}.json" if args.smoke
                   else f"artifacts/contamination_{args.model.split('/')[-1]}.json")
os.makedirs("artifacts", exist_ok=True)
with open(out, "w") as fh:
    json.dump(results, fh, indent=1)
print(f"\nwrote {out}")
print("Run the other model, then: python3 31_compare_models.py")
