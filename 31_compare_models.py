"""Cross-model contamination comparison. Laptop work, after both probes.

WHY THE DIFFERENTIAL IS THE HEADLINE, NOT TWO SEPARATE p-VALUES
Foundation-Sec-8B is Llama-architecture; Qwen3-8B has a different tokenizer and
a different pretraining mix. Their absolute NLLs are not comparable - the same
sentence becomes a different number of tokens under each vocabulary, and each
model sits at a different point on its own loss scale.

What IS comparable is each model's OWN seen-minus-unseen delta, and then the
difference between those deltas:

    D_security - D_general

Tokenizer and scale effects are within-model and largely cancel. Qwen3-8B was
released 2025-05 with no disclosed cutoff, so it shares approximately the same
boundary as Foundation-Sec-8B; it therefore cannot serve as a temporal control,
but it is a clean DOMAIN control. A gap present in both models reflects
something about the text (recency, style drift). A gap present only, or much
more strongly, in the security-pretrained model is attributable to its 5.1B
token security corpus.

The differential gets a PAIRED BOOTSTRAP CI: both models scored the identical
pairs, so resampling pairs (not models) is the correct resampling unit and is
far more powerful than treating the two runs as independent samples.
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", default="artifacts/contamination_*.json",
                help="glob for probe artifacts (use artifacts/smoke_*.json to "
                     "validate this script's logic without the 8B runs)")
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--security-model", default=None,
                help="substring identifying the domain-pretrained model. Default "
                     "matches Foundation-Sec. The differential's SIGN depends on "
                     "which run is which, so this is never guessed silently.")
cli = ap.parse_args()
N_BOOT = cli.n_boot
RNG = np.random.default_rng(0)

files = sorted(glob.glob(cli.pattern))
if len(files) < 2:
    raise SystemExit(f"need both probe outputs; found {files}")
runs = {os.path.basename(f).replace("contamination_", "").replace(".json", ""):
        json.load(open(f)) for f in files}

# ---- provenance: refuse to compare runs that did not score the same pairs ----
print("PROVENANCE")
fps = {}
for name, r in runs.items():
    env = r.get("env", {})
    fps[name] = r.get("pair_fingerprint")
    print(f"  {name}")
    print(f"    pairs {fps[name][:16] if fps[name] else 'MISSING'}...  "
          f"dtype {env.get('dtype')}  transformers {env.get('transformers')}  "
          f"tokenizers {env.get('tokenizers')}")
if len(set(fps.values())) != 1 or None in fps.values():
    raise SystemExit(
        "\nREFUSING TO COMPARE: the two runs did not score the same pair set.\n"
        f"  fingerprints: {fps}\n"
        "  D_A - D_B is only meaningful over identical pairs. Re-run both probes\n"
        "  with the same --n-pairs against the same bundles.")
dtypes = {r.get("env", {}).get("dtype") for r in runs.values()}
if len(dtypes) != 1:
    raise SystemExit(f"REFUSING TO COMPARE: models loaded at different dtypes {dtypes}; "
                     f"NLL is not comparable across precisions.")
print(f"  fingerprints match, dtype consistent -> comparison is valid\n")

# ---- per-probe summary ----
print(f"{'probe':<12} {'model':<22} {'seen':>8} {'unseen':>8} {'delta':>9} "
      f"{'p':>10} {'signal':>7}")
print("-" * 80)
for probe in ("P1", "P1_tight", "P2", "P3", "P4"):
    for name, r in runs.items():
        d = r.get(probe, {})
        if not d or d.get("skipped"):
            print(f"{probe:<12} {name:<22} {'skipped':>8}")
            continue
        print(f"{probe:<12} {name:<22} {d['seen_mean']:>8.4f} {d['unseen_mean']:>8.4f} "
              f"{d['delta']:>+9.4f} {d['wilcoxon_p']:>10.2e} "
              f"{'YES' if d['signal'] else 'no':>7}")
    print()

# ---- recency controls, side by side ----
print("RECENCY CONTROLS (does the P1 delta survive them?)")
for name, r in runs.items():
    g = r.get("P1_recency_gradient", {})
    print(f"  {name}")
    if g.get("slope") == g.get("slope"):     # not NaN
        print(f"    within-SEEN drift  {g['slope']:+.4f} NLL/year   "
              f"(2yr equivalent {2*g['slope']:+.4f}, vs P1 delta "
              f"{r['P1']['delta']:+.4f})")
    for k, v in (r.get("P1_by_gap") or {}).items():
        print(f"    gap {k:<4} n={v['n']:>4}  delta {v['delta']:+.4f}")
    t = r.get("P1_tight", {})
    if not t.get("skipped"):
        print(f"    same-year pairs    delta {t['delta']:+.4f}  p={t['wilcoxon_p']:.3f}  n={t['n']}")

# ---- the differential, paired bootstrap ----
names = sorted(runs)
needle = cli.security_model or "Foundation-Sec"
matches = [n for n in names if needle.lower() in n.lower()]
if len(matches) != 1:
    raise SystemExit(
        f"\nREFUSING TO COMPARE: cannot identify the security model.\n"
        f"  runs: {names}\n  matched {matches} for '{needle}'\n"
        f"  The differential's sign depends on which run is which. Pass\n"
        f"  --security-model <substring> explicitly.")
sec = matches[0]
gen = next(n for n in names if n != sec)
print(f"\nDIFFERENTIAL  D({sec}) - D({gen})")

a = {(p["seen_rel"], p["unseen_rel"]): p for p in runs[sec]["P1"]["per_pair"]}
b = {(p["seen_rel"], p["unseen_rel"]): p for p in runs[gen]["P1"]["per_pair"]}
keys = sorted(set(a) & set(b))
print(f"  aligned pairs: {len(keys)} of {len(a)} / {len(b)}")

da = np.array([a[k]["seen_nll"] - a[k]["unseen_nll"] for k in keys])
db = np.array([b[k]["seen_nll"] - b[k]["unseen_nll"] for k in keys])
diff = da - db
draws = np.array([diff[RNG.integers(0, len(diff), len(diff))].mean()
                  for _ in range(N_BOOT)])
lo, hi = np.percentile(draws, [2.5, 97.5])
print(f"  D_security {da.mean():+.4f}   D_general {db.mean():+.4f}")
print(f"  DIFFERENTIAL {diff.mean():+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   "
      f"({N_BOOT} paired bootstrap draws over pairs)")
excl = (lo > 0) or (hi < 0)
print(f"  CI {'EXCLUDES' if excl else 'includes'} zero")

print("\nVERDICT")
if excl and diff.mean() < 0:
    print("  The security-pretrained model finds SEEN ATT&CK text more familiar than")
    print("  UNSEEN text, BY MORE than the general model does. That difference is not")
    print("  explained by text recency (both models saw the same recency structure).")
    print("  -> ATT&CK prose is in the security corpus. Treat ATT&CK-derived benchmark")
    print("     scores for this model family as partly retrieval.")
elif not excl:
    print("  No differential. Either both models absorbed ATT&CK equally (plausible -")
    print("  the prose is republished widely), or neither did. Not a contamination")
    print("  finding specific to the security model. Check whether BOTH show a P1")
    print("  delta: if so the effect is real but not domain-specific.")
else:
    print("  Differential is positive: the GENERAL model shows the larger gap. That is")
    print("  not a contamination signal for the security model; investigate before")
    print("  interpreting.")

print("\n  Regardless of verdict: exclude P3 flagged_labels from downstream")
print("  evaluation individually. Contamination on some labels does not void the")
print("  protocol - that is why they are logged per label.")
flagged = {n: set(r.get("P3", {}).get("flagged_labels", [])) for n, r in runs.items()}
if any(flagged.values()):
    both = set.intersection(*flagged.values()) if len(flagged) > 1 else set()
    print(f"  flagged by both models: {len(both)} labels")
