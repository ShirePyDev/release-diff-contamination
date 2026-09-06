"""Laptop item 1 - depth distribution, and Result 5 on BOTH metrics.

WHY THIS MATTERS
Result 5 was stated as "roughly a third of apparent zero-shot ability is
sibling exploitation", measured on hF_micro. But 28_verify_hf.py proved that on
the strict cohort partial credit is EXACTLY zero, so hF is additionally
depressed there by ancestor-set weighting - a metric effect on top of the real
performance drop. On exact match the same comparison gives a much smaller
number. Both must be reported, with the depth composition that explains the gap.
"""
import collections
import json

import zeroshot as Z
from attack import Attack
from dataset import load_task_a
import split as S

a = Attack()
rows = load_task_a(a)
asg = S.load()["group_to_split"]
test = [r for r in rows if asg[r["group_id"]] == "test"]
frozen = Z.load()
held = set(frozen["labels"])
strict = set(frozen["strict_labels"])

print("A) DEPTH COMPOSITION (parent = no dot, sub = has dot)")
print(f"  {'cohort':<22} {'labels':>7} {'parent':>8} {'sub':>6} {'% sub':>7} "
      f"{'test ex':>8} {'ex parent':>10} {'ex sub':>7}")
for name, labels in (("all test labels", {r["technique_id"] for r in test}),
                     ("70 zero-shot", held),
                     ("18 strict", strict)):
    par = {l for l in labels if "." not in l}
    sub = labels - par
    ex = [r for r in test if r["technique_id"] in labels]
    exp = sum(1 for r in ex if "." not in r["technique_id"])
    print(f"  {name:<22} {len(labels):>7} {len(par):>8} {len(sub):>6} "
          f"{100*len(sub)/len(labels):>6.1f}% {len(ex):>8} {exp:>10} {len(ex)-exp:>7}")

print("\n  -> mean ancestor-set size (the hF micro-averaging weight):")
for name, labels in (("70 zero-shot", held), ("18 strict", strict)):
    ex = [r for r in test if r["technique_id"] in labels]
    m = sum(2 if "." in r["technique_id"] else 1 for r in ex) / len(ex)
    print(f"     {name:<16} {m:.3f}")

print("\nB) RESULT 5 ON BOTH METRICS")
d = json.load(open("artifacts/intervals.json"))
print(f"  {'cands':>6} {'metric':<10} {'zero-shot':>10} {'strict':>8} {'drop':>8} "
      f"{'relative':>9}  95% CI on the drop")
for cands in ("@261", "@697"):
    for m in ("hF_micro", "exact_acc"):
        z = d[f"desc|zero-shot|{cands}|{m}"]["point"]
        s = d[f"desc|strict|{cands}|{m}"]["point"]
        ci = d.get(f"result5|{cands}", {}).get("ci") if m == "hF_micro" else None
        cis = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "(not bootstrapped)"
        print(f"  {cands:>6} {m:<10} {z:>10.4f} {s:>8.4f} {z-s:>+8.4f} "
              f"{100*(z-s)/z:>8.1f}%  {cis}")

print("\nC) HOW MUCH OF THE hF DROP IS THE METRIC?")
for cands in ("@261", "@697"):
    zh = d[f"desc|zero-shot|{cands}|hF_micro"]["point"]
    sh = d[f"desc|strict|{cands}|hF_micro"]["point"]
    ze = d[f"desc|zero-shot|{cands}|exact_acc"]["point"]
    se = d[f"desc|strict|{cands}|exact_acc"]["point"]
    rel_h, rel_e = 100*(zh-sh)/zh, 100*(ze-se)/ze
    print(f"  {cands}: hF says {rel_h:.1f}% drop, exact says {rel_e:.1f}% drop "
          f"-> {rel_h-rel_e:.1f} points of the hF figure are ancestor-weighting,")
    print(f"        not lost accuracy. Report exact as primary for this comparison.")

print("\nD) HONEST RESTATEMENT OF RESULT 5")
ze = d["desc|zero-shot|@697|exact_acc"]["point"]
se = d["desc|strict|@697|exact_acc"]["point"]
print(f"  Description-matching drops from {ze:.3f} to {se:.3f} exact accuracy")
print(f"  ({100*(ze-se)/ze:.0f}% relative) when siblings are removed from training.")
print(f"  On hF the drop reads {100*(d['desc|zero-shot|@697|hF_micro']['point']-d['desc|strict|@697|hF_micro']['point'])/d['desc|zero-shot|@697|hF_micro']['point']:.0f}%, "
      f"but part of that is hF's ancestor weighting on a cohort")
print(f"  where partial credit is structurally zero. 'Roughly a sixth' is the")
print(f"  defensible claim; 'roughly a third' overstates it.")
