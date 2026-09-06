"""Task 6 - how many usable Task A examples exist?

Task A example = one direct  intrusion-set --uses--> attack-pattern  edge
carrying a non-empty procedure description, after the deprecation filter.

The filter requires the edge AND both endpoints to be live. The script also
reports how many of those descriptions are actually distinct, because ATT&CK
reuses one sentence across a parent technique and its sub-techniques.
"""
import collections
import hashlib
import re
import statistics

from attack import Attack, GROUP, TECHNIQUE

a = Attack()

raw = [r for r in a.rels
       if r["relationship_type"] == "uses"
       and r["source_ref"].startswith(GROUP + "--")
       and r["target_ref"].startswith(TECHNIQUE + "--")]

after_filter = [r for r in raw if a.edge_is_live(r)]
with_desc = [r for r in after_filter if (r.get("description") or "").strip()]

print("FUNNEL")
print(f"  1. group --uses--> technique edges (raw)        {len(raw):>6}")
print(f"  2. after deprecation filter (edge + endpoints)  {len(after_filter):>6}"
      f"   (-{len(raw) - len(after_filter)})")
print(f"  3. with a non-empty description                 {len(with_desc):>6}"
      f"   (-{len(after_filter) - len(with_desc)})")
print(f"\n  ==> TASK A EXAMPLES: {len(with_desc)}")

groups = {r["source_ref"] for r in with_desc}
techs = {r["target_ref"] for r in with_desc}
print(f"\n  distinct groups covered     {len(groups):>5} of {len(a.live(GROUP))} live groups")
print(f"  distinct techniques covered {len(techs):>5} of {len(a.live(TECHNIQUE))} live techniques")


def normalise(text):
    """Strip markdown links, citations and whitespace before comparing texts."""
    t = re.sub(r"\(Citation:[^)]*\)", "", text)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    return re.sub(r"\s+", " ", t).strip().lower()


norm = [normalise(r["description"]) for r in with_desc]
uniq = {hashlib.sha1(t.encode()).hexdigest() for t in norm}
dupes = collections.Counter(norm)
print(f"\nDUPLICATION")
print(f"  distinct description texts (normalised)  {len(uniq):>6} "
      f"({100 * len(uniq) / len(with_desc):.1f}% of examples)")
print(f"  examples that share their text with another edge: "
      f"{sum(n for t, n in dupes.items() if n > 1)}")
print(f"  most-reused texts:")
for text, n in dupes.most_common(3):
    print(f"    x{n}  {text[:88]}")

# Reuse is mostly parent-technique / sub-technique pairs for the same group.
same_group_reuse = 0
by_text = collections.defaultdict(list)
for r, t in zip(with_desc, norm):
    by_text[t].append(r)
for t, rs in by_text.items():
    if len(rs) > 1 and len({r["source_ref"] for r in rs}) == 1:
        same_group_reuse += len(rs) - 1
print(f"  of the repeats, {same_group_reuse} are the same group reusing one text "
      f"across several techniques")

lens = sorted(len(t) for t in norm)
print(f"\nDESCRIPTION LENGTH (normalised chars)")
print(f"  min {lens[0]}  p25 {lens[len(lens)//4]}  median {statistics.median(lens):.0f}  "
      f"p75 {lens[3*len(lens)//4]}  max {lens[-1]}")
print(f"  under 80 chars: {sum(1 for x in lens if x < 80)}  "
      f"({100*sum(1 for x in lens if x < 80)/len(lens):.1f}%)")

per_group = collections.Counter(r["source_ref"] for r in with_desc)
v = sorted(per_group.values())
print(f"\nEXAMPLES PER GROUP")
print(f"  min {v[0]}  median {statistics.median(v):.0f}  mean {statistics.mean(v):.1f}  max {v[-1]}")
print(f"  groups with <5 examples: {sum(1 for x in v if x < 5)}")
print(f"  top 5 groups by example count:")
for sid, n in per_group.most_common(5):
    print(f"    {n:>4}  {a.by_id[sid]['name']}")

print(f"\nFOR COMPARISON - the same funnel for other edge shapes")
for label, stype, ttype in [("campaign->technique", "campaign", TECHNIQUE),
                            ("malware->technique", "malware", TECHNIQUE),
                            ("tool->technique", "tool", TECHNIQUE)]:
    sel = [r for r in a.rels if r["relationship_type"] == "uses"
           and r["source_ref"].startswith(stype + "--")
           and r["target_ref"].startswith(ttype + "--")]
    live = [r for r in sel if a.edge_is_live(r)]
    desc = [r for r in live if (r.get("description") or "").strip()]
    u = len({normalise(r["description"]) for r in desc})
    print(f"  {label:<22} raw {len(sel):>6}  live {len(live):>6}  "
          f"with description {len(desc):>6}  distinct texts {u:>6}")
