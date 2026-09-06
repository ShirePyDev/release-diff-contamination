"""Step 6a - the manual read. Three contrasting groups, in full.

Usage: python3 06_group_read.py [G0007 G1017 G1024]
"""
import collections
import sys
import textwrap
from attack import Attack, GROUP

DEFAULT = ["G0007", "G1017", "G1024"]
a = Attack()

for gid in (sys.argv[1:] or DEFAULT):
    g = a.get(gid, GROUP)
    edges = sorted(
        (r for rs in a.techniques_of(g, "direct").values() for r in rs),
        key=lambda r: a.stix2attack[r["target_ref"]],
    )

    print("=" * 90)
    print(f"{gid}  {g['name']}   ({len(edges)} direct techniques)")
    print("=" * 90)
    print(textwrap.fill(g.get("description", "").split("(Citation")[0][:600], 88))

    tactics = collections.Counter()
    for r in edges:
        for p in a.by_id[r["target_ref"]].get("kill_chain_phases", []):
            tactics[p["phase_name"]] += 1
    print("\nTACTIC SPREAD:", ", ".join(f"{k}={v}" for k, v in tactics.most_common()))

    def line(r):
        t = a.by_id[r["target_ref"]]
        phases = "/".join(p["phase_name"] for p in t.get("kill_chain_phases", []))
        return f"   {a.stix2attack[t['id']]:<12} {t['name'][:44]:<46} [{phases}]"

    print("\n--- FIRST 4 (the 'prompt') ---")
    for r in edges[:4]:
        print(line(r))
    print(f"\n--- REMAINING {len(edges) - 4} (could you have predicted these?) ---")
    for r in edges[4:]:
        print(line(r))

    with_desc = [r for r in edges if r.get("description")]
    print(f"\n--- SAMPLE PROCEDURE DESCRIPTIONS "
          f"({len(with_desc)}/{len(edges)} edges have one) ---")
    for r in with_desc[:5]:
        t = a.by_id[r["target_ref"]]
        txt = r["description"].split("(Citation")[0].strip()
        print(f"\n  [{a.stix2attack[t['id']]} {t['name']}]")
        print(textwrap.fill(txt, 86, initial_indent="    ", subsequent_indent="    "))
    print()
