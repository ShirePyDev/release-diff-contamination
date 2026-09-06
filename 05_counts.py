"""Step 5 - the headline counts, with and without the deprecation filter."""
from attack import Attack, TECHNIQUE, GROUP, MITIGATION, CAMPAIGN

a = Attack()


def row(label, seq):
    raw = len(seq)
    live = sum(1 for o in seq if not a.is_dead(o))
    drop = raw - live
    pct = 100 * drop / raw if raw else 0.0
    print(f"  {label:<34} {raw:>7} {live:>7} {drop:>7}  {pct:>5.1f}%")


T = a.by_type[TECHNIQUE]
sub = [o for o in T if o.get("x_mitre_is_subtechnique")]
parent = [o for o in T if not o.get("x_mitre_is_subtechnique")]

print(f"  {'':<34} {'RAW':>7} {'LIVE':>7} {'DROPPED':>7}")
print("  " + "-" * 64)
row("1. Techniques (all)", T)
row("   ...parent techniques", parent)
row("2. Sub-techniques", sub)
row("3. Groups", a.by_type[GROUP])
row("4. Software (malware+tool)", a.software(live_only=False))
row("   ...malware", a.by_type["malware"])
row("   ...tool", a.by_type["tool"])
row("5. Mitigations", a.by_type[MITIGATION])
print("  " + "-" * 64)
row("   Campaigns", a.by_type[CAMPAIGN])
row("   Relationships (all)", a.rels)

for rt in ["uses", "mitigates", "detects", "subtechnique-of"]:
    sel = [r for r in a.rels if r["relationship_type"] == rt]
    live = sum(1 for r in sel if a.edge_is_live(r))
    print(f"  {'   rel: ' + rt:<34} {len(sel):>7} {live:>7} {len(sel) - live:>7} "
          f" {100 * (len(sel) - live) / len(sel):>5.1f}%")

gt = [r for r in a.rels if r["relationship_type"] == "uses"
      and r["source_ref"].startswith(GROUP + "--")
      and r["target_ref"].startswith(TECHNIQUE + "--")]
live = sum(1 for r in gt if a.edge_is_live(r))
print(f"  {'   rel: group->technique':<34} {len(gt):>7} {live:>7} {len(gt) - live:>7} "
      f" {100 * (len(gt) - live) / len(gt):>5.1f}%")

print("\nMITIGATION BREAKDOWN (the legacy T-numbered fossil):")
M = a.by_type[MITIGATION]
tnum = [o for o in M if (a.attack_id(o) or "").startswith("T")]
mnum = [o for o in M if (a.attack_id(o) or "").startswith("M")]
for label, seq in [("T-numbered (legacy 1:1)", tnum), ("M-numbered (modern)", mnum)]:
    dead = sum(1 for o in seq if a.is_dead(o))
    print(f"   {label:<26} {len(seq):>4}   deprecated: {dead}")

print("\nDEPRECATED vs REVOKED are different fields:")
for label, seq in [("attack-pattern", T), ("intrusion-set", a.by_type[GROUP]),
                   ("malware+tool", a.software(live_only=False)), ("course-of-action", M)]:
    d = sum(1 for o in seq if o.get("x_mitre_deprecated", False))
    r = sum(1 for o in seq if o.get("revoked", False))
    b = sum(1 for o in seq if o.get("x_mitre_deprecated", False) and o.get("revoked", False))
    print(f"   {label:<18} deprecated={d:<5} revoked={r:<5} both={b}")
