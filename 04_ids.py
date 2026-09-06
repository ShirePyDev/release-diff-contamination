"""Step 4 - build the STIX-id <-> ATT&CK-id maps, and test three assumptions."""
import collections
from attack import Attack

a = Attack()

# --- TEST 1: is the mitre-attack reference always element [0]? ---
not_first = multiple = 0
for o in a.objs:
    idxs = [i for i, r in enumerate(o.get("external_references", []))
            if r.get("source_name") == "mitre-attack"]
    if idxs and idxs[0] != 0:
        not_first += 1
    if len(idxs) > 1:
        multiple += 1
print(f"TEST 1  mitre-attack ref NOT at index 0 : {not_first}")
print(f"TEST 1  more than one mitre-attack ref  : {multiple}")

# --- TEST 2: which types carry no ATT&CK id? ---
print("\nTEST 2  objects WITHOUT an ATT&CK id, by type:")
total = collections.Counter(o["type"] for o in a.objs)
missing = collections.Counter(o["type"] for o in a.objs if a.attack_id(o) is None)
for t, n in missing.most_common():
    print(f"   {n:>6} / {total[t]:<6}  {t}")

# --- TEST 3: are ATT&CK ids unique across the bundle? ---
holders = collections.defaultdict(list)
for o in a.objs:
    aid = a.attack_id(o)
    if aid:
        holders[aid].append(o)
collisions = {k: v for k, v in holders.items() if len(v) > 1}
print(f"\nTEST 3  ATT&CK ids held by more than one object: {len(collisions)}")
for aid, objs in sorted(collisions.items())[:5]:
    print(f"   {aid}:")
    for o in objs:
        print(f"      {o['type']:<18} deprecated={str(a.is_dead(o)):<5} {o['name']}")

print(f"\nMAP SIZES   stix2attack {len(a.stix2attack)}   attack2stix {len(a.attack2stix)}")

print("\nSPOT CHECKS")
for aid, t in [("T1055", "attack-pattern"), ("T1055.011", "attack-pattern"),
               ("G0007", "intrusion-set"), ("S0002", "malware"), ("S0002", "tool"),
               ("M1040", "course-of-action"), ("T1174", "course-of-action"),
               ("T1174", "attack-pattern")]:
    o = a.get(aid, t)
    print(f"   {aid:<12} {t:<18} -> {o['name'] if o else '(not present as this type)'}")

print("\nTACTICS in this bundle version:")
for o in a.by_type["x-mitre-tactic"]:
    print(f"   {a.attack_id(o):<8} {o['x_mitre_shortname']:<22} {o['name']}")
