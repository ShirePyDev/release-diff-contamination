"""Step 3 - what edge types exist, and what shapes do they connect?"""
import collections
from attack import Attack

a = Attack()


def stix_type(ref):
    """A STIX id is '<type>--<uuid>', so the type is recoverable without a lookup."""
    return ref.split("--")[0]


print("A) DISTINCT relationship_type VALUES")
print("-" * 60)
for rt, n in collections.Counter(r["relationship_type"] for r in a.rels).most_common():
    print(f"  {n:>7}  {rt}")

print("\n\nB) EDGE SHAPES:  (source_type) --relationship_type--> (target_type)")
print("-" * 60)
shapes = collections.Counter(
    (stix_type(r["source_ref"]), r["relationship_type"], stix_type(r["target_ref"]))
    for r in a.rels
)
for (s, rt, t), n in shapes.most_common():
    print(f"  {n:>7}  {s:<26} --{rt}--> {t}")

print("\n\nC) DANGLING REFERENCES (endpoints not present in this bundle)")
print("-" * 60)
dangling = collections.Counter()
for r in a.rels:
    for side in ("source_ref", "target_ref"):
        if r[side] not in a.by_id:
            dangling[(side, stix_type(r[side]))] += 1
print(dict(dangling) if dangling else "  none - every edge endpoint exists in this bundle")
