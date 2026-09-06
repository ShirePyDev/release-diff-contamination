"""Step 2 - verify the schema instead of trusting it.

For each type of interest: which fields appear, on what share of objects, and
one full example object.
"""
import collections
import json
from attack import Attack

WANT = ["attack-pattern", "intrusion-set", "relationship", "malware", "course-of-action"]
LIMIT = 350


def shorten(v, limit=LIMIT):
    """Trim long strings for readability without hiding that a field exists."""
    if isinstance(v, str) and len(v) > limit:
        return v[:limit] + f"  ...[TRUNCATED, {len(v)} chars total]"
    if isinstance(v, list):
        return [shorten(x, limit) for x in v]
    if isinstance(v, dict):
        return {k: shorten(x, limit) for k, x in v.items()}
    return v


a = Attack()
for t in WANT:
    group = a.by_type[t]
    print("=" * 78)
    print(f"TYPE: {t}   ({len(group)} objects)")
    print("=" * 78)

    freq = collections.Counter()
    for o in group:
        freq.update(o.keys())

    print(f"\n-- FIELDS PRESENT (out of {len(group)}) --")
    for field, n in freq.most_common():
        flag = "ALWAYS" if n == len(group) else f"{100 * n / len(group):5.1f}%"
        print(f"   {flag:>8}  {field}")

    print("\n-- ONE FULL EXAMPLE --")
    print(json.dumps(shorten(group[0]), indent=2))
    print()
