"""Step 1 - load the bundle, count the distinct `type` values. No filtering."""
import collections
from attack import Attack

a = Attack()
print(f"TOTAL OBJECTS: {len(a.objs)}\n")
print("TYPE COUNTS:")
for t, n in collections.Counter(o["type"] for o in a.objs).most_common():
    print(f"  {n:>7}  {t}")
