"""Task 3 - does a group's technique count track how much has been written
about it, rather than how much it does?

Variables per live group:
  n_refs_obj    distinct cited sources on the GROUP object itself
                (external_references entries that carry a url, excluding the
                 mitre-attack self-reference). Independent of the technique
                 edges, so this is the clean test.
  n_refs_proc   distinct cited sources across the group's direct technique
                edges. Partly CIRCULAR - more edges mechanically means more
                citations - reported for completeness, not as evidence.
  desc_len      length of the group description in characters.
  age_years     years since the group object was created (a rival explanation:
                older entries have had longer to accumulate techniques).
"""
import datetime
import math
import statistics

from scipy import stats

from attack import Attack, GROUP

a = Attack()
NOW = datetime.datetime(2026, 9, 5, tzinfo=datetime.timezone.utc)


def cited_sources(obj):
    """Source names of real citations: has a url, and is not the ATT&CK self-ref."""
    return {r["source_name"] for r in obj.get("external_references", [])
            if r.get("url") and r.get("source_name") != "mitre-attack"}


rows = []
for g in a.live(GROUP):
    edges = [r for rs in a.techniques_of(g, "direct").values() for r in rs]
    if not edges:
        continue
    proc_sources = set()
    for r in edges:
        proc_sources |= cited_sources(r)
    created = datetime.datetime.fromisoformat(g["created"].replace("Z", "+00:00"))
    rows.append({
        "name": g["name"],
        "n_tech": len(a.techniques_of(g, "direct")),
        "n_refs_obj": len(cited_sources(g)),
        "n_refs_proc": len(proc_sources),
        "desc_len": len(g.get("description", "")),
        "age_years": (NOW - created).days / 365.25,
    })

print(f"n = {len(rows)} live groups with >=1 direct technique\n")

for k in ["n_tech", "n_refs_obj", "n_refs_proc", "desc_len", "age_years"]:
    v = [r[k] for r in rows]
    print(f"  {k:<12} min {min(v):>7.1f}  median {statistics.median(v):>7.1f}  "
          f"mean {statistics.mean(v):>7.1f}  max {max(v):>7.1f}")

y = [r["n_tech"] for r in rows]
logy = [math.log(v) for v in y]

print(f"\n{'predictor':<14} {'Pearson r':>10} {'p':>10} {'Spearman rho':>13} {'p':>10} {'r (log-log)':>12}")
print("-" * 74)
for k in ["n_refs_obj", "n_refs_proc", "desc_len", "age_years"]:
    x = [r[k] for r in rows]
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    logx = [math.log(v) if v > 0 else 0.0 for v in x]
    lr, _ = stats.pearsonr(logx, logy)
    print(f"{k:<14} {pr:>10.3f} {pp:>10.2e} {sr:>13.3f} {sp:>10.2e} {lr:>12.3f}")

# Does citation count still explain technique count once age is accounted for?
print("\nPARTIAL CORRELATION  n_refs_obj vs n_tech, controlling for age_years")
x = [r["n_refs_obj"] for r in rows]
z = [r["age_years"] for r in rows]


def residuals(target, control):
    slope, intercept, *_ = stats.linregress(control, target)
    return [t - (slope * c + intercept) for t, c in zip(target, control)]


pr, pp = stats.pearsonr(residuals(x, z), residuals(y, z))
print(f"   partial r = {pr:.3f}  (p = {pp:.2e})")

print("\nEXTREMES (by citations on the group object):")
top = sorted(rows, key=lambda r: -r["n_refs_obj"])[:5]
bot = sorted(rows, key=lambda r: r["n_refs_obj"])[:5]
print(f"   {'group':<22} {'refs':>5} {'techniques':>11} {'age_yrs':>8}")
for r in top + [{"name": "...", "n_refs_obj": "", "n_tech": "", "age_years": ""}] + bot:
    if r["name"] == "...":
        print("   ...")
        continue
    print(f"   {r['name'][:22]:<22} {r['n_refs_obj']:>5} {r['n_tech']:>11} {r['age_years']:>8.1f}")
