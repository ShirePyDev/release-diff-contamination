"""Task 5 - CALDERA adversary profile count and atomic_ordering lengths.

CALDERA profiles are NOT in this repository. They live in the public
mitre/stockpile repo, which this script downloads once (pinned to a commit) and
caches under analysis/.cache/ (gitignored).

A CALDERA profile is an ordered list of ability ids (`atomic_ordering`). Each
ability declares one ATT&CK technique, so a profile also resolves to a technique
sequence - which is what makes it comparable to an ATT&CK group technique set.
"""
import collections
import glob
import os
import statistics
import subprocess
import sys
import tarfile

import yaml

from attack import Attack

SHA = "996ec41cd1c5d1c7cc09e620fc55dabe5aefd9cc"  # mitre/stockpile master, 2026-04-30
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
TARBALL = os.path.join(CACHE, f"stockpile-{SHA}.tar.gz")
SRC = os.path.join(CACHE, "stockpile")


def ensure_stockpile():
    if os.path.isdir(os.path.join(SRC, "data", "adversaries")):
        return
    os.makedirs(CACHE, exist_ok=True)
    if not os.path.exists(TARBALL):
        url = f"https://codeload.github.com/mitre/stockpile/tar.gz/{SHA}"
        print(f"fetching {url}", file=sys.stderr)
        subprocess.run(["curl", "-sL", "-m", "180", "-o", TARBALL, url], check=True)
    os.makedirs(SRC, exist_ok=True)
    with tarfile.open(TARBALL) as tf:
        for m in tf.getmembers():
            parts = m.name.split("/", 1)
            if len(parts) == 2 and parts[1]:
                m.name = parts[1]
                tf.extract(m, SRC)


ensure_stockpile()

# ---- abilities: ability id -> ATT&CK technique id ----
ability_tech = {}
for path in glob.glob(os.path.join(SRC, "data", "abilities", "**", "*.yml"), recursive=True):
    doc = yaml.safe_load(open(path))
    for ab in (doc if isinstance(doc, list) else [doc]):
        if isinstance(ab, dict) and ab.get("id"):
            ability_tech[ab["id"]] = (ab.get("technique") or {}).get("attack_id")
print(f"abilities parsed: {len(ability_tech)}  "
      f"(with an ATT&CK id: {sum(1 for v in ability_tech.values() if v)})")

# ---- adversary profiles ----
profiles = []
for path in sorted(glob.glob(os.path.join(SRC, "data", "adversaries", "**", "*.yml"),
                             recursive=True)):
    d = yaml.safe_load(open(path))
    ordering = d.get("atomic_ordering") or []
    rel = os.path.relpath(path, os.path.join(SRC, "data", "adversaries"))
    profiles.append({
        "file": rel,
        "is_pack": rel.startswith("packs/"),
        "name": " ".join(str(d.get("name", "")).split()),
        "n_steps": len(ordering),
        "n_unique_abilities": len(set(ordering)),
        "techniques": {ability_tech.get(x) for x in ordering if ability_tech.get(x)},
        "unresolved": sum(1 for x in ordering if x not in ability_tech),
    })

top = [p for p in profiles if not p["is_pack"]]
packs = [p for p in profiles if p["is_pack"]]

print(f"\nPROFILE COUNT")
print(f"  top-level adversary profiles : {len(top)}")
print(f"  profiles under packs/        : {len(packs)}")
print(f"  total yaml adversary files   : {len(profiles)}")


def stats(label, seq):
    v = sorted(p["n_steps"] for p in seq)
    print(f"  {label:<26} n={len(v):>3}  min {v[0]:>3}  median {statistics.median(v):>5.1f}  "
          f"mean {statistics.mean(v):>5.1f}  max {v[-1]:>3}  total steps {sum(v)}")


print(f"\nATOMIC_ORDERING LENGTHS (steps per profile)")
stats("top-level profiles", top)
stats("packs", packs)
stats("all", profiles)

print(f"\n  length distribution (all {len(profiles)} files):")
for length, n in sorted(collections.Counter(p["n_steps"] for p in profiles).items()):
    print(f"    {length:>3} steps  {'#' * n} ({n})")

print(f"\nEVERY PROFILE")
print(f"  {'steps':>5} {'uniq':>5} {'techs':>6} {'unres':>6}  name")
for p in sorted(profiles, key=lambda p: -p["n_steps"]):
    tag = "[pack] " if p["is_pack"] else ""
    print(f"  {p['n_steps']:>5} {p['n_unique_abilities']:>5} {len(p['techniques']):>6} "
          f"{p['unresolved']:>6}  {tag}{p['name'][:52]}")

# ---- compare with ATT&CK ----
a = Attack()
live_ids = {a.attack_id(o) for o in a.live("attack-pattern")}
all_ids = {a.attack_id(o) for o in a.by_type["attack-pattern"]}
covered = set().union(*(p["techniques"] for p in profiles)) if profiles else set()

print(f"\nCOMPARISON WITH ATT&CK ENTERPRISE v19.2")
print(f"  distinct techniques named across all CALDERA profiles : {len(covered)}")
print(f"    ...that are live techniques in this bundle          : {len(covered & live_ids)}")
print(f"    ...present but deprecated/revoked                   : {len(covered & all_ids - live_ids)}")
print(f"    ...not found in the enterprise bundle at all        : {len(covered - all_ids)}")
print(f"  coverage of the 697 live enterprise techniques        : "
      f"{100 * len(covered & live_ids) / len(live_ids):.1f}%")

grp_sizes = sorted(len(s) for s in a.actor_sets("intrusion-set", min_size=1).values())
prof_techs = sorted(len(p["techniques"]) for p in profiles)
print(f"\n  median techniques per CALDERA profile : {statistics.median(prof_techs):.1f}")
print(f"  median techniques per ATT&CK group     : {statistics.median(grp_sizes):.1f}")
