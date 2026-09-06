"""Step 5a - map ATT&CK identifiers from an older bundle version to v19.2.

WHY THIS IS EXACT, NOT HEURISTIC
--------------------------------
STIX ids are stable across ATT&CK releases. All 737 v12.1 technique STIX ids
are present in v19.2. So the mapping is:

    old ATT&CK id  ->  old STIX id  ->  same STIX id in the new bundle
                   ->  follow `revoked-by` edges until a live object
                   ->  new ATT&CK id

Matching on the ATT&CK id string instead would be wrong in both directions:
T-numbers get reused (224 deprecated mitigations share technique T-numbers) and
techniques get renumbered when revoked.

STATUS VALUES
  unchanged   same ATT&CK id, same name
  renamed     same ATT&CK id, different name (e.g. the v19 tactic rename)
  revoked_to  object was revoked; the id now points elsewhere
  deprecated  retired with no replacement - the label is unusable
  absent      STIX id is not in the new bundle at all
  unknown     the id was never in the old bundle (bad label in a dataset)
"""
from __future__ import annotations

import collections

from attack import Attack, bundle_path

V12 = bundle_path("12.1")


class VersionMap:
    def __init__(self, old_path: str = V12, new: Attack | None = None,
                 old: Attack | None = None):
        self.new = new or Attack()
        self.old = old or Attack(old_path)
        self.map: dict[str, dict] = {}
        for o in self.old.objs:
            aid = self.old.attack_id(o)
            if aid:
                self.map.setdefault(aid, self._resolve(o))

    def _follow_revoked(self, obj, seen=None):
        """Walk revoked-by edges to a live replacement. Guards against cycles."""
        seen = seen or set()
        while obj.get("revoked") and obj["id"] not in seen:
            seen.add(obj["id"])
            nxt = None
            for r in self.new.out.get(obj["id"], []):
                if r["relationship_type"] == "revoked-by":
                    nxt = self.new.by_id.get(r["target_ref"])
                    break
            if nxt is None:
                return obj, False
            obj = nxt
        return obj, True

    def _resolve(self, old_obj) -> dict:
        old_id = self.old.attack_id(old_obj)
        new_obj = self.new.by_id.get(old_obj["id"])
        if new_obj is None:
            return {"status": "absent", "new_id": None, "new_name": None,
                    "old_name": old_obj.get("name"), "type": old_obj["type"]}
        new_obj, ok = self._follow_revoked(new_obj)
        new_id = self.new.attack_id(new_obj)
        if new_obj.get("x_mitre_deprecated") or (new_obj.get("revoked") and not ok):
            status = "deprecated"
        elif new_id != old_id:
            status = "revoked_to"
        elif new_obj.get("name") != old_obj.get("name"):
            status = "renamed"
        else:
            status = "unchanged"
        return {"status": status, "new_id": new_id, "new_name": new_obj.get("name"),
                "old_name": old_obj.get("name"), "type": new_obj["type"]}

    def translate(self, attack_id: str) -> dict:
        return self.map.get(attack_id,
                            {"status": "unknown", "new_id": None, "new_name": None,
                             "old_name": None, "type": None})

    def usable(self, attack_id: str) -> str | None:
        """The v19.2 id to use, or None if the label cannot be carried forward."""
        e = self.translate(attack_id)
        return e["new_id"] if e["status"] in ("unchanged", "renamed", "revoked_to") else None


if __name__ == "__main__":
    vm = VersionMap()
    print(f"v12.1 -> v19.2 mapping built for {len(vm.map)} ATT&CK ids\n")
    for t in ("attack-pattern", "intrusion-set", "malware", "tool", "course-of-action"):
        rows = {k: v for k, v in vm.map.items() if v["type"] == t}
        if not rows:
            continue
        c = collections.Counter(v["status"] for v in rows.values())
        print(f"  {t:<18} {len(rows):>4}  " +
              "  ".join(f"{k}={n}" for k, n in c.most_common()))

    print("\n  TECHNIQUES THAT MOVED (revoked_to):")
    moved = [(k, v) for k, v in vm.map.items()
             if v["type"] == "attack-pattern" and v["status"] == "revoked_to"]
    for k, v in sorted(moved)[:10]:
        print(f"    {k:<12} {str(v['old_name'])[:32]:<34} -> {v['new_id']:<12} {v['new_name']}")
    print(f"    ... {len(moved)} total")

    print("\n  TECHNIQUES DEPRECATED WITH NO REPLACEMENT:")
    dep = [(k, v) for k, v in vm.map.items()
           if v["type"] == "attack-pattern" and v["status"] == "deprecated"]
    for k, v in sorted(dep)[:6]:
        print(f"    {k:<12} {v['old_name']}")
    print(f"    ... {len(dep)} total")

    print("\n  TECHNIQUES RENAMED (id stable, name changed):")
    ren = [(k, v) for k, v in vm.map.items()
           if v["type"] == "attack-pattern" and v["status"] == "renamed"]
    for k, v in sorted(ren)[:6]:
        print(f"    {k:<12} {str(v['old_name'])[:36]:<38} -> {v['new_name']}")
    print(f"    ... {len(ren)} total")

    print("\n  TACTIC SHORTNAME CHANGES (the v19 rename):")
    old_t = {vm.old.attack_id(o): o["x_mitre_shortname"]
             for o in vm.old.by_type["x-mitre-tactic"]}
    new_t = {vm.new.attack_id(o): o["x_mitre_shortname"]
             for o in vm.new.by_type["x-mitre-tactic"]}
    for k in sorted(set(old_t) | set(new_t)):
        a, b = old_t.get(k), new_t.get(k)
        if a != b:
            print(f"    {k:<8} {str(a):<22} -> {b}")
