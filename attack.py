"""Shared loader for the ATT&CK STIX bundle.

Every defensive choice below is backed by a check in 01-05, not by assumption:

  * `revoked` and `x_mitre_deprecated` are NOT always present  -> always .get()
  * the ATT&CK id is SEARCHED for in external_references       -> never [0]
  * 224 ATT&CK ids are held by two objects of different types  -> key maps by
    (attack_id, stix_type), never by attack_id alone
  * ATT&CK "software" is the union of two STIX types           -> malware + tool

Usage:
    from attack import Attack
    a = Attack()
    a.techniques_of("G0007", mode="direct")
"""

from __future__ import annotations

import collections
import json
import os

# Resolve the bundle relative to this file so scripts run from any directory.
# ATTACK_DATA_DIR overrides that, which is what lets this code live in its own
# repository with mitre-attack/attack-stix-data cloned somewhere else.
REPO_ROOT = os.environ.get(
    "ATTACK_DATA_DIR",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BUNDLE = os.path.join(REPO_ROOT, "enterprise-attack", "enterprise-attack.json")


def bundle_path(version: str = "") -> str:
    """Path to a specific enterprise bundle, e.g. bundle_path('16.1')."""
    name = f"enterprise-attack-{version}.json" if version else "enterprise-attack.json"
    return os.path.join(REPO_ROOT, "enterprise-attack", name)

TECHNIQUE = "attack-pattern"
GROUP = "intrusion-set"
CAMPAIGN = "campaign"
MITIGATION = "course-of-action"
SOFTWARE_TYPES = ("malware", "tool")


class Attack:
    def __init__(self, path: str = DEFAULT_BUNDLE):
        self.path = path
        with open(path) as fh:
            self.objs = json.load(fh)["objects"]

        self.by_id = {o["id"]: o for o in self.objs}

        self.by_type = collections.defaultdict(list)
        for o in self.objs:
            self.by_type[o["type"]].append(o)

        self.rels = self.by_type["relationship"]

        # Adjacency, built once. out[x] = edges leaving x, inn[x] = edges entering x.
        self.out = collections.defaultdict(list)
        self.inn = collections.defaultdict(list)
        for r in self.rels:
            self.out[r["source_ref"]].append(r)
            self.inn[r["target_ref"]].append(r)

        # ---- id maps ----
        self.stix2attack: dict[str, str] = {}
        self.attack2stix: dict[tuple[str, str], str] = {}
        for o in self.objs:
            a = self.attack_id(o)
            if not a:
                continue
            self.stix2attack[o["id"]] = a
            key = (a, o["type"])
            incumbent = self.attack2stix.get(key)
            # Prefer a live object when a single (id, type) pair has both.
            if incumbent is None or self.is_dead(self.by_id[incumbent]):
                self.attack2stix[key] = o["id"]

    # ------------------------------------------------------------------ basics
    @staticmethod
    def attack_id(o: dict) -> str | None:
        """T1055 / G0007 / S0002 / M1040 ... or None (relationships have none)."""
        for ref in o.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                return ref.get("external_id")
        return None

    @staticmethod
    def is_dead(o: dict) -> bool:
        """The deprecation filter: retired OR replaced. Both fields are needed."""
        return o.get("x_mitre_deprecated", False) or o.get("revoked", False)

    def live(self, stix_type: str) -> list[dict]:
        return [o for o in self.by_type[stix_type] if not self.is_dead(o)]

    def software(self, live_only: bool = True) -> list[dict]:
        out = [o for t in SOFTWARE_TYPES for o in self.by_type[t]]
        return [o for o in out if not self.is_dead(o)] if live_only else out

    def get(self, attack_id: str, stix_type: str | None = None) -> dict | None:
        """Look up by ATT&CK id. Without stix_type, tries the common types in order."""
        candidates = (stix_type,) if stix_type else (
            TECHNIQUE, GROUP, "malware", "tool", CAMPAIGN, MITIGATION, "x-mitre-tactic",
        )
        for t in candidates:
            sid = self.attack2stix.get((attack_id, t))
            if sid:
                return self.by_id[sid]
        return None

    def resolve(self, obj_or_id, stix_type: str | None = None) -> dict:
        return obj_or_id if isinstance(obj_or_id, dict) else self.get(obj_or_id, stix_type)

    # ------------------------------------------------------------------- edges
    def edge_is_live(self, r: dict) -> bool:
        """An edge is live only if it AND both endpoints are live."""
        return (
            not self.is_dead(r)
            and not self.is_dead(self.by_id[r["source_ref"]])
            and not self.is_dead(self.by_id[r["target_ref"]])
        )

    def _harvest_techniques(self, source_ref: str, acc: dict, live_only: bool) -> None:
        for r in self.out[source_ref]:
            if r["relationship_type"] != "uses":
                continue
            if not r["target_ref"].startswith(TECHNIQUE + "--"):
                continue
            if live_only and not self.edge_is_live(r):
                continue
            acc.setdefault(r["target_ref"], []).append(r)

    def techniques_of(self, actor, mode: str = "direct", live_only: bool = True) -> dict:
        """Techniques used by a group or campaign.

        mode="direct"    : actor --uses--> attack-pattern
        mode="inherited" : via the actor's software, and (for groups) via campaigns
                           attributed to it
        mode="all"       : union of the two

        Returns {technique_stix_id: [relationship, ...]} so the procedure text
        on each edge stays reachable.
        """
        a = self.resolve(actor)
        if a is None:
            raise KeyError(f"no such actor: {actor!r}")
        acc: dict[str, list] = {}

        if mode in ("direct", "all"):
            self._harvest_techniques(a["id"], acc, live_only)

        if mode in ("inherited", "all"):
            # actor --uses--> software --uses--> technique
            for r in self.out[a["id"]]:
                if r["relationship_type"] == "uses" and self.by_id[r["target_ref"]]["type"] in SOFTWARE_TYPES:
                    if not live_only or self.edge_is_live(r):
                        self._harvest_techniques(r["target_ref"], acc, live_only)
            # campaign --attributed-to--> group, then campaign --uses--> technique
            if a["type"] == GROUP:
                for r in self.inn[a["id"]]:
                    if r["relationship_type"] == "attributed-to":
                        if not live_only or self.edge_is_live(r):
                            self._harvest_techniques(r["source_ref"], acc, live_only)
        return acc

    def technique_ids_of(self, actor, mode: str = "direct", live_only: bool = True) -> set[str]:
        """Same as techniques_of but returns a set of ATT&CK ids (T####[.###])."""
        return {self.stix2attack[sid] for sid in self.techniques_of(actor, mode, live_only)}

    # ------------------------------------------------------------- convenience
    def actor_sets(self, stix_type: str = GROUP, min_size: int = 1,
                   mode: str = "direct") -> dict[str, set[str]]:
        """{actor name: {technique ATT&CK ids}} over live actors only."""
        out = {}
        for o in self.live(stix_type):
            s = self.technique_ids_of(o, mode=mode)
            if len(s) >= min_size:
                out[o["name"]] = s
        return out


if __name__ == "__main__":
    a = Attack()
    print(f"bundle: {a.path}")
    print(f"  objects          {len(a.objs):>6}")
    print(f"  live techniques  {len(a.live(TECHNIQUE)):>6}")
    print(f"  live groups      {len(a.live(GROUP)):>6}")
    print(f"  live software    {len(a.software()):>6}")
    print(f"  live mitigations {len(a.live(MITIGATION)):>6}")
    print(f"  live campaigns   {len(a.live(CAMPAIGN)):>6}")
    for mode in ("direct", "inherited", "all"):
        print(f"  APT28 {mode:<10} {len(a.techniques_of('G0007', mode)):>6} techniques")
