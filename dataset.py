"""Task A dataset: procedure description -> ATT&CK technique.

One example = one live  intrusion-set --uses--> attack-pattern  edge that
carries a non-empty description (4,628 of them in Enterprise v19.2).

TEXT CLEANING POLICY
--------------------
Three transformations, each for a stated reason:

1. Citations `(Citation: Foo 2019)` are removed. They are bibliographic
   metadata, not analyst prose.

2. Markdown links `[Name](url)` collapse to `Name`. The anchor text is real
   prose that an analyst would write; the URL is ATT&CK's own cross-reference
   machinery.

3. IDENTIFIER LEAKAGE is redacted: any `attack.mitre.org/techniques/T####`
   URL and any bare `T####[.###]` token. 3 examples link directly to their own
   label and 23 contain a bare T-number. These are artifacts of how ATT&CK
   stores prose, not signals an analyst report would contain.

What is deliberately NOT removed: 947 examples (20.5%) contain the technique's
own name in plain prose ("has used PowerShell scripts..."). That is the genuine
signal the task is built on. Stripping it would leave an unsolvable task.

`text_masked` additionally replaces linked group and software names with
`<GROUP>` / `<SOFTWARE>`. Under a group-disjoint split the group name is a
token that cannot transfer, so the masked variant measures the transferable
text signal. Both variants are produced; the baseline reports both.
"""
from __future__ import annotations

import re

from attack import Attack, GROUP, TECHNIQUE

CITATION = re.compile(r"\(Citation:[^)]*\)")
MD_LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)]*)\)")
BARE_TID = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
WS = re.compile(r"\s+")


def _collapse_links(text: str, mask: bool):
    """Replace [anchor](url) with the anchor, or a placeholder when masking."""
    def repl(m):
        anchor, url = m.group(1), m.group(2)
        if "attack.mitre.org/groups/" in url:
            return "<GROUP>" if mask else anchor
        if "attack.mitre.org/software/" in url:
            return "<SOFTWARE>" if mask else anchor
        if "attack.mitre.org/campaigns/" in url:
            return "<CAMPAIGN>" if mask else anchor
        return anchor
    return MD_LINK.sub(repl, text)


def clean(text: str, mask: bool = False) -> str:
    t = CITATION.sub(" ", text)
    t = _collapse_links(t, mask)
    t = BARE_TID.sub(" ", t)          # identifier leakage
    return WS.sub(" ", t).strip()


def load_task_a(attack: Attack | None = None) -> list[dict]:
    a = attack or Attack()
    rows = []
    for r in a.rels:
        if r["relationship_type"] != "uses":
            continue
        if not r["source_ref"].startswith(GROUP + "--"):
            continue
        if not r["target_ref"].startswith(TECHNIQUE + "--"):
            continue
        if not a.edge_is_live(r):
            continue
        text = (r.get("description") or "").strip()
        if not text:
            continue
        g, t = a.by_id[r["source_ref"]], a.by_id[r["target_ref"]]
        rows.append({
            "rel_id": r["id"],
            "group_stix": g["id"],
            "group_id": a.stix2attack[g["id"]],
            "group_name": g["name"],
            "technique_stix": t["id"],
            "technique_id": a.stix2attack[t["id"]],
            "technique_name": t["name"],
            "is_subtechnique": bool(t.get("x_mitre_is_subtechnique")),
            "parent_id": a.stix2attack[t["id"]].split(".")[0],
            "tactics": [p["phase_name"] for p in t.get("kill_chain_phases", [])],
            "text_raw": text,
            "text": clean(text, mask=False),
            "text_masked": clean(text, mask=True),
        })
    rows.sort(key=lambda r: r["rel_id"])   # deterministic order, always
    return rows


if __name__ == "__main__":
    rows = load_task_a()
    print(f"examples: {len(rows)}")
    print(f"groups   : {len({r['group_id'] for r in rows})}")
    print(f"labels   : {len({r['technique_id'] for r in rows})}")
    print(f"\nleakage check after cleaning:")
    print(f"  texts still containing a bare T-number: "
          f"{sum(1 for r in rows if BARE_TID.search(r['text']))}")
    print(f"  texts still containing attack.mitre.org: "
          f"{sum(1 for r in rows if 'attack.mitre.org' in r['text'])}")
    print(f"\nexample:")
    e = rows[0]
    print(f"  label   : {e['technique_id']}  {e['technique_name']}")
    print(f"  group   : {e['group_id']}  {e['group_name']}")
    print(f"  raw     : {e['text_raw'][:160]}")
    print(f"  text    : {e['text'][:160]}")
    print(f"  masked  : {e['text_masked'][:160]}")
