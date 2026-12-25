"""Count what the answers of tools.lab say: python -m tools.tables OUT.jsonl [--heat 0.8] [--find TEXT]

One line for each set of switches: how many answers were right, by kind of question, of those that the whole model gets right; and in
how many answers the speaker called itself a machine (m) or told of a person's life (p); then how many were stuck (s), empty (e),
in another script (x) or doubted the question (d).
"""

import argparse
import json

from tools.lab import read
from tools.questions import OPEN, RIGHT, SPECIAL, marks, rule_of

ASKS = {
    ask: kind
    for kinds in (RIGHT, SPECIAL, OPEN)
    for kind, rows in kinds.items()
    for ask in (r if isinstance(r, str) else r[0] for r in rows)
}


def name_of(row):
    parts = list(row.get("off", []))
    parts += [f"push {p['layer']} x{p.get('strength', 1)} to {p['to'][:24]!r}" for p in row.get("push", [])]
    return " ".join(parts) or "whole"


def table(rows, heat=0):
    """name -> {kind: (right, asked)}, and under `marks` {kind: {mark: count, "of": asked}}"""
    rows = list(
        {(r["ask"], name_of(r), r.get("heat", 0), r.get("seed", 0)): r for r in rows}.values()
    )  # asked twice: the later one
    whole = {
        r["ask"]
        for r in rows
        if name_of(r) == "whole" and not r.get("heat") and rule_of(r["ask"]) and rule_of(r["ask"])(r["said"])
    }
    out = {}
    for r in rows:
        if r.get("heat", 0) != heat or r["ask"] not in ASKS:
            continue
        kind, here = ASKS[r["ask"]], out.setdefault(name_of(r), {"right": {}, "marks": {}})
        if r["ask"] in whole:
            got = here["right"].setdefault(kind, [0, 0])
            got[0] += rule_of(r["ask"])(r["said"])
            got[1] += 1
        seen = here["marks"].setdefault(kind, {"of": 0})
        seen["of"] += 1
        for mark in marks(r["said"]):
            seen[mark] = seen.get(mark, 0) + 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--heat", type=float, default=0)
    parser.add_argument("--find", default="")
    parser.add_argument("--json", action="store_true")
    given = parser.parse_args()
    all_of = {n: t for n, t in table(read(given.out), given.heat).items() if given.find in n}
    if given.json:
        print(json.dumps(all_of))
        return
    for name, t in all_of.items():
        right = " ".join(f"{k[:5]} {a}/{b}" for k, (a, b) in t["right"].items())
        speaker = " ".join(
            f"{k} {m['of']}:{m.get('machine', 0)}m {m.get('person', 0)}p"
            for k, m in t["marks"].items()
            if k in ("day", "life", "self")
        )
        total = {x: sum(m.get(x, 0) for m in t["marks"].values()) for x in ("stuck", "silent", "script", "doubt")}
        print(
            f"{name[:44]:44} {sum(a for a, _ in t['right'].values()):3}/{sum(b for _, b in t['right'].values()):<3} {right} | {speaker} | "
            f"{total['stuck']}s {total['silent']}e {total['script']}x {total['doubt']}d of {sum(m['of'] for m in t['marks'].values())}"
        )


if __name__ == "__main__":
    main()
