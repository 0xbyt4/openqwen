"""Make the map of a model's experts, and prove its groups by switching them off.

    python tools/prove_experts.py FOLDER --data FOLDER [--cpu] [--groups code,french] [--faces L7.E32,L19.E93] [--live]

Everything that is read or measured is kept in the data folder at once: stop it and start it again, and it goes on where it was.
Results go to `experts-proof.txt` beside the map, line by line. With `--data ~/.openqwen` the page finds the map there.
"""

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("folder", type=Path)
    options.add_argument("--data", type=Path, required=True)
    options.add_argument("--cpu", action="store_true", help="compute without the GPU")
    options.add_argument("--groups", default="all", help="names with commas, all, or none")
    options.add_argument("--faces", default="", help="experts to describe")
    options.add_argument("--live", action="store_true", help="measure what watching the experts costs an answer")
    chosen = options.parse_args()
    mx.set_cache_limit(1 << 30)
    if chosen.cpu:
        mx.set_default_device(mx.cpu)
    from openqwen import atlas, calls
    from openqwen.load import load

    folder = atlas.folder_of(chosen.data.expanduser(), chosen.folder.expanduser())
    folder.mkdir(parents=True, exist_ok=True)
    log = (folder / "experts-proof.txt").open("a", encoding="utf-8")

    def tell(*parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        print(line, file=log, flush=True)

    start = time.time()
    lab = load(chosen.folder)
    tell(f"loaded in {time.time() - start:.1f} s, {mx.get_active_memory() / 1e9:.1f} GB")
    start, last = time.time(), {}
    calls.make(lab, folder, last.update, None)
    tell(
        f"map: {last['read']} of {last['of']} texts in {folder}, {time.time() - start:.1f} s, peak {mx.get_peak_memory() / 1e9:.1f} GB"
    )
    start = time.time()
    found = atlas.Map(folder)
    seen = found.overview()
    tell(
        f"map: counted in {time.time() - start:.1f} s. {seen['words']} words, {found.size} experts, {seen['never']} never called, "
        f"the busiest tenth took {seen['busiest_tenth']:.0%} of the calls"
    )
    for row in seen["groups"]:
        chance = (
            ""
            if row["by_chance"] is None
            else (f"; {row['by_chance']:.1f} would be chosen by chance, {row['holds_by_chance'] or 0:.0%} would hold")
        )
        tell(
            f"group {row['name']:12} {len(row['members']):5} chosen, {row['hold']:5} hold on {row['told_words']} new words{chance}"
        )
    for key, group in found.groups.items():
        table = group["table"]
        for i in sorted(group["members"], key=lambda i: table.rival[i] - table.rate[i])[:3] if key != "quiet" else []:
            p = found.place(key, i)
            tell(
                f"  {key:9} {found.address(i):9} {p['calls']} of {p['words']} new words; most elsewhere "
                f"{p['elsewhere']:.1%} {p['elsewhere_kind'] or ''}"
            )
    for address in filter(None, chosen.faces.split(",")):
        face = found.face(address)
        tell(
            f"face {address}: {face['calls']} of {face['words']} words, number {face['rank']} of its layer;",
            ", ".join(f"{k['kind']} {k['calls']}/{k['words']}" for k in face["kinds"]),
        )
        tell("  often:", ", ".join(f"{o['word']!r} {o['calls']}/{o['seen']}" for o in face["often"]))
        tell("  groups:", ", ".join(g["key"] for g in face["groups"]) or "none")
    if chosen.live:
        live(lab, tell)
    keys = (
        [k for k in atlas.GROUPS if len(found.groups[k]["members"])]
        if chosen.groups == "all"
        else chosen.groups.split(",")
    )
    for key in keys if chosen.groups != "none" else []:
        start, last = time.time(), {}
        try:
            calls.weigh(lab, folder, key, last.update, None)
        except atlas.AtlasError as error:
            tell(f"proof {key}: {error}")
            continue
        result = last["result"]
        tell(f"\nproof {key}, {time.time() - start:.1f} s, calls {result['calls']}: {result['verdict']}")
        for row in result["rows"]:
            others = "  ".join(f"{how} {row[how]}" for how in ("busy", "alike", "any") if how in row)
            tell(
                f"  {'*' if row['own'] else ' '} {row['name']:20} {row['words']:5} words, surprise {row['normal']:.3f}; "
                f"off {row['off']:+.3f}  closed {row['closed']:+.3f}  {others}  worse in {row['worse_in']} of {row['texts']}"
            )


def live(lab, tell):
    """The same answer with and without the watch, in turn, so that a warmer machine does not favour one of them."""
    ask = [{"role": "user", "content": "Explain in some detail how bread is made, step by step."}]
    speeds, said = {False: [], True: []}, {}
    for turn in range(7):
        for watch in (False, True) if turn % 2 else (True, False):
            events = []
            lab.run(ask, [], {"max_tokens": 80, "calls": watch}, events.append, None)
            words = [(e["id"], e["p"]) for e in events if e["event"] == "token"]
            assert said.setdefault("words", words) == words, "watching changed the answer"
            if turn:  # the first turn warms up
                speeds[watch].append(1000 * events[-1]["seconds"] / events[-1]["tokens"])
    off, on = (float(np.median(speeds[w])) for w in (False, True))
    tell(
        f"live: {off:.2f} ms a word without the watch, {on:.2f} with it ({on / off - 1:+.1%}); medians of 6 answers of 80 words, the "
        f"same words with the same chances. Spread without: {min(speeds[False]):.2f} to {max(speeds[False]):.2f}"
    )


if __name__ == "__main__":
    main()
