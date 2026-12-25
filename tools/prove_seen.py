"""Do the answers that the page shows under "Seen" come out again? python -m tools.prove_seen MODEL_FOLDER [--cpu]

Reads SEEN from openqwen/web/play.js (this needs node), asks the model each question the way the page does, and compares both answers with
what is written there. Ends with an error when one differs.
"""

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

PLAY = Path(__file__).parent.parent / "openqwen/web/play.js"


def seen(tree):
    """The entries for a model of this shape."""
    code = f"const {{ SEEN }} = await import({json.dumps(PLAY.as_uri())}); const tree = {json.dumps(tree)};"
    code += "console.log(JSON.stringify(SEEN.filter((s) => s.fits(tree))));"
    done = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def same(shown, said):
    """Is what the page shows the beginning of what was said? A line break counts as a space, as on the page."""
    shown, said = (" ".join(t.split()) for t in (shown, said))
    return said.startswith(shown[:-1].rstrip()) if shown.endswith("…") else said == shown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--cpu", action="store_true")
    given = parser.parse_args()
    import mlx.core as mx

    if given.cpu:
        mx.set_default_device(mx.cpu)
    from openqwen.load import load

    lab, failed = load(given.folder), 0
    rows = seen(lab.anatomy())
    for row in rows:
        said = {"normal": "", "changed": ""}

        def emit(event, said=said):
            if event["event"] == "token" and not event["thinking"]:
                said[event["side"]] += event["text"]

        settings = {"max_tokens": 100, "push": row.get("push", [])}
        lab.compare([{"role": "user", "content": row["ask"]}], row["off"], settings, emit, threading.Event())
        for side, shown in (("normal", row.get("normal")), ("changed", row["said"])):
            good = shown is None or same(shown, said[side])
            failed += not good
            if not good:
                print(
                    f"DIFFERS {row['title']}, {side}: the page shows {shown!r}, the model said {said[side]!r}",
                    flush=True,
                )
        print(f"{row['title']}: done", flush=True)
    print(f"{len(rows)} entries, {failed} answers differ")
    sys.exit(1 if failed or not rows else 0)


if __name__ == "__main__":
    main()
