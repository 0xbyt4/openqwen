"""Ask a model many questions with parts switched off, and write every answer to a file.

    python -m tools.lab MODEL_FOLDER PLAN[,PLAN] OUT.jsonl [--cpu] [--minutes 5]

A plan is one of `plans.PLANS`; several are done one after the other. Each answer is one line in OUT, written at once. What is already there is not asked again, so the same
command goes on where it was stopped. Exit code 0: the plan is finished; 75: the minutes are over and there is more to do.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path


def key_of(job):
    """What makes two jobs the same."""
    names = ("ask", "off", "push", "heat", "seed", "tokens", "thinking")
    return json.dumps([job.get(n, BLANK[n]) for n in names], ensure_ascii=False)


BLANK = {"ask": "", "off": [], "push": [], "heat": 0, "seed": 0, "tokens": 60, "thinking": False}


def read(path):
    """The answers in a file. A last line that was cut off in the middle is left out."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def answer(lab, job):
    """One answer: its text without the thought, the thought's length, how it ended."""
    events, job = [], {**BLANK, **job}
    settings = {
        "max_tokens": job["tokens"],
        "temperature": job["heat"],
        "seed": job["seed"],
        "thinking": job["thinking"],
        "push": job["push"],
    }
    messages = [{"role": "user", "content": job["ask"]}]
    lab.run(messages, job["off"], settings, events.append, threading.Event())
    said = [e for e in events if e["event"] == "token"]
    end = events[-1]
    result = {
        "said": "".join(e["text"] for e in said if not e["thinking"]),
        "end": end.get("reason", "error"),
        "words": len(said),
        "p": round(said[0]["p"], 4) if said else None,
    }
    if job["thinking"]:
        result["thought"] = "".join(e["text"] for e in said if e["thinking"])
    return result


def main():
    from tools.plans import PLANS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("plans", help=", ".join(PLANS))
    parser.add_argument("out")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--minutes", type=float, default=5)
    given = parser.parse_args()
    before = read(given.out)
    done = {key_of(row) for row in before}
    jobs = [job for plan in given.plans.split(",") for job in PLANS[plan](before) if key_of(job) not in done]
    jobs = list({key_of(job): job for job in jobs}.values())
    if not jobs:
        print("nothing left to do")
        return 0
    end = time.time() + given.minutes * 60
    import mlx.core as mx

    if given.cpu:
        mx.set_default_device(mx.cpu)
    mx.set_cache_limit(1 << 30)
    from openqwen.load import load

    lab = load(given.folder)
    count = 0
    with open(given.out, "a") as out:
        if out.tell() and not Path(given.out).read_text().endswith("\n"):
            out.write("\n")
        for job in jobs:
            if time.time() > end:
                break
            out.write(json.dumps({**job, **answer(lab, job)}, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            count += 1
    print(f"{count} answers, {len(jobs) - count} to go")
    return 0 if count >= len(jobs) else 75


if __name__ == "__main__":
    sys.exit(main())
