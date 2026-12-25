"""Ask a model many questions with parts switched off, and write every answer to a file.

    python -m tools.lab MODEL_FOLDER PLAN[,PLAN] OUT.jsonl [--cpu] [--minutes 5]

A plan is one of `plans.PLANS`; several are done one after the other. Each answer is one line in OUT, written at once. What is already there is not asked again, so the same
command goes on where it was stopped. With `--rows` above 1, that many differently changed models answer one question at once, each in a row of its own. That is several times faster. The
numbers are rounded a little differently then, so where two words are nearly equally likely an answer can differ from the page's.

Exit code 0: the plan is finished; 75: the minutes are over and there is more to do.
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


def together(lab, jobs):
    """Several jobs with one question at once, the likeliest word each time: every row has its own switches and pushes.

    Not for jobs with a time (`timed`): a clock hears the words of one answer.
    """
    import mlx.core as mx

    from openqwen.push import pushes
    from openqwen.run import _prompt, _settings
    from openqwen.when import Clock

    first = {**BLANK, **jobs[0]}
    prompt = _prompt(lab, [{"role": "user", "content": first["ask"]}], False)
    clock = Clock(lab, prompt)
    changes = {}  # point -> [(row, listener), ...]
    for row, job in enumerate(jobs):
        push = _settings({"push": job.get("push", [])})["push"]
        for point, listener in lab.listeners(job.get("off", [])) + pushes(lab, push, clock):
            changes.setdefault(point, []).append((row, listener))

    def listen(name, value, about):
        rows = [value[i : i + 1] for i in range(len(jobs))]
        for i, change in changes[name]:
            mine = {k: v[i : i + 1] if isinstance(v, mx.array) else v for k, v in about.items()}
            new = change(name, rows[i], mine)
            rows[i] = rows[i] if new is None else new
        return mx.concatenate(rows)

    model = lab.language_model
    model._position_ids = model._rope_deltas = None
    cache, ids = model.make_cache(), mx.array([prompt] * len(jobs))
    said, ends, chance = [[] for _ in jobs], [None] * len(jobs), None
    pairs = [(point, listen) for point in changes]
    with lab.lock, lab.points.listening(*pairs):
        for _ in range(first["tokens"]):
            scores = model(ids, cache=cache, logits_to_keep=1).logits[:, -1].astype(mx.float32)
            best = mx.argmax(scores, axis=-1)
            p, sane = mx.softmax(scores, axis=-1).max(axis=-1), mx.isfinite(scores.sum(axis=-1))
            mx.eval(best, p, sane, [c.state for c in cache])
            chance = chance or p.tolist()
            for i, (token, good) in enumerate(zip(best.tolist(), sane.tolist(), strict=True)):
                if ends[i] is None and (not good or token in lab.ends):
                    ends[i] = "stop" if good else "error"
                elif ends[i] is None:
                    said[i].append(token)
            if all(ends):
                break
            ids = best[:, None]
    marks = [lab.tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>")]
    return [
        {
            "said": lab.tokenizer.decode(_aloud(tokens, *marks)),
            "end": end or "length",
            "words": len(tokens),
            "p": round(chance[i], 4) if tokens else None,
            "rows": len(jobs),
        }
        for i, (tokens, end) in enumerate(zip(said, ends, strict=True))
    ]


def _aloud(tokens, opened, closed):
    """The words outside a thought."""
    thinking, said = False, []
    for token in tokens:
        if token in (opened, closed):
            thinking = token == opened
        elif not thinking:
            said.append(token)
    return said


def timed(job):
    """Does some switch or push of this job work only for a time?"""
    return any("@" in address for address in job.get("off", [])) or any(one.get("when") for one in job.get("push", []))


def groups(jobs, rows):
    """The jobs in lots that can be answered at once: the same question, no luck, no thought, no times."""
    lots = {}
    for i, job in enumerate(jobs):
        full = {**BLANK, **job}
        alone = rows < 2 or full["heat"] or full["thinking"] or timed(job)
        lots.setdefault(i if alone else (full["ask"], full["tokens"]), []).append(job)
    return [lot[i : i + max(rows, 1)] for lot in lots.values() for i in range(0, len(lot), max(rows, 1))]


def main():
    from tools.plans import PLANS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("plans", help=", ".join(PLANS))
    parser.add_argument("out")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--rows", type=int, default=12)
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
        for lot in groups(jobs, given.rows):
            if time.time() > end:
                break
            answers = [answer(lab, lot[0])] if len(lot) == 1 else together(lab, lot)
            out.writelines(
                json.dumps({**job, **got}, ensure_ascii=False) + "\n" for job, got in zip(lot, answers, strict=True)
            )
            out.flush()
            os.fsync(out.fileno())
            count += len(lot)
    print(f"{count} answers, {len(jobs) - count} to go")
    return 0 if count >= len(jobs) else 75


if __name__ == "__main__":
    sys.exit(main())
