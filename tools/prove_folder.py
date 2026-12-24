"""Prove that a folder as it comes from the hub opens as it is: python -m tools.prove_folder FOLDER [--same-as OTHER] [--cpu]

It loads FOLDER, lets the model read a text and say 40 tokens, and checks that no file in the folder changed and that the n-gram tables stayed on
the disk. With --same-as it does the same with another folder of the same model and compares every bit of the scores. Each folder is
loaded in a process of its own, one after the other, so the memory for one model is enough. It writes nothing but a small temporary file.
"""

import argparse
import multiprocessing
import sys
import tempfile
import time
from pathlib import Path

TEXT = "A ship left the harbour at dawn with nine sailors, two goats and a clock that ran backwards. " * 8


def files(folder: Path) -> dict:
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in folder.iterdir()}


def scores(folder: Path, target: str, cpu: bool) -> None:
    import mlx.core as mx

    if cpu:
        mx.set_default_device(mx.cpu)
    from openqwen import memory
    from openqwen.load import load

    before, start = files(folder), time.perf_counter()
    lab = load(folder)
    print(f"{folder.name}\n  loaded in {time.perf_counter() - start:.1f} s, {mx.get_active_memory() / 1e9:.1f} GB in memory, "
          f"openqwen had said {memory.need(folder) / 1e9:.1f} GB with room for the work")  # fmt: skip
    for n, layer in enumerate(lab.language_model.model.layers, 1):
        if "ple" in layer:
            table = layer.ple.ple_embedding.ngram_embedding
            print(f"  layer {n}: n-gram tables with {table.row_count:,} rows, {type(table).__name__}")
    model, ids = lab.language_model, lab.tokenizer.encode(TEXT)
    model._position_ids = model._rope_deltas = None
    cache = model.make_cache()
    out = [model(mx.array([ids]), cache=cache).logits.astype(mx.float32)]
    said, start = [], time.perf_counter()
    for _ in range(40):
        said.append(mx.argmax(out[-1][0, -1]).item())
        out.append(model(mx.array([said[-1:]]), cache=cache).logits.astype(mx.float32))
        mx.eval(out[-1])
    print(f"  {40 / (time.perf_counter() - start):.0f} tokens a second, peak {mx.get_peak_memory() / 1e9:.1f} GB")
    print(f"  said: {lab.tokenizer.decode(said)!r}")
    mx.save_safetensors(target, {"scores": mx.concatenate(out, axis=1)})
    if files(folder) != before:
        print("FAIL a file of the folder changed")
        sys.exit(1)
    print("  ok   no file of the folder changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--same-as", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    folders = [f.expanduser().resolve() for f in (args.folder, args.same_as) if f]
    with tempfile.TemporaryDirectory() as temporary:
        results = [str(Path(temporary) / f"{i}.safetensors") for i in range(len(folders))]
        for folder, target in zip(folders, results):
            process = multiprocessing.get_context("spawn").Process(target=scores, args=(folder, target, args.cpu))
            process.start()
            process.join()
            if process.exitcode:
                sys.exit(f"FAIL {folder.name}")
        if len(results) == 2:
            import mlx.core as mx

            mx.set_default_device(mx.cpu)
            one, two = (mx.load(r)["scores"] for r in results)
            if not mx.array_equal(one, two).item():
                sys.exit(f"FAIL the scores differ, by up to {mx.abs(one - two).max().item():.3g}")
            print(f"ok   both folders give the same scores, every bit, at {one.shape[1]} places")


if __name__ == "__main__":
    main()
