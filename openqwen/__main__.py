"""Start openqwen: python -m openqwen --models FOLDER"""

import argparse
import os
import sys
import webbrowser
from pathlib import Path


def main() -> None:
    if sys.version_info < (3, 12):  # noqa: UP036 - started from the folder, nothing else has looked yet
        sys.exit(
            f"openqwen needs Python 3.12 or later. This is Python {sys.version.split()[0]}. README.md says how to start."
        )
    from openqwen import places, start
    from openqwen.server import App, serve

    parser = argparse.ArgumentParser(
        prog="openqwen", description="See inside an open language model while you talk to it."
    )
    parser.add_argument("--models", action="append", type=Path, metavar="FOLDER", help="a folder with model folders; may be given more than once (or OPENQWEN_MODELS, separated by a colon; otherwise ~/models, the Hugging Face cache and LM Studio's folder)")  # fmt: skip
    parser.add_argument("--data", type=Path, default=Path("~/.openqwen"), metavar="FOLDER", help="where talks, recipes and oddities are kept (~/.openqwen)")  # fmt: skip
    parser.add_argument("--port", type=int, help="8484, or the next free one")
    parser.add_argument(
        "--cpu", action="store_true", help="run the model on the processor and leave the graphics part alone"
    )
    parser.add_argument(
        "--stand-in", action="store_true", help="no model: a small program that plays one, to try the page"
    )
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()
    if args.port is not None and not 0 < args.port < 65536:
        parser.error("a port is a number from 1 to 65535")
    if problem := start.problem(args.stand_in, args.cpu):
        parser.exit(1, problem + "\n")
    if not args.stand_in and (warning := start.warning()):
        print(warning)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")  # the libraries may not ask the net for anything
    named = args.models or [Path(p) for p in os.environ.get("OPENQWEN_MODELS", "").split(":") if p]
    roots = [r.expanduser() for r in named] or places.usual()
    app = App(roots, args.data.expanduser(), stand_in=args.stand_in, cpu=args.cpu)
    try:
        server = start.listen(lambda port: serve(app, port), args.port)
    except OSError as error:
        parser.exit(1, f"{error}\n")
    if isinstance(server, int):
        url = f"http://127.0.0.1:{server}/"
        print(f"openqwen is already at {url}  End that one first to start it with other settings.")
        if not args.no_browser:
            webbrowser.open(url)
        return
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"openqwen is at {url}  (Ctrl-C ends it)", flush=True)
    if not any(folder.problem is None for folder in app.folders()):
        print(
            f"No model that it can open was found in {' and '.join(map(str, roots))}. The page says how to get one.",
            flush=True,
        )
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.model.unload()
        server.server_close()


if __name__ == "__main__":
    main()
