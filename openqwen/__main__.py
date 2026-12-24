"""Start openqwen: python -m openqwen --models FOLDER"""

import argparse
import os
import webbrowser
from pathlib import Path

from openqwen.server import App, serve


def main() -> None:
    parser = argparse.ArgumentParser(prog="openqwen", description="See inside an open language model while you talk to it.")
    parser.add_argument("--models", action="append", type=Path, metavar="FOLDER", help="a folder with model folders; may be given more than once (or OPENQWEN_MODELS, separated by a colon; otherwise ~/models)")  # fmt: skip
    parser.add_argument("--data", type=Path, default=Path("~/.openqwen"), metavar="FOLDER", help="where talks, recipes and oddities are kept (~/.openqwen)")  # fmt: skip
    parser.add_argument("--port", type=int, default=8484)
    parser.add_argument(
        "--cpu", action="store_true", help="run the model on the processor and leave the graphics part alone"
    )
    parser.add_argument("--stand-in", action="store_true", help="no model: a small program that plays one, to try the page")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()
    roots = args.models or [Path(p) for p in os.environ.get("OPENQWEN_MODELS", "~/models").split(":") if p]
    app = App([r.expanduser() for r in roots], args.data.expanduser(), stand_in=args.stand_in, cpu=args.cpu)
    try:
        server = serve(app, args.port)
    except OSError as error:
        parser.exit(1, f"Port {args.port} cannot be used ({error.strerror}). Give another one with --port.\n")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"openqwen is at {url}  (Ctrl-C ends it)", flush=True)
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
