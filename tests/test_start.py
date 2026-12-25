"""What a first start says when something is missing."""

import contextlib
import http.server
import io
import os
import socket
import sys
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from openqwen import __main__, start
from openqwen.server import App, serve


class Missing(unittest.TestCase):
    def says(self, words, stand_in=False, cpu=False, **changes):
        real = {"system": "Darwin", "machine": "arm64", "mac_ver": ("15.1", ("", "", ""), "arm64"), **changes}
        with contextlib.ExitStack() as stack:
            for name, value in real.items():
                stack.enter_context(mock.patch.object(start.platform, name, return_value=value))
            text = start.problem(stand_in, cpu)
        if words is None:
            self.assertIsNone(text)
        else:
            self.assertIn(words, text)

    def test_the_machine(self):
        self.says(None, cpu=True)
        self.says("on a Mac", system="Linux")
        self.says("macOS 14 or later. This Mac has 13.6.1", mac_ver=("13.6.1", ("", "", ""), "arm64"))
        with mock.patch.object(start, "translated", return_value=False):
            self.says("Intel processor", machine="x86_64")
            self.says(None, machine="x86_64", stand_in=True)
        with mock.patch.object(start, "translated", return_value=True):
            self.says("Python 3.12 for Apple silicon", machine="x86_64")

    def test_no_graphics_part(self):
        with mock.patch.object(start, "metal", return_value=False):
            self.says("--cpu")
            self.says(None, cpu=True)

    def test_no_libraries(self):
        with mock.patch.object(start, "installed", return_value=None):
            self.says("mlx and mlx-vlm and transformers are not installed")
            self.says(None, stand_in=True)

    def test_other_versions_are_named(self):
        with mock.patch.object(
            start, "installed", side_effect=lambda name: "9.9" if name == "mlx-vlm" else start.TRIED[name]
        ):
            self.assertIn("mlx-vlm 9.9 (tried: 0.8.3)", start.warning())

    def test_the_tried_versions_are_those_of_the_project_file(self):
        project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
        pinned = dict(text.split("==") for text in project["dependencies"])
        self.assertEqual({name: pinned[name] for name in start.TRIED}, start.TRIED)


class Port(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def serving(self, server):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def openqwen(self):
        return self.serving(serve(App([self.root], self.root / "data", stand_in=True), 0))

    def main(self, *args):
        out, opened = io.StringIO(), []
        with (
            mock.patch.object(sys, "argv", ["openqwen", "--data", str(self.root / "d"), *args]),
            mock.patch.dict(os.environ),
            mock.patch.object(__main__.webbrowser, "open", opened.append),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            try:
                __main__.main()
            except SystemExit as end:
                return out.getvalue(), opened, end.code
        return out.getvalue(), opened, 0

    def test_a_second_start_opens_the_page_of_the_first(self):
        port = self.openqwen()
        text, opened, code = self.main("--stand-in", "--port", str(port))
        self.assertIn(f"already at http://127.0.0.1:{port}/", text)
        self.assertEqual((opened, code), ([f"http://127.0.0.1:{port}/"], 0))

    def test_another_program_on_the_wanted_port(self):
        port = self.serving(http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler))
        text, opened, code = self.main("--stand-in", "--port", str(port))
        self.assertIn(f"Port {port} cannot be used", text)
        self.assertEqual((opened, code), ([], 1))

    def test_with_no_wish_the_next_free_port_is_taken(self):
        with socket.create_server(("127.0.0.1", 0)) as other:  # it listens and never answers
            first = other.getsockname()[1]
            with mock.patch.object(start, "PORT", first), mock.patch.object(start, "running", return_value=False):
                server = start.listen(lambda port: serve(App([], self.root / "data", stand_in=True), port), None)
        self.addCleanup(server.server_close)
        self.assertGreater(server.server_address[1], first)

    def test_no_model_is_said_at_once(self):
        with mock.patch("openqwen.server.Server.serve_forever", side_effect=KeyboardInterrupt), socket.create_server(("127.0.0.1", 0)) as s:  # fmt: skip
            port = s.getsockname()[1]
            s.close()
            text, opened, _ = self.main("--cpu", "--port", str(port), "--models", str(self.root / "nothing"))
        self.assertIn("No model that it can open was found in", text)
        self.assertEqual(len(opened), 1)


if __name__ == "__main__":
    unittest.main()
