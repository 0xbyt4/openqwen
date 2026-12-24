import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from openqwen import memory
from openqwen.server import App, scan, serve, wait_until_ready

ASK = [{"role": "user", "content": "What is the capital of France?"}]

os.environ["OPENQWEN_STAND_IN_LOAD"] = "0"  # read by the process that plays the model


class Client:
    def __init__(self, server) -> None:
        self.port = server.server_address[1]

    def open(self, method, path, body=None, headers=None):
        link = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        head = {"Content-Type": "application/json"} if body is not None else {}
        link.request(method, path, None if body is None else json.dumps(body), {**head, **(headers or {})})
        return link, link.getresponse()

    def call(self, method, path, body=None, headers=None):
        link, reply = self.open(method, path, body, headers)
        with reply:
            data = json.loads(reply.read())
        link.close()
        return reply.status, data

    def events(self, body):
        link, reply = self.open("POST", "/api/run", body)
        with reply:
            text = reply.read().decode()
        link.close()
        return [json.loads(line[6:]) for line in text.split("\n") if line.startswith("data: ")]


class WithServer(unittest.TestCase):
    stand_in = True

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()
        self.app = App([self.root / "models"], self.root / "data", stand_in=self.stand_in)
        self.server = serve(self.app, 0)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.app.model.unload)
        self.web = Client(self.server)

    def load(self, folder="/stand-in/experts") -> None:
        status, _ = self.web.call("POST", "/api/load", {"folder": folder})
        self.assertEqual(status, 200)
        self.assertTrue(wait_until_ready(self.app, 20))


class Guard(WithServer):
    def test_only_this_page_may_ask(self) -> None:
        port = self.web.port
        for headers in ({"Host": "evil.example"}, {"Host": f"evil.example:{port}"}, {"Origin": "http://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):  # fmt: skip
            with self.subTest(headers):
                self.assertEqual(self.web.call("GET", "/api/state", headers=headers)[0], 403)
        self.assertEqual(self.web.call("GET", "/api/state", headers={"Origin": f"http://localhost:{port}"})[0], 200)

    def test_a_form_of_another_site_cannot_post(self) -> None:
        self.assertEqual(self.web.call("POST", "/api/unload", {}, {"Content-Type": "text/plain"})[0], 415)

    def test_it_listens_on_the_loopback_address_only(self) -> None:
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_files_outside_the_page_are_not_given(self) -> None:
        for path in ("/../server.py", "/%2e%2e/server.py", "/..%2fserver.py", "/%2fetc%2fpasswd"):
            self.assertEqual(self.web.call("GET", path)[0], 404)

    def test_the_page_may_run_only_its_own_scripts(self) -> None:
        link, reply = self.web.open("GET", "/")
        with reply:
            self.assertEqual(reply.status, 200)
            self.assertIn("script-src 'self'", reply.headers["Content-Security-Policy"])
            self.assertNotIn("unsafe", reply.headers["Content-Security-Policy"])
        link.close()


class Work(WithServer):
    def test_load_talk_and_unload(self) -> None:
        self.assertEqual(self.web.call("GET", "/api/anatomy")[0], 409)
        self.load()
        tree = self.web.call("GET", "/api/anatomy")[1]
        self.assertEqual([x["n"] for x in tree["layers"]], list(range(1, 41)))
        events = self.web.events({"messages": ASK})
        self.assertEqual({e["side"] for e in events}, {"normal"})
        self.assertIn("Paris", "".join(e["text"] for e in events if e["event"] == "token"))
        process = self.app.model.process
        self.assertEqual(self.web.call("POST", "/api/unload", {})[1]["state"], "empty")
        self.assertFalse(process.is_alive())

    def test_compare_names_the_first_word_that_differs(self) -> None:
        self.load()
        events = self.web.events({"messages": ASK, "off": ["L1-12.attn"], "compare": True})
        said = {s: [e["id"] for e in events if e["event"] == "token" and e["side"] == s] for s in ("normal", "changed")}
        parted = [e["i"] for e in events if e["event"] == "parted"]
        self.assertEqual(len(parted), 1)
        at = parted[0]
        self.assertEqual(said["normal"][:at], said["changed"][:at])
        self.assertNotEqual(said["normal"][at : at + 1], said["changed"][at : at + 1])

    def test_compare_with_nothing_off_never_parts(self) -> None:
        self.load()
        events = self.web.events({"messages": ASK, "off": [], "compare": True})
        self.assertFalse([e for e in events if e["event"] == "parted"])

    def test_a_wrong_address_is_named(self) -> None:
        self.load()
        events = self.web.events({"messages": ASK, "off": ["L41.attn"]})
        self.assertEqual(events[-1]["event"], "error")
        self.assertIn("L41.attn", events[-1]["text"])
        self.assertEqual(self.app.model.state, "ready")

    def test_a_push_changes_only_the_changed_side(self) -> None:
        self.load()
        push = [{"layer": 12, "from": "I am calm.", "to": "I am furious!", "strength": 2}]
        events = self.web.events({"messages": ASK, "settings": {"push": push}, "compare": True})
        said = {
            s: "".join(e["text"] for e in events if e["event"] == "token" and e["side"] == s) for s in ("normal", "changed")
        }
        self.assertIn("Paris", said["normal"])
        self.assertNotEqual(said["normal"], said["changed"])
        for wrong in ({"layer": 1}, {"layer": "1", "from": "a", "to": "b"}, "x"):
            self.assertEqual(self.web.call("POST", "/api/run", {"messages": ASK, "settings": {"push": [wrong]}})[0], 400)

    def test_a_question_waits_for_a_look_at_a_neuron(self) -> None:
        self.load()
        with mock.patch.object(self.app.model, "job", ""):
            asked = self.app.model.ask({"op": "neuron", "address": "L1.E0.N0"})
            threading.Timer(0.3, lambda: list(asked)).start()
            self.assertIn("Paris", str(self.web.events({"messages": ASK})))

    def test_stop_ends_an_endless_answer_and_a_second_run_waits_its_turn(self) -> None:
        self.load()
        endless = {"messages": ASK, "off": ["L1-40"], "settings": {"max_tokens": 5000}}
        link, reply = self.web.open("POST", "/api/run", endless)
        reply.readline()
        self.assertEqual(self.web.call("POST", "/api/run", {"messages": ASK})[0], 409)
        self.web.call("POST", "/api/stop", {})
        text = reply.read().decode()
        reply.close()
        link.close()
        self.assertIn('"reason": "stopped"', text)

    def test_a_page_that_goes_away_frees_the_model(self) -> None:
        self.load()
        link, reply = self.web.open(
            "POST", "/api/run", {"messages": ASK, "off": ["L1-40"], "settings": {"max_tokens": 8000}}
        )
        reply.readline()
        reply.close()
        link.close()
        end = time.monotonic() + 10
        while self.app.model.state != "ready" and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual(self.app.model.state, "ready")
        self.assertIn("Paris", str(self.web.events({"messages": ASK})))

    def test_when_the_process_dies_the_person_is_told(self) -> None:
        self.load()
        link, reply = self.web.open(
            "POST", "/api/run", {"messages": ASK, "off": ["L1-40"], "settings": {"max_tokens": 8000}}
        )
        reply.readline()
        self.app.model.process.kill()
        text = reply.read().decode()
        reply.close()
        link.close()
        self.assertIn('"event": "error"', text)
        state = self.web.call("GET", "/api/state")[1]
        self.assertEqual(state["state"], "empty")
        self.assertIn("ended", state["message"])

    def test_a_process_that_dies_while_idle_is_noticed(self) -> None:
        for ask in (lambda: self.web.call("POST", "/api/run", {"messages": ASK})[1]["error"], lambda: self.web.call("GET", "/api/state")[1]["message"]):  # fmt: skip
            self.load()
            self.app.model.process.kill()
            self.app.model.process.join()
            self.assertIn("ended", ask())
            self.assertEqual(self.app.model.state, "empty")
        self.load()
        with mock.patch.object(self.app.model, "notice"):  # it dies between the look at it and the question
            self.app.model.process.kill()
            self.app.model.process.join()
            self.assertEqual(self.web.call("POST", "/api/run", {"messages": ASK})[0], 409)
        self.load()

    def test_a_page_that_shows_another_model_is_told(self) -> None:
        self.load()
        for path, body in (("run", {"messages": ASK}), ("look", {"tokens": [1, 2], "position": 1}), ("find", {"kind": "text", "text": "a"})):  # fmt: skip
            status, answer = self.web.call("POST", f"/api/{path}", {**body, "folder": "/stand-in/dense"})
            self.assertEqual((status, "another page" in answer["error"]), (409, True))
        self.assertIn("Paris", str(self.web.events({"messages": ASK, "folder": "/stand-in/experts"})))

    def test_a_question_waits_for_an_answer_that_nobody_hears(self) -> None:
        """The page was loaded again in the middle of an answer, and the next question comes at once."""
        self.load()
        asked = self.app.model.ask({"op": "run", "messages": ASK, "off": ["L1-40"], "settings": {"max_tokens": 8000}, "compare": False})  # fmt: skip
        next(asked)
        asked.close()
        self.assertIn("Paris", str(self.web.events({"messages": ASK})))

    def test_look_find_and_neuron(self) -> None:
        self.load()
        rows = self.web.call("POST", "/api/look", {"tokens": [1, 2, 3], "position": 2, "off": []})[1]["layers"]
        self.assertEqual(len(rows), 40)
        self.assertEqual(self.web.call("POST", "/api/look", {"tokens": [1], "position": 3})[0], 400)
        for body in ({"kind": "text", "text": "a cat"}, {"kind": "difference", "text": "a cat", "other": "a dog"}, {"kind": "words", "words": ["cat"]}):  # fmt: skip
            found = self.web.call("POST", "/api/find", body)[1]["neurons"]
            self.assertTrue(found)
            self.assertEqual(self.web.call("GET", f"/api/neuron/{found[0]['address']}")[0], 200)
        self.assertEqual(self.web.call("GET", "/api/neuron/L99.N1")[0], 400)

    def test_what_is_kept_comes_back(self) -> None:
        name = "../a <b>name</b>/ü"
        path = "/api/oddities/" + "".join(f"%{b:02x}" for b in name.encode())
        self.assertEqual(self.web.call("PUT", path, {"off": ["L1"]})[0], 200)
        items = self.web.call("GET", "/api/oddities")[1]["items"]
        self.assertEqual([(i["name"], i["value"]) for i in items], [(name, {"off": ["L1"]})])
        self.assertEqual(self.web.call("PUT", "/api/chats/half", {"text": "\ud83d"})[0], 200)
        self.assertEqual(self.web.call("DELETE", "/api/chats/half")[0], 200)
        self.assertEqual({p.parent for p in self.root.rglob("*.json")}, {self.root / "data" / "oddities"})
        self.assertEqual(self.web.call("DELETE", path)[0], 200)
        self.assertEqual(self.web.call("GET", path)[0], 404)


class Folders(WithServer):
    stand_in = False

    def make(self, folder: Path, size: int = 1000) -> None:
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"model_type": "qwen3_5"}')
        table = {"model.a": {"dtype": "U8", "shape": [size], "data_offsets": [0, size]}, "vision_tower.b": {"dtype": "U8", "shape": [9], "data_offsets": [size, size + 9]}}  # fmt: skip
        head = json.dumps(table).encode()
        (folder / "model.safetensors").write_bytes(len(head).to_bytes(8, "little") + head)

    def test_only_folders_under_a_root_can_be_loaded(self) -> None:
        self.make(self.root / "models" / "inside")
        self.make(self.root / "outside")
        (self.root / "models" / "link").symlink_to(self.root / "outside")
        self.assertEqual([f.name for f in scan(self.app.roots)], ["inside"])
        for folder in ("outside", "models/link", "models/../outside", "models"):
            status, _ = self.web.call("POST", "/api/load", {"folder": str(self.root / folder)})
            self.assertEqual(status, 403, folder)
        self.assertEqual(self.app.model.state, "empty")

    def test_a_model_that_does_not_fit_is_refused_with_the_reason(self) -> None:
        self.make(self.root / "models" / "big", size=30_000_000_000)
        with (
            mock.patch.object(memory, "available", return_value=int(8e9)),
            mock.patch.object(memory, "biggest", return_value=[("otherprogram", int(28e9))]),
        ):
            row = self.web.call("GET", "/api/models")[1]["models"][0]
            status, answer = self.web.call("POST", "/api/load", {"folder": row["folder"]})
        self.assertEqual(status, 409)
        for text in (row["problem"], answer["error"]):
            self.assertIn("about 32 GB", text)
            self.assertIn("8.0 GB can be had", text)
            self.assertIn("otherprogram holds the most: 28 GB", text)
        self.assertIsNone(self.app.model.process)

    def test_the_loaded_model_makes_room_and_stays_when_the_next_one_does_not_fit(self) -> None:
        for name, size in (("now", 20), ("next", 24), ("huge", 60)):
            self.make(self.root / "models" / name, size=size * 10**9)
        self.app.model.folder = next(f for f in self.app.folders() if f.name == "now")
        self.app.model.state = "ready"
        with mock.patch.object(memory, "available", return_value=int(8e9)):
            rows = {r["name"]: r for r in self.web.call("GET", "/api/models")[1]["models"]}
            self.assertIsNone(rows["next"]["problem"])
            self.assertIn("28 GB can be had", rows["huge"]["problem"])
            self.assertEqual(self.web.call("POST", "/api/load", {"folder": rows["huge"]["folder"]})[0], 409)
        self.assertEqual(self.app.model.folder.name, "now")

    def test_a_type_that_the_core_does_not_know_is_refused(self) -> None:
        self.make(self.root / "models" / "other")
        (self.root / "models" / "other" / "config.json").write_text('{"model_type": "somethingelse"}')
        status, answer = self.web.call("POST", "/api/load", {"folder": str(self.root / "models" / "other")})
        self.assertEqual(status, 409)
        self.assertIn("somethingelse", answer["error"])

    def test_the_need_leaves_out_what_is_not_loaded(self) -> None:
        self.make(self.root / "models" / "m")
        self.assertEqual(memory.weights(self.root / "models" / "m"), 1000)

    def test_this_machine_says_what_is_free(self) -> None:
        self.assertGreaterEqual(memory.available(), 0)
        name, size = memory.biggest()[0]
        self.assertTrue(name)
        self.assertGreater(size, 1_000_000)


SMALL = os.environ.get("OPENQWEN_SMALL")


@unittest.skipUnless(SMALL, "OPENQWEN_SMALL names the folder of a small model")
class Real(WithServer):
    """The whole way with a real model on the processor."""

    stand_in = False

    def test_a_real_model_answers_is_changed_and_goes(self) -> None:
        self.app.roots, self.app.model.cpu = [Path(SMALL).parent], True
        self.assertEqual(self.web.call("POST", "/api/load", {"folder": SMALL})[0], 200)
        self.assertTrue(wait_until_ready(self.app, 60), self.app.model.message)
        few = {"max_tokens": 12}
        events = self.web.events({"messages": ASK, "off": ["L1-8.mlp"], "compare": True, "settings": few})
        words = {s: [e for e in events if e["event"] == "token" and e["side"] == s] for s in ("normal", "changed")}
        self.assertIn("Paris", "".join(e["text"] for e in words["normal"]))
        self.assertNotEqual([e["id"] for e in words["normal"]], [e["id"] for e in words["changed"]])
        start = next(e for e in events if e["event"] == "start")
        tokens = [*start["ids"], words["normal"][0]["id"]]
        seen = self.web.call("POST", "/api/look", {"tokens": tokens, "position": len(start["ids"])})[1]
        self.assertEqual(seen["layers"][-1]["rank_of_token"], 0)
        self.assertIn("up", self.web.call("GET", "/api/neuron/L12.N401")[1])
        self.assertIn("L99", self.web.events({"messages": ASK, "off": ["L99"]})[-1]["text"])
        process = self.app.model.process
        self.web.call("POST", "/api/unload", {})
        self.assertFalse(process.is_alive())


if __name__ == "__main__":
    unittest.main()
