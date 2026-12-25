import http.client
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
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

    def events(self, body, path="/api/run"):
        link, reply = self.open("POST", path, body)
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


class Levers(WithServer):
    """Times, noise, and states of one run in another."""

    def setUp(self) -> None:
        super().setUp()
        self.load()

    def refused(self, path, body) -> str:
        status, reply = self.web.call("POST", path, body)
        self.assertEqual(status, 400, reply)
        return reply["error"]

    def test_a_push_keeps_its_time(self) -> None:
        push = {"layer": 9, "from": "a", "to": "b", "strength": 30, "when": "4-6"}
        body = {"messages": ASK, "off": [], "settings": {"push": [push]}, "compare": True}
        found = [e for e in self.web.events(body) if e["event"] == "token"]
        said = {side: [e["text"] for e in found if e["side"] == side] for side in ("normal", "changed")}
        same = [a == b for a, b in zip(said["normal"], said["changed"], strict=True)]
        self.assertTrue(all(same[:3] + same[6:]))
        self.assertEqual([e["when"] for e in found if e["side"] == "changed"][:4], ["@1", "@2", "@3", "@4"])
        self.assertIn("time", self.refused("/api/run", {**body, "settings": {"push": [{**push, "when": 4}]}}))

    def test_how_much_noise_each_layer_takes(self) -> None:
        found = self.web.events({"tokens": [1, 2, 3], "start": 2}, "/api/sober")
        self.assertEqual([e["n"] for e in found if e["event"] == "limit"], list(range(1, 41)))
        self.assertEqual(found[-1]["event"], "end")
        self.refused("/api/sober", {"tokens": [1, 2], "start": 2})
        self.refused("/api/sober", {"tokens": [1, 2, 3], "start": 1, "part": ".E3"})

    def test_the_damage_is_found_and_healed(self) -> None:
        body = {"messages": ASK, "off": ["L10-14"]}
        found = self.web.events(body, "/api/damage")
        self.assertEqual((found[0]["event"], found[-1]["event"], found[-1]["whole_from"]), ("start", "end", 14))
        self.assertEqual(sum(e["event"] == "place" for e in found), 5 * 40)
        healed = self.web.events({**body, "layer": 14, "way": "all"}, "/api/heal")
        self.assertIn("Paris", "".join(e.get("text", "") for e in healed))
        self.assertEqual(self.web.events({"messages": ASK, "off": []}, "/api/damage")[0]["event"], "error")
        for wrong in ({}, {"layer": "3"}, {"layer": 3, "way": "x"}):
            self.refused("/api/heal", {**body, **wrong})

    def test_a_thought_is_transplanted(self) -> None:
        body = {"giver": "Count from 1 to 20.", "taker": "What is the capital of France?"}
        found = self.web.events(body, "/api/transplant")
        self.assertEqual([e["layer"] for e in found if e["event"] == "place"], list(range(1, 41)))
        self.assertEqual({e["says"] for e in found if e["event"] == "place"}, {"taker", "other", "giver"})
        one = self.web.events(
            {**body, "layers": [20], "words": 5, "take": {"from": "Count", "to": "capital"}}, "/api/transplant"
        )
        self.assertEqual((len(one), one[0]["follow"]), (3, False))
        for wrong in (
            {"giver": ""},
            {"take": "half"},
            {"take": {"from": "a"}},
            {"layers": []},
            {"layers": ["3"]},
            {"follow": 1},
        ):
            with self.subTest(wrong):
                self.refused("/api/transplant", {**body, **wrong})


class TwoPages(WithServer):
    def test_a_duplicated_tab_does_not_overwrite_the_others_talk(self) -> None:
        put = lambda seen, value: self.web.call("PUT", f"/api/chats/talk?seen={seen}", value)  # noqa: E731
        status, first = put(0, {"turns": [1]})
        self.assertEqual(status, 200)
        status, mine = put(repr(first["saved"]), {"turns": [1, 2]})  # one tab goes on
        self.assertEqual(status, 200)
        status, said = put(repr(first["saved"]), {"turns": [1, 3]})  # its double knows only the first state
        self.assertEqual((status, "Nothing was overwritten" in said["error"]), (412, True))
        self.assertEqual(put(0, {})[0], 412)
        self.assertEqual(put("x", {})[0], 400)
        self.assertEqual(self.web.call("GET", "/api/chats/talk")[1]["value"], {"turns": [1, 2]})
        self.web.call("DELETE", "/api/chats/talk")
        self.assertEqual(put(repr(mine["saved"]), {})[0], 412)  # what a person threw away does not come back
        self.assertEqual(self.web.call("PUT", "/api/chats/talk", {})[0], 200)

    def test_a_part_of_another_model_is_not_told_as_mine(self) -> None:
        self.load()
        for path in ("/api/neuron/L2.E1.N3", "/api/experts"):
            self.assertEqual(self.web.call("GET", path + "?folder=/stand-in/experts")[0], 200)
            self.assertEqual(self.web.call("GET", path)[0], 200)
            status, said = self.web.call("GET", path + "?folder=/stand-in/other")
            self.assertEqual((status, "another page opened it" in said["error"]), (409, True))
        self.assertEqual(self.web.call("POST", "/api/habits", {"folder": "/stand-in/other"})[0], 409)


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

    def test_a_look_back_and_its_mistakes(self) -> None:
        self.load()
        ids = [e["id"] for e in self.web.events({"messages": ASK}) if e["event"] == "token"]
        ask = {"tokens": ids, "position": 5, "start": 2}
        for layer, head in ((None, None), (4, None), (4, 3)):
            status, seen = self.web.call("POST", "/api/gaze", {**ask, "layer": layer, "head": head, "texts": True})
            self.assertEqual((status, len(seen["looked"]), len(seen["texts"])), (200, 5, len(ids)))
            self.assertEqual(
                self.web.call("POST", "/api/mattered", {**ask, "layer": layer, "head": head, "places": [1]})[1]["rows"][
                    0
                ]["place"],
                1,
            )
        self.assertTrue(self.web.call("POST", "/api/habits", {})[1]["heads"])
        for wrong in ({"position": 0}, {"layer": "4"}, {"head": -1}, {"off": "L4"}, {"push": [1]}):
            self.assertEqual(self.web.call("POST", "/api/gaze", {**ask, **wrong})[0], 400, wrong)
        self.assertEqual(self.web.call("POST", "/api/mattered", {**ask, "places": []})[0], 400)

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
            s: "".join(e["text"] for e in events if e["event"] == "token" and e["side"] == s)
            for s in ("normal", "changed")
        }
        self.assertIn("Paris", said["normal"])
        self.assertNotEqual(said["normal"], said["changed"])
        for wrong in ({"layer": 1}, {"layer": "1", "from": "a", "to": "b"}, "x"):
            self.assertEqual(
                self.web.call("POST", "/api/run", {"messages": ASK, "settings": {"push": [wrong]}})[0], 400
            )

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

    def test_two_pages_that_load_at_once_start_one_process(self) -> None:
        before = set(multiprocessing.active_children())
        with ThreadPoolExecutor(6) as pages:
            folders = ["/stand-in/experts", "/stand-in/dense"] * 3
            replies = list(pages.map(lambda f: self.web.call("POST", "/api/load", {"folder": f})[0], folders))
            self.assertLessEqual(len(set(multiprocessing.active_children()) - before), 1)
        self.assertIn(200, replies)
        self.assertTrue(wait_until_ready(self.app, 20))
        self.assertEqual(set(multiprocessing.active_children()) - before, {self.app.model.process})

    def test_a_process_that_does_not_end_is_not_forgotten(self) -> None:
        self.load()
        real, stuck = self.app.model.process, mock.Mock()
        stuck.is_alive.return_value = True
        self.app.model.process = stuck
        self.assertEqual(self.web.call("POST", "/api/load", {"folder": "/stand-in/dense"})[0], 409)
        self.assertIs(self.app.model.process, stuck)
        self.app.model.process = real

    def test_the_model_goes_when_the_server_is_killed(self) -> None:
        for wait in ("0", "60"):  # with a model that is there, and in the middle of a load
            with self.subTest(wait):
                code = (
                    "import sys, time\nfrom pathlib import Path\nfrom openqwen.server import App\n"
                    "if __name__ == '__main__':\n app = App([], Path(sys.argv[1]), stand_in=True)\n"
                    " app.load('/stand-in/dense')\n print(app.model.process.pid, flush=True)\n time.sleep(60)\n"
                )
                file = self.root / "serve.py"
                file.write_text(code)
                env = {**os.environ, "PYTHONPATH": os.getcwd(), "OPENQWEN_STAND_IN_LOAD": wait}
                server = subprocess.Popen([sys.executable, str(file), str(self.root)], stdout=subprocess.PIPE, env=env)
                pid = int(server.stdout.readline())
                time.sleep(1.5)
                os.kill(pid, 0)  # it is there
                server.kill()
                server.wait()
                server.stdout.close()
                end = time.monotonic() + 10
                with self.assertRaises(ProcessLookupError):
                    while time.monotonic() < end:
                        os.kill(pid, 0)
                        time.sleep(0.05)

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

    def test_a_question_does_not_wait_for_the_map_of_the_experts(self) -> None:
        """That takes minutes: the person must hear at once that the model is at work."""
        self.load()
        for job in ("run", "hunt", "map", "weigh"):
            with self.subTest(job), mock.patch.multiple(self.app.model, state="running", job=job):
                began = time.monotonic()
                self.assertEqual(self.web.call("POST", "/api/run", {"messages": ASK})[0], 409)
                self.assertLess(time.monotonic() - began, 5)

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

    def test_a_hunt_streams_its_steps_and_ends(self) -> None:
        self.load()
        body = {"messages": [{"role": "user", "content": "The capital of France?"}], "word": "Paris", "off": []}
        events = self.web.events(body, "/api/hunt")
        self.assertEqual(events[0]["step"], "start")
        self.assertEqual((events[-1]["event"], events[-1]["reason"]), ("hunted", "found"))
        self.assertIn("stand-in", events[-1]["note"])
        self.assertIn("does not say Rome", self.web.events({**body, "word": "Rome"}, "/api/hunt")[-1]["text"])
        for wrong in (
            {"word": ""},
            {"messages": []},
            {"off": "L1"},
            {"settings": {"keep": "x"}},
            {"settings": {"to": 5}},
        ):
            self.assertEqual(self.web.call("POST", "/api/hunt", {**body, **wrong})[0], 400, wrong)

    def test_the_map_of_the_experts_is_made_once_and_read_while_the_model_works(self) -> None:
        self.load()
        self.assertEqual(self.web.call("GET", "/api/experts"), (200, {"made": False, "read": 0, "of": 90}))
        self.assertEqual(self.web.call("GET", "/api/experts/L3.E7")[0], 404)
        for path, body, last in (("map", {}, "end"), ("weigh", {"group": "code"}, "weighed")):
            told = self.web.events(body, f"/api/experts/{path}")
            self.assertIn(last, [e["event"] for e in told], told[-1])
        status, seen = self.web.call("GET", "/api/experts")
        self.assertEqual((status, seen["made"], len(seen["calls"])), (200, True, 10240))
        code = seen["groups"][0]
        self.assertEqual(code["weighed"]["members"], len(code["members"]))
        layer, expert = divmod(code["members"][0], 256)
        status, face = self.web.call("GET", f"/api/experts/L{layer + 1}.E{expert}")
        self.assertIn("code", [g["key"] for g in face["groups"]])
        self.assertIn("error", [e["event"] for e in self.web.events({"group": "cats"}, "/api/experts/weigh")])

    def test_the_called_experts_come_only_when_asked_for(self) -> None:
        self.load()
        for calls in (False, True):
            events = self.web.events({"messages": ASK, "settings": {"calls": calls}, "off": []})
            told = [len(e.get("calls", [])) for e in events if e["event"] == "token"]
            self.assertEqual(set(told), {320 if calls else 0})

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
        with (folder / "model.safetensors").open("wb") as file:
            file.write(len(head).to_bytes(8, "little") + head)
            file.truncate(8 + len(head) + size + 9)  # a file with a hole: it takes no room on the disk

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
            mock.patch.object(memory, "total", return_value=int(48e9)),
        ):
            row = self.web.call("GET", "/api/models")[1]["models"][0]
            status, answer = self.web.call("POST", "/api/load", {"folder": row["folder"]})
        self.assertEqual(status, 409)
        for text in (row["problem"], answer["error"]):
            self.assertIn("about 32 GB", text)
            self.assertIn("8.0 GB can be had", text)
            self.assertIn("otherprogram holds the most: 28 GB", text)
        self.assertIsNone(self.app.model.process)

    def test_a_model_larger_than_the_mac_does_not_ask_to_close_programs(self) -> None:
        with mock.patch.object(memory, "total", return_value=int(16e9)):
            text = memory.refusal(int(24e9), int(8e9), [("otherprogram", int(5e9))])
        self.assertIn("this Mac has 16 GB", text)
        self.assertNotIn("otherprogram", text)

    def test_a_folder_with_a_gguf_file_says_why_it_cannot_be_opened(self) -> None:
        folder = self.root / "models" / "other-form"
        folder.mkdir(parents=True)
        (folder / "model.gguf").write_bytes(b"GGUF")
        row = self.web.call("GET", "/api/models")[1]["models"][0]
        self.assertEqual((row["name"], row["opens"]), ("other-form", False))
        self.assertIn("GGUF", row["problem"])

    def test_the_loaded_model_makes_room_and_stays_when_the_next_one_does_not_fit(self) -> None:
        for name, size in (("now", 20), ("next", 24), ("huge", 60)):
            self.make(self.root / "models" / name, size=size * 10**9)
        self.app.model.folder = next(f for f in self.app.folders() if f.name == "now")
        self.app.model.state = "ready"
        plenty = mock.patch.object(memory, "total", return_value=int(96e9))
        with plenty, mock.patch.object(memory, "available", return_value=int(8e9)):
            rows = {r["name"]: r for r in self.web.call("GET", "/api/models")[1]["models"]}
            self.assertIsNone(rows["next"]["problem"])
            self.assertIn("28 GB can be had", rows["huge"]["problem"])
            self.assertEqual(self.web.call("POST", "/api/load", {"folder": rows["huge"]["folder"]})[0], 409)
        self.assertEqual(self.app.model.folder.name, "now")

    def test_one_load_at_a_time_on_this_machine_and_the_memory_is_counted_then(self) -> None:
        self.make(self.root / "models" / "big", size=10**10)
        folder, order = self.root / "models" / "big", []
        free = [int(20e9)]

        def load(name: str) -> None:
            try:
                with memory.turn(folder):
                    order.append(f"{name} begins")
                    time.sleep(0.3)
                    free[0] -= int(12e9)
                    order.append(f"{name} ends")
            except MemoryError as error:
                order.append(str(error))

        with mock.patch.object(memory, "available", side_effect=lambda: free[0]), ThreadPoolExecutor(2) as two:
            list(two.map(load, ("a", "b")))
        first = order[0][0]
        self.assertEqual(order[:2], [f"{first} begins", f"{first} ends"])
        self.assertIn("8.0 GB can be had", order[2])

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
