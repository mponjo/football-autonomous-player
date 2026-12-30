"""Tests the bridge's own logic with a pretend phone: a whole made-up match, a cable drop, saving.

Everything is written to a temporary folder. No real result or file is changed.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION" / "bridge"), str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE"),
                str(Path(__file__).parent)]
import mcp_server as server  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from learning import analytics, experiments, findings, store  # noqa: E402
from opponent import model as opponent_model  # noqa: E402
from perception.vision import sample_colour  # noqa: E402
from test_engine import CONTROLS, FakeLink, draw  # noqa: E402

FRAME = draw([(400, 300), (620, 200)], [(700, 300)], (412, 330))


class PretendLink(FakeLink):
    failures = 0

    def __init__(self, adb=None, *video):
        super().__init__(FRAME)
        self.adb, self.alive, self.error = adb, False, None

    def start(self):
        if PretendLink.failures:
            PretendLink.failures -= 1
            raise server.PhoneError("cable out")
        self.alive = True
        return self

    def wait_frame(self, after, timeout):
        return super().wait_frame(after, timeout) if self.alive else None

    def stop(self):
        self.alive = False


class PretendGuard:
    checked = 1

    def __init__(self, adb):
        pass

    def __call__(self):
        pass

    def close(self):
        pass


class BridgeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = self.base = Path(folder.name)
        notes = {k: base / f"{k}.md" for k in store.NOTES}
        for path in notes.values():
            path.write_text("# test\n", encoding="utf-8")
        adb = SimpleNamespace(foreground=lambda: "game", cfg={"game_package": "game", "name": "Pretend"})
        for target, name, value in (
                (server, "ScrcpyLink", PretendLink), (server, "Adb", lambda: adb), (server, "DECISION_LOG", base / "d.jsonl"),
                (server.session, "Guard", PretendGuard), (server.session, "is_granted", lambda: True),
                (server.capture, "save", lambda frame, label: Path("pretend.jpg")),
                (store, "HISTORY", base / "h.json"), (store, "WEIGHTS", base / "w.json"), (store, "REPORTS", base),
                (store, "NOTES", notes), (analytics, "FILE", base / "a" / "s.md"),
                (experiments, "FILE", base / "e" / "e.json"), (findings, "FOLDER", base / "k"),
                (findings, "FILE", base / "k" / "f.json"), (opponent_model, "FOLDER", base / "o"),
                (server.time, "sleep", lambda s, real=time.sleep: real(min(s, .05)))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        server.bridge = server.Bridge()
        self.addCleanup(lambda: server.bridge.close())
        server.bridge.controls = json.loads(json.dumps(CONTROLS))
        server.bridge.calibration = {"tolerance": 22, "my_kit": [sample_colour(FRAME, 400 / 1280, 300 / 596)],
                                     "opponent_kit": [sample_colour(FRAME, 700 / 1280, 300 / 596)]}

    def begin(self):
        server.confirm_offline_match("pretend COM match", True)
        server.meet_opponent("Pretend COM")
        server.set_match_situation(1, 0, 80)
        server.start_autopilot("right", "possession")

    def test_reconnects_and_goes_on(self):
        self.begin()
        server.bridge.link.error, server.bridge.link.alive = "cable", False
        deadline = time.time() + 5
        while server.bridge.pilot.running and time.time() < deadline:
            time.sleep(.05)
        self.assertTrue(server.bridge.pilot.stop_reason.startswith("phone link lost"))
        PretendLink.failures = 4  # the first watch gives up after three tries, the second succeeds
        self.assertRaises(ToolError, server.watch, 1)
        report = json.loads(server.watch(1)[0])
        self.assertTrue(report["running"], report)
        pilot = server.bridge.pilot
        self.assertEqual((pilot.engine.style, pilot.engine.lead, pilot.engine.minute, pilot.opponent.name),
                         ("possession", 1, 80, "Pretend COM"))

    def test_whole_match_is_saved_once(self):
        server.start_experiment("q", "h", "a", "b", "won")
        self.begin()
        server.watch(1)
        self.assertIn("options", json.loads(server.explain_decision()))
        server.stop_autopilot("full time")
        match = dict(opponent="Pretend COM", completed=True, goals_for=2, goals_against=1, strengths=["x"],
                     mistakes=["late switch"], next_plan="switch earlier", formation="4-2-1-3", shots=6)
        with self.assertRaisesRegex(ToolError, "Nothing was saved"):
            server.record_match(**match, experiment_variant="C", experiment_success=True)
        self.assertEqual(store.matches(), [])
        saved = json.loads(server.record_match(**match, experiment_variant="A", experiment_success=True))
        self.assertEqual(saved["experiment"]["verdict"], "not enough matches")
        self.assertEqual(json.loads(server.performance())["wins"], 1)
        self.assertTrue((self.base / "o" / "pretend_com.json").exists())
        self.assertEqual(json.loads(server.experiment_status())["play_next"], "B")
        with self.assertRaisesRegex(ToolError, "confirm_offline_match"):
            server.start_autopilot("right")  # every match is confirmed again


if __name__ == "__main__":
    unittest.main()
