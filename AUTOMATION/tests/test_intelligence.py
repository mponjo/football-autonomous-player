"""Intelligence stress test: made-up situations with a clear right answer.

It proves the reasoning behaves as designed. It does not prove that Claude plays
well: that needs real matches. Writes PERFORMANCE ANALYTICS/stress_test.md.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE"), str(Path(__file__).parent)]

import numpy as np  # noqa: E402

from action_controller.actions import ActionController  # noqa: E402
from autopilot import Autopilot  # noqa: E402
from decision_engine.engine import Decision, DecisionEngine  # noqa: E402
from decision_engine.prediction import pass_chance  # noqa: E402
from game_state.state import GameState, StateTracker  # noqa: E402
from learning import analytics, experiments, findings  # noqa: E402
from opponent import model as opponent_model  # noqa: E402
from opponent.model import OpponentModel  # noqa: E402
from perception.vision import Scene  # noqa: E402
from test_engine import CONTROLS, FakeLink, draw, vision_for  # noqa: E402
from touch_controller.touch import TouchController  # noqa: E402

H = 298


def attack(**values):
    base = dict(phase="attack", ball=(300, 150), ball_seen_ago=0, me=(300, 150), mine=[(300, 150)], theirs=[],
                progress=.5, lateral=.5)
    state = GameState(**{**base, **values})
    if state.theirs and "pressure" not in values:
        state.pressure = min(((x - 300) ** 2 + (y - 150) ** 2) ** .5 for x, y in state.theirs)
    return state


class ReasoningTest(unittest.TestCase):
    def test_explains_why_one_option_is_better(self):
        """Explain why one attacking option is better than another"""
        state = attack(mine=[(300, 150), (420, 60), (420, 240)], theirs=[(360, 105), (415, 65), (270, 150)])
        story = DecisionEngine().explain(state)
        self.assertIn("beats", story["choice"])
        best = story["options"][0]
        for key in ("worth", "chance", "gain", "risk"):
            self.assertIn(key, best)
        blocked = pass_chance(state, (420, 60), 1)
        self.assertLess(blocked, .2)
        self.assertGreater(pass_chance(state, (420, 240), 2), .7)

    def test_dangerous_defence(self):
        """Identify dangerous defensive situations"""
        engine = DecisionEngine()
        calm = GameState(phase="defend", ball=(400, 150), me=(300, 150), mine=[(300, 150), (250, 80), (250, 220), (200, 150)],
                         theirs=[(400, 150)], progress=.75, lateral=.2)
        bad = GameState(phase="defend", ball=(300, 150), me=(420, 150), mine=[(420, 150), (250, 90)],
                        theirs=[(300, 150), (240, 200), (230, 110)], theirs_vel=[(0, 0), (-60, 0), (-60, 0)],
                        progress=.2, lateral=.5)
        engine.decide(calm)
        self.assertLess(engine.situation.danger, .4)
        engine.decide(bad)
        self.assertEqual(engine.situation.intent, "protect_goal")
        self.assertGreater(engine.situation.danger, .8)
        self.assertGreaterEqual(len(engine.situation.reasons), 3)

    def test_keeps_the_ball(self):
        """Recognize when possession should be retained"""
        state = attack(mine=[(300, 150), (215, 210), (430, 150)], possession_age=20, progress=.4,
                       theirs=[(328, 150), (380, 140), (425, 160), (400, 90), (400, 220)])
        engine = DecisionEngine()
        choice = engine.decide(state)
        self.assertEqual(engine.situation.intent, "retain")
        self.assertLess(choice.direction[0], 0.3, f"should not force it forward: {choice}")

    def test_counterattacks(self):
        """Recognize when an immediate counterattack is appropriate"""
        state = attack(mine=[(300, 150), (420, 90), (420, 230)], mine_vel=[(0, 0), (60, 0), (60, 0)],
                       theirs=[(500, 160), (200, 100), (180, 200), (220, 160)], possession_age=1)
        engine = DecisionEngine()
        choice = engine.decide(state)
        self.assertEqual(engine.situation.intent, "counter")
        self.assertGreater(choice.direction[0], .5)
        state.possession_age = 30
        engine.decide(state)
        self.assertEqual(engine.situation.intent, "build")

    def test_predicts_movement(self):
        """Predict where players will be, not only where they are"""
        still = attack(mine=[(300, 150), (460, 150)], theirs=[(380, 205)])
        closing = attack(mine=[(300, 150), (460, 150)], theirs=[(380, 205)], theirs_vel=[(0, -110)])
        self.assertLess(pass_chance(closing, (460, 150), 1), pass_chance(still, (460, 150), 1) - .1)
        tracker = StateTracker()
        for i in range(20):
            scene = Scene(pitch_fraction=.8, mine=[(200 + i * 2, 150)], theirs=[(400, 150)], ball=(205 + i * 2, 150))
            state = tracker.update(scene, 50 + i * .033)
        self.assertAlmostEqual(state.mine_vel[0][0], 60, delta=12)

    def test_score_and_clock_change_risk(self):
        """Take less risk when leading late and more when losing late"""
        engine, levels = DecisionEngine(), {}
        for lead in (1, 0, -1):
            engine.lead, engine.minute = lead, 85
            levels[lead] = engine.caution()
        self.assertGreater(levels[1], levels[0])
        self.assertLess(levels[-1], levels[0])
        state = attack(mine=[(300, 150), (440, 150)], theirs=[(370, 172), (470, 110), (330, 100)])
        worth = {}
        for lead in (1, -1):
            engine.lead = lead
            worth[lead] = max(d.score for d in engine.options(state) if d.action == "through")
        self.assertLess(worth[1], worth[-1])


class OpponentTest(unittest.TestCase):
    @staticmethod
    def play(model, theirs, seconds, ball=(300, 150)):
        for _ in range(int(seconds * 10)):
            model.observe(GameState(phase="defend", ball=ball, theirs=theirs, mine=[(250, 150)]), 1, .1)

    def test_adapts_to_a_new_shape(self):
        """Adapt when an opponent changes formation (measured as team shape)"""
        narrow = [(300, 130), (350, 150), (400, 140), (450, 165), (420, 150)]
        wide = [(300, 30), (350, 270), (400, 60), (450, 240), (420, 150)]
        model = OpponentModel("test")
        self.play(model, narrow, 80)
        self.assertIn("defends narrow", [r[0] for r in model.readings()])
        self.assertGreater(model.advice()["wide"], 1)
        self.play(model, wide, 40)
        self.assertIn("width", [c["habit"] for c in model.changes])
        self.assertNotIn("wide", model.advice())

    def test_weak_evidence_changes_little(self):
        """Do not jump to conclusions about an opponent"""
        model = OpponentModel("test")
        self.play(model, [(300, 130), (350, 150), (400, 140), (450, 165)], 5)
        self.assertEqual(model.advice(), {})


class RobustnessTest(unittest.TestCase):
    def pilot(self, frame=None):
        frame = draw([(400, 300), (620, 200)], [(700, 300)], (412, 330)) if frame is None else frame
        link = FakeLink(frame)
        touch = TouchController(link, lambda: None)
        return link, Autopilot(link, vision_for(frame, (400, 300), (700, 300)), ActionController(touch, CONTROLS), touch, {})

    def test_recovers_from_dead_buttons(self):
        """Recover from failed control commands"""
        _, pilot = self.pilot()
        state = GameState(phase="attack", ball=(300, 150), me=(300, 150), mine=[(300, 150)], theirs=[(500, 150)])
        for i in range(3):
            pilot.verifier.started(Decision("pass", chance=.8), state, i * 10)
            decision, outcome = pilot.verifier.update(state, i * 10 + 2)
            pilot._learn(decision, outcome)
            self.assertEqual(outcome, "no_effect")
        self.assertEqual(pilot.verifier.dead_controls(), ["pass"])
        self.assertTrue(any("button" in note for note in pilot.attention()))
        self.assertEqual(pilot.weights, {}, "a dead button must not be blamed on the tactic")
        frame = pilot.link.frame
        for i in range(60):
            pilot._tick(frame, 100 + i * .033, .033)
        self.assertEqual(pilot.taken["pass"], 0)
        self.assertGreater(sum(pilot.taken.values()), 0)

    def test_uncertain_picture_pauses_risky_commands(self):
        """Pause risky commands when the picture is uncertain"""
        _, pilot = self.pilot()
        for i in range(30):  # the ball jumps around and the players flicker
            ball = (50, 50) if i % 2 else (600, 250)
            mine = [(400 + j * 3, 150) for j in range(15 if i % 2 else 1)]
            pilot.vision.read = lambda _, b=ball, m=mine: Scene(pitch_fraction=.8, mine=m, theirs=[(500, 100)], ball=b)
            pilot._tick(None, 100 + i * .033, .033)
        self.assertFalse(set(pilot.taken) & {"pass", "through", "shoot", "press"}, dict(pilot.taken))
        self.assertGreater(sum(pilot.held_back.values()), 0)

    def test_faults_stay_in_their_part(self):
        """A fault in one part does not corrupt the others and is reported"""
        _, pilot = self.pilot()
        pilot.opponent.observe = mock.Mock(side_effect=RuntimeError("test fault"))
        for i in range(30):
            pilot._tick(pilot.link.frame, 100 + i * .033, .033)
        self.assertGreater(sum(pilot.taken.values()), 0)
        self.assertIn("opponent model", pilot.report()["needs_attention"][0])
        link, blind = self.pilot()
        blind.vision.read = mock.Mock(side_effect=RuntimeError("test fault"))
        blind.start()
        time.sleep(1)
        self.assertFalse(blind.running)
        self.assertIn("vision keeps failing", blind.stop_reason)
        self.assertEqual(link.sent, [])

    def test_lost_connection_and_unexpected_screen(self):
        """Stop cleanly when the connection drops and flag unexpected screens"""
        link, pilot = self.pilot()
        link.wait_frame = lambda after, timeout: None
        link.alive, link.error = False, "cable"
        pilot.start()
        time.sleep(.2)
        self.assertTrue(pilot.stop_reason.startswith("phone link lost"))
        _, pilot = self.pilot()
        menu = np.full((596, 1280, 3), (120, 20, 20), np.uint8)
        pilot._tick(menu, time.time() - 10, .03)
        pilot._tick(menu, time.time(), .03)
        self.assertTrue(any("unexpected screen" in note for note in pilot.attention()))

    def test_fast_enough(self):
        """Think faster than the video (33 ms a frame) with 22 players"""
        frame = draw([(150 + i * 95, 120 + (i * 97) % 350) for i in range(11)],
                     [(190 + i * 92, 150 + (i * 131) % 330) for i in range(11)], (412, 330))
        _, pilot = self.pilot()
        pilot.vision = vision_for(frame, (150, 120), (190, 150))
        pilot.actions.execute = lambda decision, wait=True: None
        spent = []
        for i in range(60):
            began = time.perf_counter()
            pilot._tick(frame, 100 + i * .033, .033)
            spent.append(time.perf_counter() - began)
        typical = sorted(spent)[30] * 1000
        RobustnessTest.speed = f"{typical:.0f} ms per frame"
        self.assertLess(typical, 33)


class LearningTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name)
        for target, name, value in ((experiments, "FILE", base / "e" / "e.json"), (findings, "FOLDER", base / "k"),
                                    (findings, "FILE", base / "k" / "f.json"), (opponent_model, "FOLDER", base / "o"),
                                    (analytics, "FILE", base / "a" / "s.md")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_learns_from_mistakes(self):
        """Learn from mistakes by comparing predictions with results"""
        state = attack(mine=[(300, 150), (420, 150)], theirs=[(300, 20)])
        new = DecisionEngine()
        burned = DecisionEngine({"pass": {"tries": 30, "wins": 8, "expected": 24.0}})
        score = [max(d.score for d in e.options(state) if d.action == "pass") for e in (new, burned)]
        self.assertLess(score[1], score[0])
        fair = DecisionEngine({"pass": {"tries": 30, "wins": 24, "expected": 24.0}})
        self.assertAlmostEqual(fair.learned("pass"), 1.0)

    def test_memory_survives(self):
        """Preserve tactical knowledge between sessions"""
        findings.add("Test claim about wings", "strategy", "hypothesis", .5, ["https://example.com"])
        findings.add("Test claim about wings", "strategy", "experimental", .4, ["https://example.com"])
        saved = json.loads(findings.FILE.read_text(encoding="utf-8"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["history"][0]["status"], "hypothesis")
        self.assertEqual(findings.search("wings")[0]["id"], 1)
        model = OpponentModel("COM Test")
        OpponentTest.play(model, [(300, 130), (350, 150), (400, 140), (450, 165)], 90)
        model.save({"score": [1, 0]})
        again = OpponentModel.load("COM Test")
        self.assertAlmostEqual(again.habits["width"].slow, model.habits["width"].slow, places=3)
        self.assertLess(again.habits["width"].confidence, model.habits["width"].confidence)

    def test_one_win_proves_nothing(self):
        """Refuse to call a tactic proven without enough evidence"""
        for source in ("https://a.example", "https://konami.com.fake.example/x", "https://fake-konami.com/x"):
            with self.assertRaises(ValueError):
                findings.add("4-3-1-2 is best", "strategy", "verified", .9, [source])
        experiments.create("q", "h", "a", "b", "won")
        self.assertRaises(ValueError, experiments.create, "q2", "h", "a", "b", "won")
        order = []
        for match in range(1, 17):
            variant = experiments.running()["play_next"]
            order.append(variant)
            result = experiments.add_result(variant, variant == "B" or match % 8 == 1, match)
            if match == 1:
                self.assertEqual(result["verdict"], "not enough matches")
        self.assertEqual((order.count("A"), order.count("B")), (8, 8))
        self.assertEqual(result["verdict"], "B is better")
        self.assertEqual(findings.add("b beats a", "strategy", "verified", .9, [], experiment=1)["status"], "verified")
        self.assertAlmostEqual(experiments.chance_b_better(5, 10, 5, 10), .5, places=2)

    def test_statistics_are_honest(self):
        """Report uncertainty and leave out missing numbers"""
        data = analytics.summary([{"completed": True, "goals_for": 2, "goals_against": 1},
                                  {"completed": True, "goals_for": None, "goals_against": None},
                                  {"completed": False, "goals_for": 3, "goals_against": 0}])
        self.assertEqual(data["finished_matches"], 1)
        self.assertLess(data["win_rate_range_95"][0], .3)
        self.assertNotIn("Possession %", data)
        self.assertIn("warning", data)


UNTESTED = (
    "Seeing real players, ball and radar in eFootball",
    "Real button positions, passes, shots and defending on the phone",
    "Whether the assumed running and passing speeds fit the game",
    "Whether this version plays better than the first one, or wins matches",
    "Reading the opponent's exact formation (not built: only team shape is measured)",
    "Reconnecting after a real cable drop during a match",
    "A complete session started from the YES button",
)


class Recorder(unittest.TextTestResult):
    rows = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.rows.append(("PASS", test.shortDescription()))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.rows.append(("FAIL", test.shortDescription()))

    def addError(self, test, err):
        super().addError(test, err)
        self.rows.append(("FAIL", test.shortDescription()))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules["__main__"])
    outcome = unittest.TextTestRunner(resultclass=Recorder, verbosity=0).run(suite)
    lines = [f"| {state} | {name} |" for state, name in Recorder.rows]
    report = ROOT / "PERFORMANCE ANALYTICS" / "stress_test.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(
        f"# Intelligence stress test\n\nRun on {time.strftime('%Y-%m-%d %H:%M')} with made-up situations, not real matches. "
        f"Speed: {getattr(RobustnessTest, 'speed', 'not measured')}.\n\n| Result | Ability |\n|---|---|\n" + "\n".join(lines)
        + "\n\n## Not tested yet\n" + "\n".join(f"- {item}" for item in UNTESTED) + "\n", encoding="utf-8")
    print("\n".join(f"[{s}] {n}" for s, n in Recorder.rows), "\n", getattr(RobustnessTest, "speed", ""))
    sys.exit(not outcome.wasSuccessful())
