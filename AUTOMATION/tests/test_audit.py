"""Keeps the faults found in the audit of 2026-12-29 from coming back."""
import math
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE"), str(Path(__file__).parent)]

import bench_match  # noqa: E402
import bench_vision  # noqa: E402
from action_controller.actions import ActionController  # noqa: E402
from autopilot import Autopilot  # noqa: E402
from decision_engine.engine import Decision, DecisionEngine  # noqa: E402
from game_state.state import GameState  # noqa: E402
from test_engine import CONTROLS, FakeLink, draw  # noqa: E402
from touch_controller.touch import TouchController  # noqa: E402
from verification.verify import Verifier  # noqa: E402


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.link = FakeLink(draw([], [], (400, 300)))
        self.touch = TouchController(self.link, lambda: None)
        self.actions = ActionController(self.touch, CONTROLS)

    def test_button_presses_do_not_stop_the_eyes(self):
        began = time.perf_counter()
        self.actions.execute(Decision("shoot", (1, 0), power=0.16), wait=False)
        self.assertLess(time.perf_counter() - began, 0.03)
        self.assertTrue(self.touch.aiming)
        self.assertFalse(self.touch.queue((.5, .5)), "a second press must wait for the first")
        deadline = time.time() + 2
        while self.touch.busy and time.time() < deadline:
            self.touch.tick()
            time.sleep(.005)
        button = [event for event in self.link.sent if event[1] == 2]
        self.assertEqual([event[0] for event in button], [0, 1])

    def test_a_planned_press_never_leaves_a_finger_down(self):
        self.actions.execute(Decision("press", (1, 0), power=0.45), wait=False)
        self.touch.release_all()
        down = {}
        for action, finger, *_ in self.link.sent:
            down[finger] = action != 1
        self.assertFalse(any(down.values()), down)
        self.assertFalse(self.touch.busy)

    def test_the_refusal_of_the_guard_stops_a_planned_press(self):
        touch = TouchController(self.link, mock.Mock(side_effect=PermissionError("other app")))
        with self.assertRaises(PermissionError):
            touch.queue((.5, .5))
        self.assertEqual(self.link.sent, [])

    def test_steering_does_not_shake(self):
        pilot = Autopilot(self.link, None, self.actions, self.touch, {})
        pilot.state = GameState(phase="attack")
        ways = [(1, 0), (0, 1)]
        chosen = []
        for i in range(30):  # two directions that are almost equally good
            ready = [Decision("dribble", way, .02 + .0004 * ((i + n) % 2)) for n, way in enumerate(ways)]
            chosen.append(pilot._steady(max(ready, key=lambda d: d.score), ready, i * .033).direction)
        self.assertEqual(len(set(chosen)), 1)
        better = [Decision("dribble", ways[0], .01), Decision("dribble", ways[1], .05)]
        self.assertIn(pilot._steady(better[1], better, 1.0).direction, ways[1:])

    def test_a_pass_running_past_an_opponent_is_not_lost(self):
        def seen(phase, holder, ball):
            return GameState(phase=phase, ball=ball, holder_number=holder)
        check = Verifier()
        check.started(Decision("pass", chance=.8), seen("attack", 1, (100, 100)), 0)
        self.assertIsNone(check.update(seen("defend", None, (180, 100)), .5))
        self.assertIsNone(check.update(seen("loose", None, (230, 100)), .7))
        self.assertEqual(check.update(seen("attack", 2, (300, 100)), 1.2)[1], "worked")
        check.started(Decision("pass", chance=.8), seen("attack", 1, (100, 100)), 10)
        check.update(seen("defend", None, (180, 100)), 10.5)
        self.assertEqual(check.update(seen("defend", None, (180, 100)), 11)[1], "failed")

    def test_carrying_the_ball_is_not_a_completed_pass(self):
        check = Verifier()
        check.started(Decision("pass", chance=.8), GameState(phase="attack", ball=(100, 100), holder_number=1), 0)
        self.assertEqual(check.update(GameState(phase="attack", ball=(200, 100), holder_number=1), 2)[1], "no_effect")

    def test_challenges_in_shooting_range(self):
        state = GameState(phase="defend", ball=(300, 150), me=(270, 150), mine=[(270, 150), (220, 100)],
                          theirs=[(300, 150), (250, 60), (240, 220)], progress=.15, lateral=.5)
        engine = DecisionEngine()
        self.assertEqual(engine.decide(state).action, "press")
        self.assertEqual(engine.situation.intent, "protect_goal")

    def test_vision_on_hard_pictures(self):
        for kits, row in bench_vision.run(20).items():
            with self.subTest(kits):
                self.assertGreater(row["players_found"], .9)
                self.assertLess(row["invented_players_per_frame"], 1.5)
        moving = bench_vision.clips(3)
        self.assertGreater(moving["ball_right"], .7)
        self.assertLess(moving["longest_wrong_s"], 2)

    def test_the_whole_loop_in_the_bench(self):
        row = bench_match.play(("engine", 5, 40))
        self.assertGreater(row["looks_per_second"], 28)
        self.assertLess(row["longest_blind_gap"], .1)
        self.assertEqual((row["stuck_buttons"], row["dead_flags"]), (0, 0))
        self.assertTrue(math.isfinite(row["furthest"]))


if __name__ == "__main__":
    unittest.main()
