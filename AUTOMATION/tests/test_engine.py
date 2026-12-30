"""Tests of vision, decisions, touches and safety that need no phone.

The pitch pictures are drawn by the test. They prove the logic works, not that
it reads a real eFootball match well.
"""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]

from action_controller.actions import ActionController  # noqa: E402
from adb_controller.adb import PhoneError  # noqa: E402
from autopilot import Autopilot  # noqa: E402
from connection_manager import session  # noqa: E402
from decision_engine.engine import DecisionEngine  # noqa: E402
from game_state.state import GameState, StateTracker  # noqa: E402
from learning import analytics, store  # noqa: E402
from perception.vision import Vision, sample_colour  # noqa: E402
from touch_controller.touch import TouchController  # noqa: E402

BLUE, RED = (200, 60, 20), (30, 30, 210)
CONTROLS = {"controls": {
    "joystick": {"x": .15, "y": .75, "radius": .1}, "pass": {"x": .9, "y": .85, "radius": .05},
    "through": {"x": .8, "y": .9, "radius": .05}, "shoot": {"x": .9, "y": .65, "radius": .05},
    "dash": {"x": .8, "y": .7, "radius": .05}, "pressure": {"x": .9, "y": .85, "radius": .05},
    "switch": {"x": .8, "y": .9, "radius": .05}, "match_up": {"x": .8, "y": .7, "radius": .05}}}


def draw(mine, theirs, ball=None):
    image = np.full((596, 1280, 3), (50, 140, 60), np.uint8)
    for players, colour in ((mine, BLUE), (theirs, RED)):
        for x, y in players:
            cv2.rectangle(image, (x - 8, y - 12), (x + 8, y + 12), colour, -1)
    if ball:
        cv2.circle(image, ball, 5, (255, 255, 255), -1)
    return image


class FakeLink:
    size = (1280, 596)
    alive, error = True, None

    def __init__(self, frame=None):
        self.sent, self.frame, self.frame_id = [], frame, 0

    def touch(self, action, pointer, x, y):
        self.sent.append((action, pointer, round(x, 3), round(y, 3)))

    def wait_frame(self, after, timeout):
        time.sleep(0.01)
        self.frame_id += 1
        return self.frame


def vision_for(frame, mine, theirs):
    calibration = {"tolerance": 22,
                   "my_kit": [sample_colour(frame, mine[0] / 1280, mine[1] / 596)],
                   "opponent_kit": [sample_colour(frame, theirs[0] / 1280, theirs[1] / 596)]}
    return Vision(calibration, CONTROLS)


class VisionTest(unittest.TestCase):
    def test_finds_both_teams_and_ball(self):
        mine, theirs = [(400, 300), (600, 200), (700, 350)], [(500, 150), (800, 250)]
        frame = draw(mine, theirs, (420, 330))
        scene = vision_for(frame, mine[0], theirs[0]).read(frame)
        self.assertEqual((len(scene.mine), len(scene.theirs)), (3, 2))
        self.assertAlmostEqual(scene.ball[0], 210, delta=3)
        self.assertAlmostEqual(scene.ball[1], 165, delta=3)

    def test_menu_is_not_a_match(self):
        self.assertFalse(Vision({}, CONTROLS).read(np.full((596, 1280, 3), (120, 20, 20), np.uint8)).in_play)

    def test_buttons_are_ignored(self):
        frame = draw([(400, 300), (int(.9 * 1280), int(.85 * 596))], [(500, 150)])
        self.assertEqual(len(vision_for(frame, (400, 300), (500, 150)).read(frame).mine), 1)


class DecisionTest(unittest.TestCase):
    def state(self, **values):
        base = dict(phase="attack", ball=(300, 150), ball_seen_ago=0, me=(300, 150), mine=[(300, 150)], theirs=[])
        return GameState(**{**base, **values})

    def test_passes_to_the_open_teammate_not_the_marked_one(self):
        state = self.state(mine=[(300, 150), (400, 60), (400, 240)], theirs=[(350, 105), (395, 62), (318, 150)], pressure=18)
        choice = DecisionEngine().decide(state)
        self.assertIn(choice.action, ("pass", "through"))
        self.assertGreater(choice.direction[1], 0)  # down, towards the free player

    def test_shoots_when_central_and_close_but_not_from_far(self):
        near = self.state(progress=.93, lateral=.5, theirs=[(200, 150)], pressure=100)
        self.assertEqual(DecisionEngine().decide(near).action, "shoot")
        far = self.state(progress=.5, lateral=.5, theirs=[(200, 150)], pressure=100)
        self.assertNotIn("shoot", [d.action for d in DecisionEngine().options(far)])

    def test_direction_follows_the_goal_being_attacked(self):
        state = self.state(theirs=[(300, 20)], pressure=130)
        self.assertGreater(DecisionEngine(attack_direction=1).decide(state).direction[0], 0)
        self.assertLess(DecisionEngine(attack_direction=-1).decide(state).direction[0], 0)

    def test_defending(self):
        engine = DecisionEngine()  # attacking right, so my goal is on the left
        close = self.state(phase="defend", me=(275, 150), mine=[(275, 150)], theirs=[(300, 150)])
        self.assertEqual(engine.decide(close).action, "press")
        beaten = self.state(phase="defend", me=(340, 150), mine=[(340, 150)], theirs=[(300, 150)])
        self.assertEqual(engine.decide(beaten).action, "contain")
        far = self.state(phase="defend", me=(550, 150), mine=[(550, 150), (280, 150)], theirs=[(300, 150)])
        self.assertEqual(engine.decide(far).action, "switch")

    def test_learning_changes_the_choice_score(self):
        bad, good = DecisionEngine({"pass": {"tries": 50, "wins": 5}}), DecisionEngine({"pass": {"tries": 50, "wins": 45}})
        self.assertLess(bad.learned("pass"), good.learned("pass"))

    def test_possession_is_smoothed(self):
        tracker, frame = StateTracker(), draw([(400, 300)], [(700, 300)], (410, 330))
        vision = vision_for(frame, (400, 300), (700, 300))
        for i in range(6):
            state = tracker.update(vision.read(frame), 100 + i * .03)
        self.assertEqual(state.phase, "attack")


class TouchTest(unittest.TestCase):
    def test_joystick_stays_down_while_a_button_is_pressed(self):
        link = FakeLink()
        touch = TouchController(link, lambda: None)
        touch.move_stick((.15, .75), .1, 1, 0)
        touch.press((.9, .85), .01)
        touch.release_all()
        self.assertEqual([(a, p) for a, p, _, _ in link.sent], [(0, 1), (2, 1), (0, 2), (1, 2), (1, 1)])

    def test_guard_blocks_every_press(self):
        def deny():
            raise PhoneError("no")
        link = FakeLink()
        touch = TouchController(link, deny)
        for attempt in (lambda: touch.press((.5, .5)), lambda: touch.move_stick((.1, .7), .1, 1, 0),
                        lambda: touch.flick((.5, .5), 1, 0)):
            self.assertRaises(PhoneError, attempt)
        self.assertEqual(link.sent, [])


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        patch = mock.patch.object(session, "PERMISSION", Path(self.folder.name) / "p.json")
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.folder.cleanup)
        self.guard = session.Guard.__new__(session.Guard)
        self.guard.package, self.guard.front, self.guard.checked = "game", "game", time.time()

    def test_needs_permission_right_app_and_fresh_check(self):
        self.assertRaises(PhoneError, self.guard)
        session.grant()
        self.guard()
        self.guard.front = "com.bank.app"
        self.assertRaises(PhoneError, self.guard)
        self.guard.front, self.guard.checked = "game", time.time() - 10
        self.assertRaises(PhoneError, self.guard)
        self.guard.checked = time.time()
        session.revoke()
        self.assertRaises(PhoneError, self.guard)


class AutopilotTest(unittest.TestCase):
    def build(self, frame, guard=lambda: None):
        link = FakeLink(frame)
        touch = TouchController(link, guard)
        return link, Autopilot(link, vision_for(frame, (400, 300), (700, 300)), ActionController(touch, CONTROLS), touch, {})

    def test_plays_then_lifts_its_fingers(self):
        link, pilot = self.build(draw([(400, 300), (620, 200)], [(700, 300)], (412, 330)))
        pilot.start()
        time.sleep(1.2)
        pilot.stop()
        self.assertGreater(sum(pilot.taken.values()), 3)
        for pointer in (1, 2):
            events = [a for a, p, _, _ in link.sent if p == pointer]
            self.assertEqual(events.count(0), events.count(1))

    def test_hands_off_in_menus(self):
        link, pilot = self.build(draw([(400, 300)], [(700, 300)], (412, 330)))
        link.frame = np.full((596, 1280, 3), (120, 20, 20), np.uint8)
        pilot.start()
        time.sleep(.4)
        pilot.stop()
        self.assertEqual(link.sent, [])

    def test_stops_when_permission_is_withdrawn_or_claude_is_silent(self):
        def deny():
            raise PhoneError("withdrawn")
        frame = draw([(400, 300)], [(700, 300)], (412, 330))
        _, pilot = self.build(frame, deny)
        pilot.start()
        time.sleep(.6)
        self.assertFalse(pilot.running)
        self.assertIn("withdrawn", pilot.stop_reason)
        _, quiet = self.build(frame)
        quiet.start()
        quiet.last_claude = time.time() - 1000
        time.sleep(.3)
        self.assertFalse(quiet.running)


class LearningTest(unittest.TestCase):
    def test_match_is_saved_without_inventing_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            notes = {k: folder / f"{k}.md" for k in store.NOTES}
            with mock.patch.multiple(store, HISTORY=folder / "h.json", REPORTS=folder, NOTES=notes), \
                    mock.patch.object(analytics, "FILE", folder / "a" / "summary.md"):
                _, report = store.record_match(dict(
                    opponent="COM", completed=False, goals_for=None, goals_against=None, possession_percent=None,
                    strengths=[], mistakes=["late switch"], next_plan="switch earlier", evidence="x.jpg", engine={}))
                self.assertIn("not available", report.read_text(encoding="utf-8"))
                self.assertEqual(len(store.matches()), 1)
                self.assertIn("late switch", notes["mistake"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
