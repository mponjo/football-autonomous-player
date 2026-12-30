"""Tests of the parts that watch the game's AI and learn from it. No phone needed."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "GAMEPLAY ENGINE"), str(ROOT / "AUTOMATION")]
import autoplay  # noqa: E402
import imitate  # noqa: E402
import watch  # noqa: E402

FRAMES = Path(__file__).with_name("frames")


def picture(name):
    return watch.normal(cv2.imread(str(FRAMES / name)))


class WatchTest(unittest.TestCase):
    def test_a_menu_is_not_play(self):
        eyes = watch.Eyes()
        for name in ("league_plan.jpg", "league_home.jpg", "pause.jpg", "fulltime.jpg", "halftime.jpg"):
            self.assertFalse(watch.in_play(eyes, picture(name)), name)
        seen = [watch.in_play(eyes, picture(f"defend_{k:02}.jpg")) for k in range(10)]
        self.assertGreaterEqual(sum(seen), 8)

    def test_buttons_decide_who_has_the_ball(self):
        self.assertEqual(watch.who_has_it([(9.0, True)] * 5 + [(0.2, False)] * 5), [True] * 5 + [False] * 5)
        self.assertEqual(watch.who_has_it([]), [])
        self.assertTrue(all(watch.who_has_it([(0.2, None)] * 20)))
        self.assertFalse(any(watch.who_has_it([(5.0, None)] * 20)))

    def test_remembers_which_colour_was_mine(self):
        a, b = np.array([200.0, 60, 60]), np.array([60.0, 60, 210])
        known = [{"mine": a.tolist(), "theirs": b.tolist()}]
        self.assertEqual(watch.remembered(a + 5, b - 5, known), 1)
        self.assertEqual(watch.remembered(b, a, known), -1)
        self.assertEqual(watch.remembered(a, np.array([10.0, 200, 10]), known), 0)

    def test_learns_a_choice(self):
        rng, data = np.random.default_rng(3), []
        for _ in range(150):                      # somebody who always takes the most open lane
            x = rng.normal(size=(6, len(imitate.NAMES)))
            data.append({"x": x, "took": int(np.argmax(x[:, 0]))})
        mid, wide, w = imitate.fit(data)
        self.assertEqual(int(np.argmax(np.abs(w))), 0)
        self.assertGreater(np.mean([np.argmax(((d["x"] - mid) / wide) @ w) == d["took"] for d in data]), 0.9)

    def test_the_bot_uses_the_choice_only_when_it_is_better(self):
        c = {"mid": [0] * 9, "wide": [1] * 9, "weights": [0, 0, 0, 0, 1, -1, 0, 0, 0], "studied": 300, "skill": 0.5, "old_skill": 0.3}
        ball, mates, foes = (50, 34), [(62, 34), (38, 34)], [(80, 10), (80, 60)]
        got = autoplay.as_the_ai({"choice": c}, ball, mates, foes, 1, None)
        self.assertGreater(got[0], got[1])
        self.assertIsNone(autoplay.as_the_ai({"choice": {**c, "skill": 0.32}}, ball, mates, foes, 1, None))
        self.assertIsNone(autoplay.as_the_ai({"choice": {**c, "studied": 20}}, ball, mates, foes, 1, None))
        self.assertIsNone(autoplay.as_the_ai(None, ball, mates, foes, 1, None))


if __name__ == "__main__":
    unittest.main()
