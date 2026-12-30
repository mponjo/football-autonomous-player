"""Tests of learning while watching: events, judgement, versions, the live loop and the hand-over to the bot. No phone needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "GAMEPLAY ENGINE"), str(ROOT / "AUTOMATION")]
import autoplay  # noqa: E402
import live  # noqa: E402
import strategy  # noqa: E402
import techniques  # noqa: E402

GOOD, POOR = "pass:pressed:diagonal:short", "pass:pressed:straight:long"


def made_up(matches=8, each=30, good=0.95, poor=0.35, seed=1):
    rng, out = np.random.default_rng(seed), []
    for m in range(matches):
        for i in range(each):
            n = GOOD if i % 2 else POOR
            w = bool(rng.random() < (good if n == GOOD else poor))
            out.append({"t": i, "who": "us", "tech": [n], "place": "pass midfield near", "worked": w, "happened": "", "result": "kept" if w else "did not arrive", "match": f"m{m}"})
    return out


def play(t0=1000.0, seconds=40):
    """My team passes from man to man; the pass at 20 s goes to an opponent, who runs forward with it."""
    rows, men = [], [[40, 20], [52, 34], [40, 48], [55, 14]]
    for i in range(int(seconds * 10)):
        t = i / 10
        ours, k = t < 20.6, int(t // 4)
        a, b = men[k % 4], men[(k + 1) % 4]
        f = min(1.0, max(0.0, (t % 4 - 3.2) / 0.8))
        ball = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])] if ours else [max(8.0, 52 - (t - 20.6) * 3), 34.0]
        rows.append({"t": t0 + t, "p": "attack" if ours else "defend", "a": "watched", "w": "", "s": 1, "b": ball, "me": ball if ours else [ball[0] - 6, 34], "m": [[20 + 3 * j, 6 * j + 4] for j in range(10)], "o": [[60 + 3 * j, 6 * j + 5] for j in range(10)]})
    return rows


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        t = Path(self.dir.name)
        (t / "watched").mkdir()
        (t / "traces").mkdir()
        self.t = t
        L = t / "live"
        for where, name, value in ((live, "LIVE", L), (live, "FEED", L / "feed.jsonl"), (live, "NOW", L / "now.json"), (live, "MEMORY", L / "opponents.json"), (live, "PROVEN", t / "techniques.json"), (live, "WATCHED", t / "watched"),
                                   (live, "TRACES", t / "traces"), (strategy, "LIBRARY", t / "library")):
            p = mock.patch.object(where, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.dir.cleanup)

    def test_reads_passes_and_the_loss(self):
        e = live.events(play())
        self.assertTrue(any(q["place"].startswith("pass") and q["who"] == "us" and q["worked"] for q in e))
        self.assertTrue(any(q["who"] == "them" and q["tech"][0].startswith("transition") for q in e))
        self.assertTrue(any(q["who"] == "us" and q["tech"][0].startswith("defend") for q in e))

    def test_both_sides_are_seen_the_same_way(self):
        rows = play()
        turned = [{**r, "s": -1, **{k: [105 - r[k][0], 68 - r[k][1]] for k in ("b", "me")}, **{k: [[105 - q[0], 68 - q[1]] for q in r[k]] for k in ("m", "o")}} for r in rows]
        short = (lambda es: [(q["who"], q["tech"], q["worked"]) for q in es])
        self.assertEqual(short(live.events(rows)), short(live.events(turned)))

    def test_good_and_bad_are_told_apart(self):
        b = live.judge(made_up())
        self.assertEqual((b[GOOD]["verdict"], b[POOR]["verdict"]), ("good", "bad"))
        self.assertTrue(b[GOOD]["valid"])
        self.assertTrue(live.examine(made_up())["passed"])

    def test_chance_does_not_pass(self):
        """Twenty worlds without any difference: the examination may let through at most one."""
        self.assertLessEqual(sum(live.examine(made_up(good=0.7, poor=0.7, seed=s))["passed"] for s in range(20)), 1)

    def test_one_match_is_not_enough(self):
        self.assertFalse(live.judge(made_up(matches=1, each=80))[GOOD]["valid"])

    def test_versions_and_rollback(self):
        lib = live.Library()
        lib.exam = {"passed": True}
        lib.hand_over({GOOD: 0.2}, False)
        self.assertFalse(live.PROVEN.exists())               # without an examination nothing gets in
        lib.hand_over({GOOD: 0.2}, True)
        lib.hand_over({GOOD: 0.2, POOR: -0.3}, True)
        self.assertEqual(live.read(live.PROVEN, {})["version"], 2)
        live.rollback()
        self.assertEqual(set(live.read(live.PROVEN, {})["techniques"]), {GOOD})
        self.assertEqual(len(list((live.LIVE / "versions").glob("withdrawn_*"))), 1)

    def test_learns_while_the_match_runs(self):
        f, rows = self.t / "watched" / "ai_20300101_100000.jsonl", play()
        put = (lambda n: f.write_text("\n".join(json.dumps(r) for r in rows[:n]) + "\n"))
        one = live.Live(lambda s: None)
        put(150)
        first = one.step(f)
        self.assertTrue(first)
        self.assertTrue(all(x["status"][:3] == ["OBSERVED", "EXTRACTED", "SAVED"] and "INTEGRATED" not in x["status"] for x in first))
        saved = json.loads(next((self.t / "library").glob("*/techniques/*.json")).read_text())
        self.assertIn("evidence", saved)
        self.assertEqual(one.step(f), [])                    # nothing new: nothing said twice
        put(400)
        more = one.step(f, over=True)
        self.assertGreater(min(x["t"] for x in more), max(x["t"] for x in first))
        text = next((live.LIVE / "reports").glob("*.md")).read_text()
        self.assertIn(f"Events observed: {len(first) + len(more)}", text)
        self.assertEqual(sum(1 for _ in live.FEED.open()), len(first) + len(more))

    def test_sees_a_goal_and_how_it_was_made(self):
        import os
        import cv2
        d = self.t / "pictures"
        d.mkdir()
        for i, (left, right) in enumerate([(0, 0), (0, 0), (1, 0), (None, 0), (1, 0), (1, 0), (2, 1), (2, 1)]):
            p = np.zeros((606, 1280, 3), np.uint8)
            if left is not None:                             # None: the board is hidden during the celebration
                p[15:50, 120:195] = (0, 230, 230)
                cv2.putText(p, str(left), (130, 44), 0, 1, (60, 0, 0), 4)
                cv2.putText(p, str(right), (164, 44), 0, 1, (60, 0, 0), 4)
            cv2.imwrite(str(d / f"{i}.jpg"), p)
            os.utime(d / f"{i}.jpg", (1000 + 5 * i, 1000 + 5 * i))
        b = live.Board()
        self.assertEqual(b.look(d), [1010])                  # one goal; both numbers at once is not a goal
        self.assertEqual(b.look(d), [])
        rows = [{**r, "b": [40 + 1.6 * i / 10, 34], "me": [40 + 1.6 * i / 10, 34], "p": "attack"} for i, r in enumerate(play(1000, 38))]
        g = live.goal_story(rows, 1040)
        self.assertEqual((g["who"], g["won at"], g["entered"]), ("us", 40, "the middle"))

    def test_the_bot_uses_only_what_is_proven_and_only_a_little(self):
        foes = [(53, 34), (90, 34)]
        n = techniques.pass_names((50, 34), (57, 40), foes, 1)[0]
        self.assertEqual(n, GOOD)
        self.assertEqual(techniques.bonus({}, (50, 34), (57, 40), foes, 1), 0)
        self.assertEqual(techniques.bonus({"techniques": {n: 5.0}}, (50, 34), (57, 40), foes, 1), techniques.MOST)
        p = autoplay.AutoPlay.__new__(autoplay.AutoPlay)
        p.book_now, p.turns = {"proven": {n: 0.2}}, 0
        self.assertEqual((p.techniques_now(), p.book["techniques"]), (1, {n: 0.2}))
        p.turns = 1
        self.assertEqual((p.techniques_now(), p.book["techniques"]), (0, None))
        p.book_now = {}
        self.assertIsNone(p.techniques_now())


if __name__ == "__main__":
    unittest.main()
