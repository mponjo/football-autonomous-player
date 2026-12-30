"""Tests of the training library, the strategies, the choice and the video import. No phone needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "GAMEPLAY ENGINE"), str(ROOT / "AUTOMATION")]
import autoplay  # noqa: E402
import strategy  # noqa: E402
import watch  # noqa: E402


def attack_of(rng, wide=8.0, speed=2.5, good=False, press=8.0, line=0.8, us=False, length=16.0):
    return {"t": 0, "us": us, "from": float(rng.uniform(32, 50)), "top": 85 if good else 60, "seconds": 9, "passes": 2, "length": length, "speed": speed, "wide": wide, "line": line, "press": press,
            "good": good, "own half": False, "why": None if good else "tackled", "tactic": None}


class StrategyTest(unittest.TestCase):
    def library(self, seed=1):
        """A world in which attacks down the wing work against a high press and fail against a low one."""
        rng, out = np.random.default_rng(seed), []
        for i in range(600):
            wing, high = i % 2 == 0, i % 4 < 2
            out.append(attack_of(rng, 24.0 if wing else 14.0, good=rng.random() < (0.9 if wing and high else 0.1 if wing else 0.5), press=3.0 + rng.random() if high else 12.0 + rng.random(), line=float(rng.uniform(0.5, 1))))
        return out

    def test_finds_what_works_against_whom(self):
        s, cuts, _ = strategy.build(self.library())
        by = {q["id"]: q for q in s}
        self.assertEqual(by["wing|press:high"]["verdict"], "works")
        self.assertEqual(by["wing|press:low"]["verdict"], "works badly")
        book = {"strategies": s, "cuts": cuts}
        self.assertIn("wing", strategy.choose(book, {"press": "high"})["parts"])
        self.assertNotIn("wing", strategy.choose({"strategies": [q for q in s if q["needs"]], "cuts": cuts}, {"press": "low"})["parts"])

    def test_never_combines_opposites(self):
        s = [{"id": w, "category": w, "needs": {}, "lift": 0.3 - 0.01 * i, "unsure": 0.02} for i, w in enumerate(strategy.WAYS)]
        parts = strategy.choose({"strategies": s}, {})["parts"]
        self.assertEqual(set(parts), {"wing", "short", "quick"})

    def test_our_own_failure_changes_the_choice(self):
        s = [{"id": "wing", "category": "wing", "needs": {}, "lift": 0.12, "unsure": 0.05}]
        self.assertIn("wing", strategy.choose({"strategies": s}, {})["parts"])
        self.assertEqual(strategy.choose({"strategies": s}, {}, {"wing": {"attacks": 40, "lift": -0.3, "unsure": 0.06}})["parts"], {})

    def test_one_action_is_not_a_style(self):
        rng = np.random.default_rng(2)
        cuts = {"press": [5, 9], "line": [0.6, 0.8], "usual": {"wing": 0.3}}
        few = strategy.profile([attack_of(rng, 25.0)], [], cuts)
        many = strategy.profile([attack_of(rng, 25.0) for _ in range(15)], [], cuts)
        self.assertEqual(few["style"], ["mixed"])
        self.assertIn("attacks down the wing", many["style"])

    def test_reads_an_attack_of_either_side(self):
        """The same attack to the right and, turned round, to the left must give the same numbers."""
        rows = []
        for i in range(90):
            x = 30 + i * 0.65
            foes = [[60 + 4 * k, 6 + 5 * k] for k in range(11)]
            rows.append({"t": i * 0.1, "p": "attack", "s": 1, "b": [x, 20], "me": [x, 20], "m": [[x - 10, 5 * k] for k in range(10)], "o": foes})
        turned = [{**r, "s": -1, **{k: [105 - r[k][0], 68 - r[k][1]] for k in ("b", "me")}, **{k: [[105 - q[0], 68 - q[1]] for q in r[k]] for k in ("m", "o")}} for r in rows]
        a, b = strategy.attacks(rows)[0], strategy.attacks(turned)[0]
        self.assertTrue(a["good"])
        for k in ("from", "top", "speed", "wide", "line", "press"):
            self.assertAlmostEqual(a[k], b[k], 4, k)

    def test_the_tactic_leans_but_does_not_rule(self):
        c = {"mid": [0] * 9, "wide": [1] * 9, "weights": [0] * 9, "studied": 300, "skill": 0.5, "old_skill": 0.3}
        mates, foes = [(64, 34), (64, 60)], [(78, 34), (78, 58), (77, 46), (76, 22), (100, 34)]
        go = (lambda t: autoplay.attack((50, 38), mates, foes, 1, False, facing=(1, 0), book={"choice": c, "tactic": t}, still=2.0))
        self.assertGreater(go({"wide": 1.0})[1][1], 0.3)
        self.assertLess(go({"wide": -1.0})[1][1], 0.3)

    def test_folders_and_videos(self):
        frames = Path(__file__).with_name("frames")
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            film = t / "match one.mp4"
            out = cv2.VideoWriter(str(film), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 606))
            pictures = [cv2.resize(cv2.imread(str(f)), (1280, 606)) for f in sorted(frames.glob("defend_*.jpg")) + sorted(frames.glob("attack_*.jpg"))]
            for _ in range(6):
                for p in pictures:
                    out.write(p)
            out.release()
            (t / "broken.mp4").write_bytes(b"no video")
            with mock.patch.object(strategy, "LIBRARY", t / "lib"), mock.patch.object(watch, "WATCHED", t / "watched"), mock.patch.object(watch, "KITS", t / "kits.json"):
                self.assertEqual(len(strategy.open_library()), 20)
                strategy.new_folder("My own folder")
                self.assertIn("My_own_folder", strategy.open_library())
                self.assertRaises(ValueError, strategy.new_folder, " / ")
                said = []
                strategy.import_videos("My own folder", [t / "broken.mp4", film], said.append)
                self.assertTrue(any("broken" in s for s in said))
                f = json.loads((t / "lib" / "My_own_folder" / "folder.json").read_text())
                self.assertEqual(len(f["by hand"]), 1)
                n = len(list((t / "watched").glob("*.jsonl")))
                strategy.import_videos("My own folder", [film], said.append)      # the same video again
                self.assertEqual(len(list((t / "watched").glob("*.jsonl"))), n)


if __name__ == "__main__":
    unittest.main()