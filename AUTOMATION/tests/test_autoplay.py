"""Checks the self-playing bot without a phone: recorded pictures of a real match, a pretend touch link."""
import json
import re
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
import autoplay  # noqa: E402
from perception.radar import Radar  # noqa: E402

FRAMES = Path(__file__).with_name("frames")


def pictures(name):
    return [cv2.imread(str(f)) for f in sorted(FRAMES.glob(name + "*.jpg"))]


class Link:
    size, alive, error, frame_id = (1280, 606), True, None, 0

    def __init__(self):
        self.sent = []
        self.adb = mock.Mock()

    def touch(self, action, pointer, x, y):
        self.sent.append((action, pointer, round(x, 3), round(y, 3)))


class Guard:
    checked, package, front = 0, "game", "game"

    def __call__(self):
        pass


class Reading(unittest.TestCase):
    def test_teams_ball_and_words(self):
        r = Radar()
        self.assertTrue(r.learn_teams(pictures("attack") + pictures("defend")))
        self.assertLess(r.mine_colour[1], 110)              # my dots have a dark red centre, theirs are white
        for kind in ("attack", "defend"):
            for p in pictures(kind):
                v = r.read(p)
                self.assertEqual(v.phase, kind)
                self.assertIsNotNone(v.ball)
                self.assertGreaterEqual(len(v.mine), 6)
                self.assertGreaterEqual(len(v.theirs), 6)
                self.assertLess(min(x for x, _ in v.mine), 25)   # my goalkeeper was on the left

    def test_marker_is_never_an_advert_or_a_shirt(self):
        r = Radar()
        r.mine_colour, r.theirs_colour = np.float32([122, 142, 76]), np.float32([105, 84, 72])
        votes = [r.vote(p) for p in pictures("kit2")]          # a turquoise shirt, turquoise adverts
        self.assertNotIn(-1, votes)
        self.assertGreaterEqual(votes.count(1), 4)
        self.assertIsNone(r.marker(pictures("pause")[0]))

    def test_a_white_body_behind_the_map_is_not_a_crowd(self):
        r = Radar()
        self.assertTrue(r.learn_teams(pictures("attack") + pictures("defend")))
        for p in pictures("ghost"):                            # these showed 17 to 19 opponents
            v = r.read(p)
            self.assertLessEqual(len(v.theirs), 12)
            self.assertGreaterEqual(len(v.theirs), 7)

    def test_menus_are_not_play(self):
        for name in ("pause", "halftime", "fulltime", "quit", "corner"):
            self.assertEqual(Radar().read(pictures(name)[0]).phase, "none", name)


class Screens(unittest.TestCase):
    def between(self, name):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        with mock.patch.object(cv2, "imwrite"):
            p.between(pictures(name)[0], time.time(), 1)
        return p, p.link.sent

    def test_half_time_presses_next(self):
        _, sent = self.between("halftime")
        self.assertAlmostEqual(sent[0][2], 0.886, delta=0.02)
        self.assertAlmostEqual(sent[0][3], 0.912, delta=0.02)

    def test_goal_scene_is_skipped(self):
        _, sent = self.between("goal")
        self.assertAlmostEqual(sent[0][2], 0.87, delta=0.03)
        self.assertAlmostEqual(sent[0][3], 0.20, delta=0.03)

    def test_full_time_ends_and_presses_nothing(self):
        p, sent = self.between("fulltime")
        self.assertTrue(p.finished)
        self.assertEqual(sent, [])

    def test_pause_and_quit_question_are_left_alone(self):
        for name in ("pause", "quit"):
            self.assertEqual(self.between(name)[1], [], name)

    def test_menus_between_matches(self):
        for name, x, y in (("event", 0.87, 0.91), ("points", 0.5, 0.73)):
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            Guard.checked = time.time() + 99
            shown = [pictures(name)[0], pictures("attack")[0]]
            p.fresh = lambda wait=0: shown.pop(0)
            with mock.patch.object(time, "sleep"):
                p.to_next_match()
            self.assertAlmostEqual(p.link.sent[0][2], x, delta=0.02)
            self.assertAlmostEqual(p.link.sent[0][3], y, delta=0.02)

    def test_corner_is_a_slide(self):
        self.assertGreater(len(self.between("corner")[1]), 5)

    def test_refuses_without_restart(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.fresh = lambda wait=0: pictures("attack")[0]
        with mock.patch.object(time, "sleep"), self.assertRaises(autoplay.PhoneError):
            p.prove_offline()
        self.assertFalse(p.link.sent)

    def test_quit_match_now_is_no_proof(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.fresh = lambda wait=0: pictures("pause_early")[0]
        with mock.patch.object(time, "sleep"), self.assertRaises(autoplay.PhoneError):
            p.prove_offline()
        self.assertFalse(p.link.sent)


class Choices(unittest.TestCase):
    keeper = (104, 34)

    def test_shoots_when_close(self):
        for side in (1, -1):
            flip = lambda p: p if side > 0 else (105 - p[0], p[1])  # noqa: E731
            a = autoplay.attack(flip((93, 36)), [flip((80, 20))], [flip(self.keeper)], side, True)
            self.assertEqual(a[0], "shoot")
            self.assertGreater(a[1][0] * side, 0.8)

    def test_carries_the_ball_when_only_the_keeper_is_left(self):
        behind = [(82, 34), (80, 25)]
        self.assertEqual(autoplay.attack((85, 34), [(75, 20)], behind + [self.keeper], 1, True)[0], "sprint")
        self.assertEqual(autoplay.attack((94, 34), [(75, 20)], behind + [self.keeper], 1, True)[0], "shoot")
        self.assertEqual(autoplay.attack((87, 34), [(75, 20)], [(87, 35), self.keeper], 1, True)[0], "shoot")

    def test_prefers_the_pass_in_front_of_the_body(self):
        mates, foes = [(50, 18), (50, 50)], [(51.5, 34), self.keeper, (90, 30)]
        for facing in ((0, 1), (0, -1)):
            a = autoplay.attack((50, 34), mates, foes, 1, False, facing=facing)
            self.assertIn(a[0], ("pass", "through"))
            self.assertGreater(a[1][1] * facing[1], 0)

    def test_hunting_goes_to_the_man_not_to_the_goal(self):
        owned = [(80, 5 * i + 5) for i in range(10)] + [(50.5, 34)]
        a, way, _ = autoplay.defend((47, 30), (50, 34), (0, 0), [], 1, theirs=owned, style="hunt")
        self.assertEqual(a, "press")
        self.assertLess(autoplay.off(way, autoplay.unit((47, 30), (50, 34))), 15)

    def test_clears_from_his_own_box(self):
        foes = [(9, 31), (12, 40), (50, 30), self.keeper]
        a = autoplay.attack((8, 34), [(16, 20), (30, 50)], foes, 1, False, can_clear=True)
        self.assertEqual(a[0], "clear")
        self.assertGreater(a[1][0], 0.5)
        self.assertNotEqual(autoplay.attack((8, 34), [(16, 20), (30, 50)], [(40, 30), self.keeper], 1, False, can_clear=True)[0], "clear")

    def test_takes_a_free_kick(self):
        p, kicks = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None), []
        p.kick = lambda name, way, s: kicks.append((t, name))
        p.note = lambda *a: None
        for i in range(100):
            t = i / 25
            v = mock.Mock(apart=4, body=(12, 34), ball=(16, 34), me=(16, 34), mine=[(28, 22), (30, 50)], theirs=[(50, 30), self.keeper], can_shoot=False)
            p.watch_body((16, 34), 1000 + t)
            p._attack(v, None, 1000 + t)
            if kicks:
                break
        self.assertEqual(kicks[0][1], "pass")
        self.assertLess(kicks[0][0], 3)

    def test_goes_forward_from_the_middle(self):
        foes = [(54, 38), (95, 20), (95, 48), self.keeper]
        a = autoplay.attack((50, 34), [(38, 26), (62, 24)], foes, 1, False)
        self.assertIn(a[0], ("pass", "through"))
        self.assertGreater(a[1][0], 0)
        a = autoplay.attack((55, 34), [], [(59, 34), (90, 30), self.keeper], -1, False)      # attacking left, he is behind me
        self.assertLess(a[1][0], 0)

    def test_a_beaten_defender_runs_to_the_goal_side(self):
        owned = [(80, 5 * i + 5) for i in range(10)] + [(30.5, 34)]
        a, way, _ = autoplay.defend((33, 31), (30, 34), (-6, 0), [], 1, theirs=owned)
        self.assertEqual(a, "press")
        self.assertLess(way[0], -0.9)                    # towards my goal, not at his back

    def test_after_a_tackle_he_stays_in_front(self):
        owned = [(80, 5 * i + 5) for i in range(10)] + [(50.5, 34)]
        for d in (0.8, 1.2, 1.7, 2.2):                   # no jumping between two decisions while he waits
            a = autoplay.defend((50 - d, 34), (50, 34), (0, 0), [(42, 34)], 1, theirs=owned, can_tackle=False)
            self.assertEqual(a[0], "contain")

    def test_takes_the_man_who_can_cut_off_the_winger(self):
        # the goal of 04:38: ball on the wing, one man behind the runner, one between him and the goal
        runner = [(80, 5 * i + 5) for i in range(10)] + [(30, 60)]
        a, _, _ = autoplay.defend((45, 50), (30, 60), (-6, 0), [(20, 46), (38, 62)], 1, theirs=runner)
        self.assertEqual(a, "switch")
        a, _, _ = autoplay.defend((20, 46), (30, 60), (-6, 0), [(45, 50), (38, 62)], 1, theirs=runner)
        self.assertNotEqual(a, "switch")                # he is already the right one

    def test_a_sure_long_pass_beats_a_risky_short_one(self):
        foes = [(44, 40), (60, 37), (62, 30), (95, 34), self.keeper]
        a = autoplay.attack((50, 34), [(61, 34), (66, 6)], foes, 1, False)      # the near man is guarded, the far one is free
        self.assertIn(a[0], ("pass", "through"))        # to his feet or in front of him, but to the free man
        self.assertLess(a[1][1], -0.5)

    def test_no_dribble_when_a_pass_is_sure(self):
        a = autoplay.attack((50, 34), [(60, 20)], [(58, 36), (62, 44), (95, 34), self.keeper], 1, False)
        self.assertIn(a[0], ("pass", "through"))

    def test_pressed_he_plays_the_way_he_faces(self):
        foes = [(50.3, 34.2), (90, 34), self.keeper]     # an opponent at his feet, one mate in front, a better one behind
        a = autoplay.attack((50, 34), [(42, 46), (64, 14)], foes, 1, False, facing=(-0.6, 0.8))
        self.assertEqual(a[0], "pass")
        self.assertLess(autoplay.off(a[1], (-0.6, 0.8)), 30)

    def test_does_not_pass_back_towards_his_goal(self):
        foes = [(52, 40), (52, 28), (90, 34), self.keeper]
        a = autoplay.attack((44, 34), [(26, 34), (56, 12)], foes, 1, False)      # both are free
        self.assertEqual(a[0], "pass")
        self.assertGreater(a[1][0], 0)

    def test_a_striker_under_the_ball_mark_is_not_a_loose_ball(self):
        far = [(80, 5 * i + 5) for i in range(11)]       # the goals of 04:53 and 04:54: nobody seen at the ball, but it runs at my goal
        a, way, why = autoplay.defend((29, 40), (25, 36), (-6, 0), [], 1, theirs=far)
        self.assertNotIn("loose", why)
        self.assertLess(way[0], -0.85)                   # back towards the goal, not to the place where the ball is now

    def test_with_cover_he_goes_for_the_ball(self):
        owned = [(80, 5 * i + 5) for i in range(10)] + [(30.5, 34)]
        self.assertEqual(autoplay.defend((27.5, 34), (30, 34), (0, 0), [(20, 34)], 1, theirs=owned)[0], "press")
        self.assertEqual(autoplay.defend((27.5, 34), (30, 34), (0, 0), [], 1, theirs=owned)[0], "contain")
        self.assertEqual(autoplay.defend((13, 34), (14, 34), (0, 0), [], 1, theirs=owned[:10] + [(14.5, 34)])[0], "press")      # a slide here is a penalty

    def test_plays_behind_a_high_defence(self):
        for side in (1, -1):                             # their line is 38 m from their goal, my striker stands just in front of it
            def at(x, y):
                return (x, y) if side > 0 else (105 - x, y)
            foes = [at(67, 10), at(67, 33), at(66, 52), at(52, 40), at(48, 26), at(103, 34)]
            a = autoplay.attack(at(45, 34), [at(62, 21), at(36, 50)], foes, side, False)
            self.assertEqual(a[0], "through", a)
            self.assertGreater(a[1][0] * side, 0.7)
        a = autoplay.attack((45, 34), [(66.5, 21), (36, 50)], [(67, 14), (67, 30), (103, 34)], 1, False)
        self.assertNotEqual(a[0], "through")             # level with the line: offside

    def test_against_a_counter_he_waits_for_cover(self):
        owned = [(80, 5 * i + 5) for i in range(10)] + [(30.5, 34)]
        one, two = [(20, 34)], [(20, 34), (22, 40)]
        self.assertEqual(autoplay.defend((27.5, 34), (30, 34), (0, 0), one, 1, theirs=owned, counter=True)[0], "contain")
        self.assertEqual(autoplay.defend((27.5, 34), (30, 34), (0, 0), two, 1, theirs=owned, counter=True)[0], "press")

    def test_turns_in_a_bend(self):
        w = autoplay.curve((1, 0), (-1, 0.01), 60)       # he wants to go back: first a bend, not a stop
        self.assertAlmostEqual(autoplay.off((1, 0), w), 60, delta=0.1)
        self.assertGreater(w[1], 0)
        self.assertEqual(autoplay.curve((1, 0), (0.9, 0.4), 60), (0.9, 0.4))
        self.assertEqual(autoplay.curve(None, (0, 1), 60), (0, 1))

    def test_uses_the_book_only_when_it_knows_better(self):
        good = {"pass": {"studied": 200, "skill": 0.8, "old_skill": 0.6, "mid": [0] * 6, "wide": [1] * 6, "weights": [0, 1, 0, 0, 0, 0], "base": -5}}
        free = autoplay.arrives(good, (50, 34), (60, 34), [(80, 34)], 1, None)
        marked = autoplay.arrives(good, (50, 34), (60, 34), [(61, 34)], 1, None)
        self.assertGreater(free, marked)
        weak = {"pass": dict(good["pass"], skill=0.55)}
        self.assertIsNone(autoplay.arrives(weak, (50, 34), (60, 34), [], 1, None))
        self.assertIsNone(autoplay.arrives({}, (50, 34), (60, 34), [], 1, None))

    def test_the_last_two_defenders_stay_home(self):
        owned = [(80, 5 * i + 5) for i in range(10)] + [(55.5, 34)]
        mates = [(3, 34), (35, 28), (48, 20), (50, 50), (60, 34), (62, 20)]      # keeper, one defender, midfield
        a, way, _ = autoplay.defend((38, 40), (55, 34), (0, 0), mates, 1, theirs=owned, may_switch=False)
        self.assertEqual(a, "hold")                     # I am the other defender: I do not run out at the ball
        a, _, _ = autoplay.defend((49, 36), (55, 34), (0, 0), [(3, 34), (35, 28), (36, 40), (50, 50), (62, 20)], 1, theirs=owned, may_switch=False)
        self.assertNotEqual(a, "hold")                  # a midfielder does

    def test_holding_presses_the_right_buttons(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.note = lambda *a: None
        for text, want in (("17 m, last line keeps its place, 6 m to go", "dash"), ("9 m, last line keeps its place, 1 m to go", None)):
            with mock.patch.object(autoplay, "defend", return_value=("hold", (0.0, 0.0), text)):
                p.held = None
                p.tick(pictures("defend")[0], 1000, 0.04)
            self.assertEqual(p.held, want)

    def test_runs_at_the_goal_like_the_opponents(self):
        # 30 m from goal, a defender 5 m beside the way; the only free man is behind me
        foes = [(80, 42), (90, 15), (92, 50), (103, 34)] + [(60, 5 * i + 5) for i in range(7)]
        a, way, _, why = autoplay.attack((76, 28), [(62, 20)], foes, 1, False, facing=(1, 0))
        self.assertIn(a, ("dribble", "sprint"), why)
        self.assertGreater(way[0], 0.7)
        mirrored = [(105 - x, y) for x, y in foes]
        a, way, _, why = autoplay.attack((29, 28), [(43, 20)], mirrored, -1, False, facing=(-1, 0))
        self.assertIn(a, ("dribble", "sprint"), why)
        self.assertLess(way[0], -0.7)

    def test_shoots_from_where_the_opponents_do(self):
        foes = [(93, 38), (93, 30), (103, 34)] + [(60, 5 * i + 5) for i in range(8)]
        known = {"finish": {"shots": 20, "far": 24, "room": 4.3}}
        self.assertEqual(autoplay.attack((83, 36), [], foes, 1, True, facing=(1, 0), book=known)[0], "shoot")
        self.assertNotEqual(autoplay.attack((74, 36), [], foes, 1, True, facing=(1, 0))[0], "shoot")
        few = {"finish": {"shots": 3, "far": 40, "room": 1}}
        self.assertNotEqual(autoplay.attack((75, 36), [], foes, 1, True, facing=(1, 0), book=few)[0], "shoot")

    def test_does_not_dive_in_before_the_goal_with_one_man_behind(self):
        foes = [(28, 34)] + [(60, 5 * i + 5) for i in range(10)]
        one = [(3, 34), (20, 30), (45, 10), (45, 50), (50, 30), (50, 40)]
        a, _, why = autoplay.defend((26.8, 34), (28, 34), (-4, 0), one, 1, theirs=foes, may_switch=False)
        self.assertEqual(a, "contain", why)
        a, way, why = autoplay.defend((26.8, 34), (28, 34), (-6, 0), one, 1, theirs=foes, may_switch=False)
        self.assertEqual(a, "press", why)               # a runner: go back at full speed, towards my goal
        self.assertLess(way[0], -0.9)
        a, _, why = autoplay.defend((26.8, 34), (28, 34), (-4, 0), one + [(19, 38)], 1, theirs=foes, may_switch=False)
        self.assertEqual(a, "tackle", why)

    def test_does_not_keep_the_ball_too_long(self):
        # one man, not quite free: not a pass for the first touch, but better than dribbling on
        foes = [(47, 34), (61.9, 34)] + [(80, 5 * i + 5) for i in range(9)]
        early = autoplay.attack((50, 30), [(60, 34)], foes, 1, False, facing=(1, 0))
        late = autoplay.attack((50, 30), [(60, 34)], foes, 1, False, facing=(1, 0), held=2.6)
        self.assertIn(early[0], ("dribble", "sprint", "shield"), early)
        self.assertEqual(late[0], "pass", late)

    def test_far_from_goal_closes_the_way_like_them(self):
        owned = [(60, 5 * i + 5) for i in range(10)] + [(60, 34)]
        mates = [(3, 34), (25, 20), (25, 45), (30, 30), (35, 40), (62, 20)]
        a, _, why = autoplay.defend((54, 34), (60, 34), (0, 0), mates, 1, theirs=owned, may_switch=False, keep=7.9)
        self.assertEqual(a, "hold", why)
        self.assertRegex(why, r"\d+ m to go")
        a, _, why = autoplay.defend((24, 34), (30, 34), (0, 0), [(3, 34), (15, 20), (15, 45), (18, 30), (20, 40)], 1, theirs=owned, may_switch=False, keep=7.9)
        self.assertNotEqual(a, "hold", why)             # near my goal he goes to the man

    def test_our_own_additions_win_over_the_learned_style(self):
        with tempfile.TemporaryDirectory() as d:
            b, s = Path(d) / "b.json", Path(d) / "s.json"
            b.write_text("{}")
            s.write_text('{"learned": {"nearest": 7.9, "length": 26}, "own": {"nearest": 5}}')
            with mock.patch.object(autoplay, "BOOK", b), mock.patch.object(autoplay, "STYLE", s):
                got = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None).book["style"]
        self.assertEqual(got, {"nearest": 5, "length": 26})

    def test_no_turning_round_before_my_goal(self):
        foes = [(34, 34)] + [(70, 5 * i + 5) for i in range(10)]
        back = autoplay.attack((30, 34), [(16, 34)], foes, 1, False, facing=(1, 0))
        self.assertNotEqual(back[0], "pass", back)
        faced = autoplay.attack((30, 34), [(16, 34)], foes, 1, False, facing=(-1, 0))
        self.assertEqual(faced[0], "pass", faced)

    @staticmethod
    def no_men(see, f):
        v = see(f)
        v.mine, v.theirs = [], []            # as recorded in the matches: the banner hides them all
        return v

    def test_no_shot_at_the_kick_off_when_a_banner_covers_the_map(self):
        frame = cv2.imread(str(Path(__file__).parent / "frames" / "banner_1.jpg"))
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.note = lambda *a: None
        p.kick = mock.Mock()
        p.radar.mine_colour = p.radar.mine_colour if p.radar.mine_colour is not None else "known"
        see = p.radar.read
        p.radar.read = lambda f: self.no_men(see, f)
        for i in range(60):
            p.tick(autoplay.normal(frame.copy()), 1000 + i / 20, 0.05)
        p.kick.assert_not_called()
        self.assertIsNotNone(p.covered_since)

    def test_goes_forward_through_midfield(self):
        # free field ahead, the only free man is behind: carry the ball on, do not play it back
        foes = [(56, 50), (75, 15), (78, 50), (103, 34)] + [(85, 5 * i + 5) for i in range(7)]
        a, way, _, why = autoplay.attack((52, 34), [(38, 30)], foes, 1, False, facing=(1, 0))
        self.assertIn(a, ("dribble", "sprint"), why)
        self.assertGreater(way[0], 0.7)
        # a man on him: then the ball back is right
        near = [(54, 34)] + foes[1:]
        self.assertEqual(autoplay.attack((52, 34), [(38, 30)], near, 1, False, facing=(-1, 0))[0], "pass")

    def test_goes_when_the_way_to_the_goal_is_open(self):
        keeper, behind = (103, 34), [(66, 30), (66, 40), (64, 20)]
        mates = [(60, 20), (58, 45), (55, 34)]                     # only men behind him
        a = autoplay.attack((72, 34), mates, [keeper] + behind, 1, True, facing=(1.0, 0.0), held=2.5)
        self.assertEqual(a[0], "sprint")                           # also when he has had the ball for long
        self.assertGreater(a[1][0], 0.9)
        a = autoplay.attack((72, 34), mates, [keeper, (77, 34), (76, 30), (76, 38)] + behind, 1, False, facing=(1.0, 0.0), held=2.5)
        self.assertNotIn("open way", a[3])                         # men in front of him
        wall = [keeper, (78.5, 34)] + behind                       # one man 6.5 m away
        self.assertIn("open way", autoplay.attack((72, 34), mates, wall, 1, False, facing=(1.0, 0.0), heading=(1.0, 0.0))[3])
        self.assertNotIn("open way", autoplay.attack((72, 34), mates, wall, 1, False, facing=(1.0, 0.0))[3])
        out = autoplay.attack((88, 33), mates, [(97, 34), (80, 34), (79, 28)], 1, True, facing=(1.0, 0.0), heading=(1.0, 0.0))
        self.assertEqual(out[0], "shoot")                           # 12:59:41: the goalkeeper came out and took the ball off his feet
        only = [keeper, (57, 29), (55, 40), (50, 20)]              # 12:55:25: nobody but the goalkeeper before him, and he passed sideways
        self.assertEqual(autoplay.attack((61, 34), [(61, 50), (50, 30)], only, 1, True, facing=(1.0, 0.0), held=1.0)[0], "sprint")
        a = autoplay.attack((78, 34), mates, [keeper] + behind, 1, True, facing=(-1.0, 0.0))
        self.assertNotEqual(a[0], "shoot")                         # no turning round for a shot from 27 m

    def test_dares_the_forward_pass_in_their_half(self):
        c = dict(mid=[0] * 9, wide=[1] * 9, weights=[0, 0, 0, 0, 1.0, -1.0, 0, 0, 0], studied=999, skill=.5, old_skill=.3)
        keeper, foes = (103, 34), [(67, 35), (73, 35.8), (90, 20), (90, 50), (50, 30)]      # a man 1.8 m beside the way: a lane between 0 and 1 m
        lane = autoplay.pass_lane((64, 34), (80, 34), foes + [keeper])
        self.assertTrue(0 < lane < 1, lane)
        a = autoplay.attack((64, 34), [(80, 34), (52, 34)], [keeper] + foes, 1, False, facing=(1.0, 0.0), held=1.0, book={"choice": c})
        self.assertEqual(a[0], "pass")
        self.assertGreater(a[1][0], 0.9)

    def test_plays_the_ball_behind_the_defence(self):
        keeper = (103, 34)
        foes = [keeper, (78, 20), (78, 30), (77, 52), (76, 60), (66, 26), (64, 44), (55, 34)]
        mates = [(75, 42), (50, 30), (50, 45)]                     # he stands 2-3 m before the line, nobody near the space behind it
        for side in (1, -1):
            t = (lambda p: p) if side > 0 else (lambda p: (105 - p[0], p[1]))
            a = autoplay.attack(t((58, 36)), [t(m) for m in mates], [t(o) for o in foes], side, False, facing=(float(side), 0.0), held=1.0)
            self.assertEqual(a[0], "through", a)
            self.assertGreater(a[1][0] * side, 0.8)
        caught = [(81, 42), (50, 30), (50, 45)]                    # the same man 3 m offside
        self.assertNotIn("behind their", autoplay.attack((58, 36), caught, foes, 1, False, facing=(1.0, 0.0), held=1.0)[3])
        guarded = foes + [(88, 42)]                                # a defender waits there
        self.assertNotIn("behind their", autoplay.attack((58, 36), mates, guarded, 1, False, facing=(1.0, 0.0), held=1.0)[3])

    def test_never_studies_before_it_plays(self):
        import inspect
        text = inspect.getsource(autoplay.AutoPlay.learn_opponents)
        self.assertIn("Popen", text)
        for slow in ("                playbook.main()", "                style.main()", "                imitate.main()"):
            self.assertNotIn("\n" + slow, text)

    def test_defends_like_the_ai(self):
        import json
        lesson = json.loads((autoplay.ROOT / "LOGS" / "defend.json").read_text())
        mine = [(20, 30), (22, 40), (30, 15), (45, 50), (50, 20), (55, 34)]
        theirs = [(33, 34), (40, 20), (42, 48), (60, 30), (70, 40), (80, 34), (100, 34)]
        ways = []
        for side in (1, -1):
            t = (lambda p: p) if side > 0 else (lambda p: (105 - p[0], p[1]))
            way, pace = autoplay.defend_like_ai(t((37, 34)), t((40, 34)), (-5.0 * side, 0.0), [t(m) for m in mine], [t(o) for o in theirs], side, lesson)
            ways.append((way[0] * side, way[1], pace))
            self.assertLess(way[0] * side, -0.7)               # he comes at my goal: go back with him, do not run at him
            self.assertTrue(pace)                              # he runs at 5 m/s, so I run too
        for a, b in zip(*ways):
            self.assertAlmostEqual(a, b, 5)                    # the same on both halves
        self.assertFalse(autoplay.defend_like_ai((32, 34), (40, 34), (-5.0, 0.0), mine, theirs, 1, lesson)[1])   # 8 m away: no running back
        self.assertIsNone(autoplay.defend_like_ai((30, 34), (60, 34), (0, 0), mine, theirs, 1, lesson))      # too far from the ball
        self.assertIsNone(autoplay.defend_like_ai((37, 34), (40, 34), (0, 0), mine, theirs, 1, None))
        self.assertIsNone(autoplay.defend_like_ai((15, 34), (20, 34), (0, 0), mine, theirs, 1, lesson))      # shooting distance: close him down

    def test_does_not_hoof_when_free(self):
        foes = [(103, 34), (27, 34), (40, 20), (45, 50), (60, 30), (62, 40)]      # the nearest is 7 m away
        for mates in ([(20, 50), (22, 14), (40, 34)], [(27, 30), (28, 38)]):
            a = autoplay.attack((20, 34), mates, foes, 1, False, True, facing=(-1.0, 0.0), held=1.0, can_clear=True)
            self.assertNotIn(a[0], ("clear", "through"), a)
        a = autoplay.attack((14, 34), [(27, 34)], [(103, 34), (16, 34), (15, 37), (17, 31), (24, 34)], 1, False, True, facing=(1.0, 0.0), held=1.0, can_clear=True)
        self.assertEqual(a[0], "clear", a)                    # a man on him in front of the goal and nobody free: out

    def test_passes_in_midfield_instead_of_running(self):
        foes = [(103, 34), (55, 42), (70, 20), (72, 34), (71, 50), (60, 15)]      # the nearest is about 6 m away
        a = autoplay.attack((50, 38), [(62, 30), (45, 20), (40, 45)], foes, 1, False, True, facing=(1.0, -0.3), heading=(1.0, 0.0), held=0.7)
        self.assertEqual(a[0], "pass", a)

    def test_goes_nearer_when_he_has_time(self):
        keeper, me, ball = (103, 34), (81.5, 34), (86, 34)
        self.assertIsNone(autoplay.running_shot(me, ball, [keeper, (80, 45), (77, 25)], 1, True))          # 19 m from goal, nobody for 10 m
        self.assertIsNotNone(autoplay.running_shot(me, ball, [keeper, (85, 40), (77, 25)], 1, True))       # one is about to reach it
        self.assertIsNotNone(autoplay.running_shot((90.5, 34), (95, 34), [keeper, (80, 45)], 1, True))     # 10 m from goal

    def test_closes_in_after_walking_beside_him(self):
        cover = [(20, 36), (22, 28)]
        for side in (1, -1):
            t = (lambda p: p) if side > 0 else (lambda p: (105 - p[0], p[1]))
            way = autoplay.close_in(t((27, 34)), t((30, 34)), (0.0, 0.0), [t(m) for m in cover], side, 1.0)
            self.assertGreater(way[0] * side, 0.8)                     # at him
        self.assertIsNone(autoplay.close_in((27, 34), (30, 34), (0, 0), cover, 1, 0.3))            # not at once
        self.assertIsNone(autoplay.close_in((27, 34), (30, 34), (0, 0), [(60, 30)], 1, 1.0))       # nobody behind me
        self.assertIsNone(autoplay.close_in((27, 34), (30, 34), (-6, 0), cover, 1, 1.0))           # he comes running: go back with him
        self.assertIsNone(autoplay.close_in((33, 34), (30, 34), (0, 0), cover, 1, 1.0))            # he is past me

    def test_does_not_waver_in_midfield(self):
        foes = [(103, 34), (47, 42), (62, 20), (66, 34), (64, 50), (55, 12)]
        a = autoplay.attack((39, 48), [(52, 56), (36, 30), (30, 60)], foes, 1, False, True, facing=(0.3, 1.0), heading=(1.0, 0.0), held=0.8)
        self.assertEqual(a[0], "pass", a)

    def test_goes_on_instead_of_playing_it_back(self):
        foes = [(103, 34), (66, 41), (68, 28), (74, 20), (75, 48), (76, 34)]
        a = autoplay.attack((58, 34), [(46, 30), (44, 40)], foes, 1, False, True, facing=(1.0, 0.0), heading=(1.0, 0.0), held=0.6)
        self.assertIn(a[0], ("dribble", "sprint"), a)
        self.assertGreater(a[1][0], 0.3, a)
        a = autoplay.attack((58, 34), [(46, 30), (44, 40)], foes + [(60.5, 34)], 1, False, True, facing=(-1.0, 0.0), held=0.6)
        self.assertEqual(a[0], "pass", a)                     # a man on him: back is right

    def test_does_what_the_ai_did(self):
        from clone import Clone, attack_view
        foes = [(103, 34), (70, 20), (72, 44), (75, 34), (50, 60), (45, 10)]
        mates = [(66, 30), (50, 20), (48, 44)]
        for side in (1, -1):
            t = (lambda p: p) if side > 0 else (lambda p: (105 - p[0], 68 - p[1]))
            view = attack_view(t((55, 30)), (0.0, 0.0), [t(m) for m in mates], [t(o) for o in foes], side, 0.5)[0]
            see = lambda c: c.attack(t((55, 30)), (0.0, 0.0), [t(m) for m in mates], [t(o) for o in foes], side, 0.5)
            d = [[0.0] * 21] * 20
            self.assertEqual(see(Clone({"attack": [[*view, 0.2, 0, 1.0, 0.0]] * 20, "defend": d}))[0], "pass")
            self.assertEqual(see(Clone({"attack": [[*view, 0.2, 2, 1.0, 0.0]] * 20, "defend": d}))[0], "shoot")
            act, way, pace = see(Clone({"attack": [[*view, 3.0, 0, 6.0, 0.0]] * 20, "defend": d}))
            self.assertEqual(act, "run")
            self.assertGreater(way[0] * side, 0.9)
            self.assertAlmostEqual(pace, 6.0, 1)
            later = Clone({"attack": [[*view, 0.8, 0, 1.0, 0.0]] * 20, "defend": d})      # the AI let it go 1.3 s after it came
            self.assertEqual(see(later)[0], "run")
            self.assertEqual(later.attack(t((55, 30)), (0.0, 0.0), [t(m) for m in mates], [t(o) for o in foes], side, 1.0)[0], "pass")
            self.assertIsNone(see(Clone({"attack": [[v + 9 for v in view] + [3.0, 0, 6.0, 0.0]] * 20, "defend": d})))      # never seen: my rules

    def test_defends_as_the_ai_did(self):
        from clone import Clone
        mine, theirs = [(20, 36), (22, 28), (25, 45), (18, 20), (40, 30)], [(40, 34), (45, 20), (48, 50), (60, 34), (70, 30), (103, 34)]
        for side in (1, -1):
            t = (lambda p: p) if side > 0 else (lambda p: (105 - p[0], p[1]))
            f = autoplay.defend_view(t((35, 34)), t((40, 34)), (0.0, 0.0), [t(m) for m in mine], [t(o) for o in theirs], side)[0]
            way, pace = Clone({"attack": [[0.0] * 15] * 20, "defend": [[*f, 3.0, 0.0]] * 20}).defend(t((35, 34)), t((40, 34)), (0.0, 0.0), [t(m) for m in mine], [t(o) for o in theirs], side)
            self.assertLess(way[0] * side, -0.9)              # towards my own goal, as recorded
            self.assertAlmostEqual(pace, 3.0, 1)
            two = [[*f, 4.0, 4.0]] * 10 + [[*f, 4.0, -4.0]] * 10      # two ways round him: the pace stays that of the AI
            _, pace = Clone({"attack": [[0.0] * 15] * 20, "defend": two}).defend(t((35, 34)), t((40, 34)), (0.0, 0.0), [t(m) for m in mine], [t(o) for o in theirs], side)
            self.assertAlmostEqual(pace, 5.66, 1)

    def test_a_few_dark_shirts_do_not_change_the_teams(self):
        from types import SimpleNamespace
        for seen_before, swaps in ((60, 0), (0, 1)):
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            done = []
            v = SimpleNamespace(phase="defend", me=(50, 30), ball=None, mine=[(10, 34)], theirs=[(90, 34)], words={}, coming=False, apart=1.0, can_shoot=False, body=None)
            p.radar = SimpleNamespace(read=lambda f: v, mine_colour=(1, 1, 1), vote=lambda f: 1, swap=lambda: done.append(1))
            p.watch_score = lambda *a: None
            p.steer = p.let_go = lambda *a: None
            for i in range(seen_before):
                p.tick(None, 1000 + i / 10, 0.1)
            p.radar.vote = lambda f: -1
            for i in range(45):
                p.tick(None, 1010 + i / 10, 0.1)
                if done:
                    break
            self.assertEqual(len(done), swaps, seen_before)

    def test_plays_it_on_in_the_build_up(self):
        foes = [(103, 34), (52, 34), (60, 20), (62, 48), (75, 30), (70, 40)]
        a = autoplay.attack((40, 34), [(48, 48), (28, 30), (30, 44)], foes, 1, False, True, facing=(1.0, 0.0), heading=(1.0, 0.0), held=0.4)
        self.assertEqual(a[0], "pass", a)
        self.assertGreater(a[1][0], 0, a)                      # forward to the free man, at once

    def test_knows_the_menus_of_the_longer_phone(self):
        import cv2
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        t = p.screens["league_ok"]
        first = np.zeros((606, 1280, 3), np.uint8)
        first[400:400 + t.shape[0], 600:600 + t.shape[1]] = t
        small = cv2.resize(first, None, fx=597 / 606, fy=597 / 606, interpolation=cv2.INTER_AREA)
        longer = np.zeros((597, 1280, 3), np.uint8)
        longer[:, 9:9 + small.shape[1]] = small[:597]
        x, y = p.find(longer, "league_ok")
        self.assertAlmostEqual(x * 1280, 9 + (600 + t.shape[1] / 2) * 597 / 606, delta=3)
        self.assertAlmostEqual(y * 597, (400 + t.shape[0] / 2) * 597 / 606, delta=3)
        self.assertIsNotNone(p.lit(longer, "league_ok"))

    def test_ball_across_my_goal_goes_at_once(self):
        def did(ball, apart, choice, words, foe=(14, 42), book=None):
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            p.note, p.kick, p.facing, p.side = (lambda *a: None), mock.Mock(), (1.0, 0.0), 1
            p.control_since = p.turn_since = None
            v = mock.Mock(ball=ball, body=(ball[0] + apart, ball[1]), me=(ball[0] + apart, ball[1]), apart=apart, mine=[], theirs=[foe], words=words, can_shoot=False)
            with mock.patch.object(autoplay, "attack", return_value=("pass", choice, 0.14, "")), mock.patch.object(autoplay.AutoPlay, "book", book or {}):
                p._attack(v, None, 1000)
            return p.kick.call_args[0] if p.kick.called else None
        clear = {"shoot": "clear"}
        a = did((11.2, 39.2), 4.4, (0.0, 1.0), clear)       # the ball of Bilbao's goal
        self.assertEqual(a[0], "clear")
        self.assertGreater(a[1][0], 0.5)                     # away from my goal
        self.assertEqual(did((10.5, 37.6), 2, (1.0, 0.0), clear)[0], "pass")       # a pass straight away: no hoofing
        self.assertIsNone(did((40, 37), 4.4, (0.0, 1.0), clear, (43, 40)))         # further out: calmly
        self.assertIsNone(did((11.2, 39.2), 4.4, (0.0, 1.0), {}))                  # the button does not say Clear

    def test_cuts_off_a_ball_that_rolls_away(self):
        spot = autoplay.cut_off((32.3, 27.6), (34.0, 29.6), (2.0, 4.0))      # before Bilbao's second goal
        self.assertGreater(spot[1], 30.5)                    # ahead of the ball, the way it rolls
        self.assertLess(autoplay.gap(spot, (34.0, 29.6)), 6)
        self.assertIsNone(autoplay.cut_off((30, 30), (36, 30), (-8.0, 0.0)))   # it comes to him
        self.assertIsNone(autoplay.cut_off((30, 30), (36, 30), (0.0, 0.0)))    # it lies still
        self.assertIsNone(autoplay.cut_off((30, 30), (31, 30), (5.0, 0.0)))    # it is at his feet
        x, y = autoplay.cut_off((95, 30), (100, 30), (20.0, 0.0))              # never outside the field
        self.assertLessEqual(x, 105)

    def test_steps_into_a_ball_across_my_goal(self):
        way = autoplay.cross_way((12, 34), (14, 46), (-3.0, -14.0), 1)
        self.assertIsNotNone(way)
        self.assertIsNone(autoplay.cross_way((12, 34), (14, 46), (-1.0, -3.0), 1))      # he dribbles: no cross
        self.assertIsNone(autoplay.cross_way((60, 34), (62, 46), (-3.0, -14.0), 1))     # far from my goal
        self.assertIsNone(autoplay.cross_way((40, 10), (14, 46), (-3.0, -14.0), 1))     # he cannot reach it

    def test_runs_down_the_wing_and_plays_it_inside(self):
        foes = [(104, 34), (88, 25), (88, 40), (75, 50), (60, 34)]
        a = autoplay.attack((60, 60), [(40, 30), (50, 40)], foes, 1, False, facing=(1.0, 0.0))
        self.assertEqual(a[0], "sprint", a)                  # room on the wing, nobody in the middle: run
        self.assertGreater(a[1][0], 0.9)
        foes = [(104, 34), (92, 52), (93, 18), (66, 52)]
        a = autoplay.attack((74, 56), [(76, 38), (50, 40)], foes, 1, False, facing=(1.0, 0.0))
        self.assertEqual(a[0], "through", a)                 # space in front of the man in the middle
        self.assertLess(a[1][1], 0)
        a = autoplay.wing_run((60, 60), [(50, 40)], [(104, 34), (66, 60)], 1, (1.0, 0.0), lambda m: True)
        self.assertIsNone(a)                                 # a man in his way: no blind run
        # 14:53:52 against Bilbao, my team to the left: three men before the goal, he ran on to the goal line
        self.assertIsNone(autoplay.wing_run((11.2, 2.0), [(13, 35), (19, 40)], [(2, 34), (13, 11), (21, 20)], -1, (-1.0, 0.0), lambda m: True))   # a man in the way of the ball
        foes, ours = [(2, 34), (11, 12), (20, 20)], [(10, 35), (14, 35), (10, 30)]                 # one second later the way was open
        a = autoplay.wing_run((5.5, 3.2), ours, foes, -1, (-1.0, 0.0), lambda m: True)
        self.assertEqual(a[0], "pass", a)
        self.assertGreater(a[1][1], 0.9)
        a = autoplay.wing_run((5.5, 3.2), ours, foes, -1, (-1.0, 0.0), lambda m: False)
        self.assertTrue(a is None or a[0] != "pass", a)     # never to an offside man

    def test_plays_it_on_at_once_like_the_owner(self):
        c = dict(mid=[0] * 9, wide=[1] * 9, weights=[0, 0, 0, 0, 1.0, -1.0, 0, 0, 0], studied=999, skill=.5, old_skill=.3)
        own = dict(c, area=66)
        foes, mates = [(104, 34), (62, 60), (75, 50), (75, 20), (60, 34)], [(58, 50), (30, 40)]
        now = lambda ball, book, side=1: autoplay.attack(ball, mates, foes, side, False, facing=(1.0, 0.0), held=0.1, book=book)
        self.assertEqual(now((45, 62), {"choice": c})[0], "sprint")              # before: my run down the wing came first
        a = now((45, 62), {"choice": c, "owner": own})
        self.assertEqual(a[0], "pass", a)
        self.assertTrue(a[3].startswith("as the owner"), a)
        self.assertIsNone(autoplay.as_owner({"owner": own}, (70, 34), 1))        # near their goal the AI is better
        self.assertIsNotNone(autoplay.as_owner({"owner": own}, (70, 34), -1))    # the same spot, my team to the left
        self.assertIsNone(autoplay.as_owner({"owner": own, "clone": 1}, (45, 34), 1))       # the clone stays the AI's copy
        self.assertIsNone(autoplay.as_owner({"owner": dict(own, skill=.3)}, (45, 34), 1))   # a lesson that knows nothing is not used
        self.assertIsNone(autoplay.as_owner({}, (45, 34), 1))
        def played(on_ball, book, ball=(50, 34), facing=(1, 0)):
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            p.note, p.kick, p.facing, p.book_now, p.side = (lambda *a: None), mock.Mock(), facing, book, 1
            p.control_since = p.turn_since = 1000 - on_ball
            v = mock.Mock(ball=ball, body=ball, me=ball, apart=0.5, mine=[], theirs=[(90, 34)], words={}, can_shoot=False)
            with mock.patch.object(autoplay, "attack", return_value=("pass", (1.0, 0.0), 0.14, "")):
                p._attack(v, None, 1000)
            return p.kick.called
        self.assertTrue(played(0.22, {"owner": own}))                            # looks that way already: at once
        self.assertFalse(played(0.22, {}))
        self.assertFalse(played(0.22, {"owner": own}, (80, 34)))
        self.assertFalse(played(0.22, {"owner": own}, facing=(0, 1)))            # not across his body

    def test_settles_before_the_pass(self):
        def played(on_ball, facing, foe=(70, 34)):
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            p.note, p.kick, p.facing, p.book_now = (lambda *a: None), mock.Mock(), facing, {}      # without the owner's lesson
            p.control_since = p.turn_since = 1000 - on_ball
            v = mock.Mock(ball=(50, 34), body=(50, 34), me=(50, 34), apart=0.5, mine=[], theirs=[foe], words={}, can_shoot=False)
            with mock.patch.object(autoplay, "attack", return_value=("pass", (1.0, 0.0), 0.14, "")):
                p._attack(v, None, 1000)
            return p.kick.called
        self.assertFalse(played(0.2, (1, 0)))            # just got it, nobody near: calm down first
        self.assertTrue(played(0.6, (1, 0)))
        self.assertTrue(played(0.6, (0, 1)))             # body across the pass: arrives as often (553 passes of the AI), do not wait
        self.assertFalse(played(0.6, (-1, 0)))           # his back to it: turn a little first
        self.assertFalse(played(0.2, (0, 1)))            # but always settle on the ball
        self.assertTrue(played(0.15, (1, 0), (52, 34)))  # a man on him: at once

    def test_keeper_sees_the_penalty_and_dives(self):
        first, run_up = [autoplay.normal(f) for f in pictures("penalty")]
        self.assertEqual(autoplay.keeper_penalty(first), "wait")
        self.assertIn(autoplay.keeper_penalty(run_up), ("wait", "now"))
        kick = first.copy()
        kick[300:450, 660:720] = (90, 30, 20)            # the taker beside the ball
        self.assertEqual(autoplay.keeper_penalty(kick), "now")
        for f in pictures("notpenalty") + pictures("attack") + pictures("defend") + pictures("banner"):
            self.assertIsNone(autoplay.keeper_penalty(autoplay.normal(f)))
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.touch.flick, p.fresh = mock.Mock(), lambda w=0: kick
        with tempfile.TemporaryDirectory() as d, mock.patch.object(autoplay, "ROOT", Path(d)):
            self.assertTrue(p.save_penalty(first, 1000))
            p.touch.flick.assert_not_called()
            self.assertTrue(p.save_penalty(kick, 1001))
            self.assertFalse(p.save_penalty(kick, 1002))         # one dive
        p.touch.flick.assert_called_once()

    def test_never_slides_in_my_own_box(self):
        foes = [(12, 34)] + [(60, 5 * i + 5) for i in range(10)]
        for me in ((11, 34), (10.8, 34.5), (13, 34)):
            a, _, why = autoplay.defend(me, (12, 34), (-2, 0), [(3, 34), (6, 30), (6, 38), (45, 10)], 1, theirs=foes, may_switch=False)
            self.assertNotEqual(a, "tackle", why)

    def test_beaten_takes_the_man_in_front_of_the_runner(self):
        foes = [(40, 34)] + [(60, 5 * i + 5) for i in range(10)]
        a, _, why = autoplay.defend((44, 34), (40, 34), (-5, 0), [(3, 34), (32, 36), (60, 20), (30, 10)], 1, theirs=foes)
        self.assertEqual(a, "switch", why)
        a, _, why = autoplay.defend((44, 34), (40, 34), (-5, 0), [(3, 34), (60, 20), (62, 40)], 1, theirs=foes)
        self.assertEqual(a, "press", why)                # nobody in front: run

    def test_waits_for_the_owner_in_the_league_menus(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.owner_leads = True
        p.guard.checked = time.time() + 1e6
        menu = np.full((606, 1280, 3), 90, np.uint8)
        p.fresh = lambda w=0.5: menu
        p.find = lambda f, name, least=0.9: (0.5, 0.5) if name == "menu_to_match" else None
        words = iter([None, None, {"pass": "Pass"}])
        p.radar.read_words = lambda f: next(words)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(autoplay, "ROOT", Path(d)), mock.patch.object(autoplay.time, "sleep"), mock.patch.object(autoplay.session, "is_granted", return_value=True):
            p.to_next_match()
            self.assertEqual(len(list((Path(d) / "LOGS" / "menus").glob("*.jpg"))), 1)      # one picture for one screen
        self.assertEqual(p.link.sent, [])                # pressed nothing

    def test_presses_nothing_in_the_shop_menus_of_the_league(self):
        def presses(finished, screens):
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            p.owner_leads, p.finished = True, finished
            p.guard.checked = time.time() + 1e6
            p.fresh = lambda w=0.5: np.full((606, 1280, 3), 90, np.uint8)
            shown = iter(screens)
            now = [None]
            def words(f):
                now[0] = next(shown)
                return {"pass": "Pass"} if now[0] == "play" else None
            p.radar.read_words = words
            p.find = lambda f, name, least=0.9: (0.5, 0.5) if name == now[0] else None
            p.touch.press = mock.Mock()
            with tempfile.TemporaryDirectory() as d, mock.patch.object(autoplay, "ROOT", Path(d)), mock.patch.object(autoplay, "UNKNOWN", Path(d) / "u"), mock.patch.object(autoplay.time, "sleep"), mock.patch.object(autoplay.session, "is_granted", return_value=True):
                p.to_next_match()
            return p.touch.press.call_count
        self.assertEqual(presses(False, ["go_next", "menu_ok", "go_next", "play"]), 0)           # before a match: the owner's menus
        self.assertEqual(presses(True, ["go_next", "menu_tap_to_close", "play"]), 2)            # the result screens
        self.assertEqual(presses(True, ["go_next"] + ["shop"] * 5 + ["go_next", "play"]), 1)    # later the owner has the screen

    def test_knows_the_way_through_the_league_menus(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(autoplay, "ROOT", Path(d)):
            for name, button, x, y in (("points", "league_ok", 0.5, 0.835), ("failed", "league_seen", 0.5, 0.775), ("key", "league_seen", 0.5, 0.798), ("keylegend", "league_seen", 0.61, 0.69), ("legend", "league_confirm", 0.67, 0.89), ("kit", "go_next", 0.88, 0.91), ("plan", "menu_to_match", 0.86, 0.91)):
                b, at = p.league_button(autoplay.normal(pictures("league_" + name)[0]))
                self.assertEqual(b, button, name)
                self.assertAlmostEqual(at[0], x, delta=0.03)
                self.assertAlmostEqual(at[1], y, delta=0.03)
            home = autoplay.normal(pictures("league_home")[0])
            self.assertEqual([p.league_button(home) is None for _ in range(4)], [True, True, True, False])
            shops = pictures("noleague_")                 # loan shop, another level, the squad
            self.assertEqual(len(shops), 4)
            for f in shops:
                for _ in range(6):
                    self.assertIsNone(p.league_button(autoplay.normal(f)))
            (Path(d) / "LOGS").mkdir()
            (Path(d) / "LOGS" / "HOLD_MENUS").touch()
            for _ in range(6):
                self.assertIsNone(p.league_button(home))

    def test_a_held_button_is_pressed_once_and_let_go_where_it_was_pressed(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.link.touch = mock.Mock()
        p.hold("dash")
        p.hold("dash")
        self.assertEqual(p.link.touch.call_count, 1)
        p.let_go()
        down, up = (c.args for c in p.link.touch.call_args_list)
        self.assertEqual((down[0], up[0], down[2:]), (autoplay.DOWN, autoplay.UP, up[2:]))
        self.assertFalse(hasattr(p, "second"))              # calling a second man cost goals: it must not come back

    def test_shoots_from_far_when_the_way_is_open(self):
        far = [(80, 10), (80, 58), (82, 52)]
        self.assertEqual(autoplay.attack((76, 34), [(60, 34)], far + [self.keeper, (81, 30)], 1, True)[0], "shoot")
        # a man in the way: no shot
        self.assertNotEqual(autoplay.attack((76, 34), [(60, 34)], far + [self.keeper, (82, 33.5), (82, 35)], 1, True)[0], "shoot")

    def test_does_not_turn_back_at_their_goal(self):
        foes = [self.keeper, (80, 34), (84, 25), (84, 43)]
        a = autoplay.attack((74, 34), [(60, 34), (58, 20)], foes, 1, False, facing=(1, 0))
        self.assertNotIn(a[0], ("pass", "through"))

    def test_shoots_in_his_stride_when_through_on_goal(self):
        foes = [(99, 30), (77, 18), (75, 24)]            # the chance of 06:34:10
        way, seconds, _ = autoplay.running_shot((81.5, 25), (85, 26), foes, 1, True)
        self.assertGreater(way[0], 0.8)
        self.assertTrue(0.1 < seconds < 0.3)
        self.assertIsNotNone(autoplay.running_shot((105 - 81.5, 25), (20, 26), [(105 - x, y) for x, y in foes], -1, True))
        self.assertIsNone(autoplay.running_shot((81.5, 25), (85, 26), foes, 1, False))                 # no Shoot button
        self.assertIsNone(autoplay.running_shot((81.5, 25), (85, 26), foes + [(86, 27)], 1, True))     # a defender has it
        self.assertIsNone(autoplay.running_shot((60, 25), (63, 26), foes, 1, True))                    # too far out
        self.assertIsNone(autoplay.running_shot((88, 26), (85, 26), foes, 1, True))                    # the ball is behind him

    def test_his_mark_does_not_jump_away_from_a_still_ball(self):
        from perception.radar import View
        def see(now, me, ball, speed=0.0, coming=True, phase="attack"):
            v = View(words={})
            v.phase, v.me, v.body, v.ball, v.coming, v.apart = phase, me, me, ball, coming, autoplay.gap(me, ball)
            p.keep_place(v, now, speed)
            return v
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        see(100, (40, 20), (40, 20), coming=False)
        v = see(100.1, (97, 36), (40, 20))               # 06:40:03: seen 60 m away
        self.assertEqual((v.coming, v.me), (False, (40, 20)))
        self.assertTrue(see(100.2, (60, 30), (44, 22), speed=14).coming)       # the ball rolls: a real pass
        p.kick_at = 100.0
        self.assertTrue(see(100.3, (60, 30), (41, 20)).coming)                 # just kicked
        p.kick_at = 0
        self.assertTrue(see(102.5, (60, 30), (41, 20)).coming)                 # too long ago
        see(103, (40, 20), (40, 20), coming=False)
        see(103.1, (40, 20), (40, 20), phase="defend")
        self.assertTrue(see(103.2, (60, 30), (40, 20)).coming)                 # the ball was lost in between

    def test_leaves_the_last_line_to_the_game(self):
        foes = [(55, 34)] + [(70, 5 * i + 5) for i in range(10)]
        mates = [(3, 34), (38, 44), (44, 38), (50, 15), (62, 30)]
        a, way, why = autoplay.defend((38, 28), (55, 34), (-2, 0), mates, 1, theirs=foes, leave=True)
        self.assertEqual(a, "switch", why)
        self.assertIn("44,38", why)                      # the midfielder in front of the ball, not the other centre back
        self.assertNotEqual(autoplay.defend((38, 28), (55, 34), (-2, 0), mates, 1, theirs=foes, leave=True, may_switch=False)[0], "switch")

    def test_stays_in_the_box_at_their_corner(self):
        foes = [(103, 67)] + [(97, 28 + i) for i in range(10)]
        a, way, why = autoplay.defend((88, 34), (103, 67), (0, 0), [(95, 30), (96, 38)], -1, theirs=foes)
        self.assertEqual(a, "hold", why)
        self.assertIn("corner", why)
        self.assertGreater(way[0], 0.7)                  # to the near post, not to the flag
        a, way, why = autoplay.defend((17, 34), (2, 1), (0, 0), [(10, 30)], 1, theirs=foes)
        self.assertLess(way[0], -0.7)
        self.assertLess(way[1], 0)

    def test_clears_the_way_he_looks(self):
        foes = [(97, 40)] + [(60, 5 * i + 5) for i in range(10)]
        a, way, _, why = autoplay.attack((99, 44), [(80, 40)], foes, -1, False, facing=(0.1, 1.0), can_clear=True)
        self.assertEqual(a, "clear", why)
        self.assertLess(autoplay.off((0.1, 1.0), way), 60)
        self.assertLess(way[0], 0)                       # never towards my own goal line

    def test_goes_back_with_a_runner_and_does_not_run_at_him(self):
        mates, foes = [(20, 20), (22, 50), (3, 34)], [(38, 34), (60, 20)]
        a, way, why = autoplay.defend((30, 36), (38, 34), (-4, 0), mates, 1, False, foes)      # he comes at 4 m/s, I stand 8 m in front of him
        self.assertIn("with him", why)
        self.assertEqual(a, "contain")                       # Match-up, no sprint
        a, way, why = autoplay.defend((35.8, 35), (38, 34), (-6, 0), mates, 1, False, foes)    # he is about to run past
        self.assertEqual(a, "press", why)
        self.assertLess(way[0], -0.5)                        # towards my own goal
        turned = autoplay.defend((105 - 35.8, 33), (67, 34), (6, 0), [(105 - x, 68 - y) for x, y in mates], -1, False, [(105 - x, 68 - y) for x, y in foes])
        self.assertAlmostEqual(turned[1][0], -way[0], 5)     # the same on the other side of the pitch

    def test_gives_a_shooter_no_room(self):
        foes = [(19, 34)] + [(60, 5 * i + 5) for i in range(10)]
        mates = [(3, 34), (45, 10), (45, 50), (50, 30)]
        a, way, why = autoplay.defend((14, 35), (19, 34), (-1, 0), mates, 1, theirs=foes, may_switch=False)
        self.assertEqual(a, "press", why)
        self.assertGreater(way[0], 0.8)                  # towards him
        foes[0] = (36, 34)
        a, _, why = autoplay.defend((31, 35), (36, 34), (-1, 0), mates, 1, theirs=foes, may_switch=False)
        self.assertEqual(a, "contain", why)              # further out he keeps his distance

    def test_switch_points_at_the_man_who_stands_in_the_way(self):
        foes = [(40, 34)] + [(60, 5 * i + 5) for i in range(10)]
        # one man is nearer to the ball but beside the run, another stands in the way
        a, way, why = autoplay.defend((44, 30), (40, 34), (-5, 0), [(3, 34), (37.5, 42), (31, 34), (60, 20)], 1, theirs=foes)
        self.assertEqual(a, "switch", why)
        self.assertIn("at 31,34", why)
        self.assertLess(autoplay.off(way, autoplay.unit((44, 30), (31, 34))), 1)

    def test_learns_how_fast_opponents_break(self):
        rows = []
        for n in range(8):                               # eight breaks of about four seconds
            for i in range(50):
                x = 60 - i * 1.1
                rows.append({"t": n * 100 + i / 10, "p": "defend", "c": False, "a": "press", "w": "", "s": 1, "b": [x, 34], "me": [x - 3, 34],
                             "m": [[10, 34]], "o": [[x, 34]] + [[70, 5 * k] for k in range(9)]})
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
            import playbook
            import style
            with mock.patch.object(autoplay, "TRACES", Path(d)), mock.patch.object(playbook, "main"), mock.patch.object(style, "main"):
                p.learn_opponents()
        self.assertAlmostEqual(p.counter_time, 3.2, delta=0.3)

    def test_a_loose_ball_is_taken_not_guarded(self):
        far = [(80, 5 * i + 5) for i in range(11)]
        a = autoplay.defend((46, 30), (50, 34), (0, 0), [], 1, theirs=far)
        self.assertEqual(a[0], "press")
        self.assertLess(autoplay.off(a[1], (1, 1)), 3)
        owned = far[:10] + [(50.5, 34)]
        self.assertEqual(autoplay.defend((46, 34), (50, 34), (0, 0), [], 1, theirs=owned)[0], "contain")

    def test_never_passes_to_an_offside_player(self):
        def flip(p, side):
            return p if side > 0 else (105 - p[0], p[1])
        foes = [self.keeper, (80, 20), (80, 48), (66, 34), (64, 36)]
        rng = np.random.default_rng(1)
        passes = 0
        for n in range(3000):
            side = 1 if n % 2 else -1
            mates = [(float(x), float(y)) for x, y in zip(rng.uniform(40, 100, 7), rng.uniform(3, 65, 7))]
            ball = (float(rng.uniform(45, 75)), float(rng.uniform(8, 60)))
            a = autoplay.attack(flip(ball, side), [flip(m, side) for m in mates], [flip(f, side) for f in foes], side, False)
            if a[0] not in ("pass", "through"):
                continue
            passes += 1
            line = max(80, ball[0])
            for m in mates:                                    # whoever stands in the direction of the pass is onside
                if m[0] > line and autoplay.gap(m, ball) > 4 and autoplay.gap(m, ball) < 20:
                    self.assertGreater(autoplay.off(a[1], autoplay.unit(flip(ball, side), flip(m, side))), 13.9)
        self.assertGreater(passes, 1000)

    def test_a_rising_defence_needs_more_room(self):
        foes = [self.keeper, (80, 20), (80, 48), (59, 32)]
        mate = [(77.5, 40)]
        self.assertIn(autoplay.attack((60, 34), mate, foes, 1, False, rise=0)[0], ("pass", "through"))
        self.assertNotIn(autoplay.attack((60, 34), mate, foes, 1, False, rise=5)[0], ("pass", "through"))

    def test_own_half_and_behind_the_ball_are_never_offside(self):
        line = autoplay.offside_line((30, 34), [(40, 30), (41, 30)], 1)
        self.assertEqual(line, 52.5)
        self.assertEqual(autoplay.offside_line((90, 34), [(104, 34), (80, 30)], 1), 90)
        self.assertEqual(autoplay.offside_line((15, 34), [(1, 34), (25, 30)], -1), -15)

    def test_wins_time_when_every_pass_is_blocked(self):
        mates, foes = [(60, 34), (52, 46)], [(53, 34), (51, 39.5), (90, 30), self.keeper]
        a = autoplay.attack((50, 34), mates, foes, 1, False)
        self.assertEqual(a[0], "shield")
        for f in foes[:2]:                                      # he moves away from both
            self.assertGreater(autoplay.off(a[1], autoplay.unit((50, 34), f)), 60)

    def test_pass_goes_to_the_free_side(self):
        straight = autoplay.attack((50, 34), [(66, 34)], [(48.5, 35), (77, 35), self.keeper], 1, False)
        self.assertEqual(straight[0], "pass")
        self.assertAlmostEqual(straight[1][1], 0, delta=0.02)
        two = autoplay.attack((50, 34), [(64, 26), (64, 44)], [(48.5, 35), (64, 23.4), (80, 35), self.keeper], 1, False)
        self.assertIn(two[0], ("pass", "through"))
        self.assertGreater(two[1][1], 0.2)                      # the free teammate, not the guarded one

    def test_calms_down_after_a_sprint_before_shooting(self):
        def shot(dash):
            p, kicks = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None), []
            p.kick = lambda *a: kicks.append(round(t, 2))
            p.note = lambda *a: None
            if dash:
                p.held, p.dash_at = "dash", 1000.3
            for i in range(40):
                t = i / 25
                b = (92 + 2 * t, 34)
                v = mock.Mock(apart=0, body=b, ball=b, me=b, mine=[(70, 10)], theirs=[(88, 60), self.keeper], can_shoot=True)
                p.watch_body(b, 1000 + t)
                p._attack(v, None, 1000 + t)
                if kicks:
                    return kicks[0]
        self.assertGreater(shot(True), shot(False))

    def test_stick_stays_on_the_target_until_the_ball_leaves(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.note, ways = lambda *a: None, []
        p.steer = ways.append
        p.kick_at, p.kick_way = 1000.0, (0, 1)
        b = (50, 34)
        v = mock.Mock(apart=0, body=b, ball=b, me=b, mine=[(70, 10)], theirs=[self.keeper], can_shoot=False)
        p._attack(v, None, 1000.3)
        self.assertEqual(ways, [(0, 1)])
        p._attack(v, None, 1000.6)
        self.assertNotEqual(ways[-1], (0, 1))

    def play(self, run, apart=lambda t: 0):
        """Feed positions to the player and collect what it does. run(t) -> ball position."""
        p, kicks = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None), []
        p.kick = lambda name, way, s: kicks.append((round(t, 2), name))
        p.note = lambda *a: None
        for i in range(40):
            t = i / 25
            v = mock.Mock(apart=apart(t), body=(run(t)[0] - apart(t), 34), ball=run(t), me=run(t), mine=[(70, 10)], theirs=[(88, 60), self.keeper], can_shoot=True)
            p.watch_body(v.me, 1000 + t)
            p._attack(v, None, 1000 + t)
            if kicks:
                break
        return p, kicks

    def test_turns_before_shooting(self):
        facing_goal = self.play(lambda t: (92.5 + 3 * t, 34))[1]
        wrong_way = self.play(lambda t: (94 - 4 * t if t < 0.5 else 92 + 4 * (t - 0.5), 34))[1]
        self.assertEqual(facing_goal[0][1], "shoot")
        self.assertLess(facing_goal[0][0], 0.4)
        self.assertEqual(wrong_way[0][1], "shoot")
        self.assertGreater(wrong_way[0][0], 0.6)

    def test_waits_until_the_ball_is_at_his_feet(self):
        kicks = self.play(lambda t: (91 + 3 * t, 34), lambda t: 4 if t < 0.6 else 1.2)[1]
        self.assertEqual(kicks[0][1], "shoot")
        self.assertGreater(kicks[0][0], 0.6)

    def test_passes_out_of_pressure(self):
        a = autoplay.attack((50, 34), [(58, 20), (30, 34)], [(52, 34), (51.5, 36), (90, 30), self.keeper], 1, False)
        self.assertIn(a[0], ("pass", "through"))

    def test_runs_into_open_space(self):
        a = autoplay.attack((50, 34), [], [self.keeper, (85, 10)], 1, False)
        self.assertEqual(a[0], "dribble")               # calm on the ball: he runs only on a counter or near the goal
        self.assertGreater(a[1][0], 0.7)

    def test_defends_goal_side_and_keeps_the_near_player(self):
        a, way, _ = autoplay.defend((30, 34), (50, 34), (0, 0), [(10, 10)], 1)
        self.assertEqual(a, "press")
        self.assertGreater(way[0], 0.9)
        self.assertEqual(autoplay.defend((46, 34), (50, 34), (0, 0), [], 1)[0], "contain")       # the last man does not dive in
        self.assertEqual(autoplay.defend((49, 34), (50, 34), (0, 0), [(42, 34)], 1)[0], "tackle")
        self.assertNotEqual(autoplay.defend((49, 34), (50, 34), (0, 0), [], 1)[0], "tackle")
        self.assertNotIn(autoplay.defend((54, 34), (50, 34), (0, 0), [(49, 34)], 1)[0], ("contain", "tackle"))
        self.assertEqual(autoplay.defend((80, 34), (50, 34), (0, 0), [(44, 34)], 1)[0], "switch")


class Teams(unittest.TestCase):
    def test_a_turquoise_shirt_is_not_my_mark(self):
        seen = pictures("cyan_kit")
        self.assertTrue(seen)
        for f in seen:                                   # he has the ball at his feet in all of them
            v = Radar().read(f)
            self.assertLess(v.apart, 2.6)
            self.assertFalse(v.coming)

    def test_a_shirt_in_the_shade_is_not_my_mark(self):
        for f in pictures("cyan_body"):
            v = Radar().read(f)
            self.assertLess(autoplay.gap(v.me, v.ball), 8)

    def test_an_opponent_under_the_ball_mark_is_not_forgotten(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        for i in range(20):                              # he runs at the ball and disappears under its mark
            x = 60 - i * 0.5
            v = mock.Mock(ball=(50, 34), me=(50, 34), mine=[], theirs=[(x, 34), (90, 34)] if x > 54 else [(90, 34)])
            p.remember_hidden(v, 1000 + i / 10)
        self.assertLess(min(autoplay.gap(o, v.ball) for o in v.theirs), 3.5)
        v = mock.Mock(ball=(50, 34), me=(50, 34), mine=[], theirs=[(90, 34)])
        p.remember_hidden(v, 1006)
        self.assertEqual(len(v.theirs), 1)               # but not for ever

    def test_a_marked_teammate_does_not_look_free(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        for i in range(20):                              # the marker comes close and is covered by my teammate's dot
            x = 78 - i * 0.6
            mate = (70 + i * 0.1, 20)
            v = mock.Mock(ball=(50, 34), me=(50, 34), mine=[mate], theirs=[(x, 20)] if x > 73.5 else [])
            p.remember_hidden(v, 1000 + i / 10)
        self.assertLess(min(autoplay.gap(o, mate) for o in v.theirs), 3)

    def test_the_ring_on_the_grass_is_not_the_mark_on_the_map(self):
        v = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None).radar.read(pictures("sideline")[0])
        self.assertLess(autoplay.gap(v.me, v.ball), 6)

    def test_my_goalkeeper_does_not_swap_the_teams(self):
        p = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None)
        p.note = lambda *a: None
        self.assertTrue(p.radar.learn_teams(pictures("attack") + pictures("defend")))
        mine = p.radar.mine_colour.copy()
        with mock.patch.object(p.touch, "press"):
            for i in range(60):
                p.tick(pictures("keeper")[0], 1000 + i / 25, 0.04)
        self.assertTrue((p.radar.mine_colour == mine).all())


class WholeMatch(unittest.TestCase):
    def test_sees_a_goal_on_the_score_board(self):
        p, lines = autoplay.AutoPlay(Link(), Guard(), log=lambda t: None), []
        p.write_trace = lines.append
        before, after = pictures("attack")[0].copy(), pictures("attack")[0].copy()
        for f, text in ((before, "0"), (after, "1")):
            for a, b in autoplay.SCORE:
                f[15:48, a - 2:b + 2] = (0, 230, 230)
            cv2.putText(f, "0", (autoplay.SCORE[0][0] + 5, 42), 0, 0.8, (60, 0, 0), 3)
            cv2.putText(f, text, (autoplay.SCORE[1][0] + 5, 42), 0, 0.8, (60, 0, 0), 3)
        for i in range(16):
            p.watch_score(before if i < 8 else after, 1000 + i)
        self.assertEqual([q["goal"] for q in lines], [[1]])
        for i in range(8):                               # the owner restarts the match: 0-0 again is no goal
            p.watch_score(before, 1020 + i)
        for i in range(8):
            p.watch_score(after, 1040 + i)
        self.assertEqual([q["goal"] for q in lines], [[1], [1]])
        lines.pop()
        both = after.copy()                              # both numbers look different for some seconds: no goal
        for a, b in autoplay.SCORE:
            both[15:48, a - 2:b + 2] = (0, 230, 230)
            cv2.putText(both, "8", (a + 5, 42), 0, 0.8, (60, 0, 0), 3)
        for i in range(14):
            p.watch_score(both if i < 6 else after, 1020 + i)
        self.assertEqual(len(lines), 1)

    def test_finds_the_cause_of_a_lost_ball(self):
        import match_review
        row = {"c": False, "s": 1, "me": [50, 34], "m": [[60, 34]], "o": [[56, 35], [80, 30]], "b": [50, 34]}
        rows = [dict(row, t=i / 10, p="attack", a="dribble", w="") for i in range(20)]
        rows += [dict(row, t=2.0, p="attack", a="pass", w="strength 1.0, pass 12 m, lane 2.1, onside 9, body 5")]
        rows += [dict(row, t=2.1 + i / 10, p="defend", a="press", w="") for i in range(20)]
        r = match_review.review(rows)
        self.assertEqual([f["cause"] for f in r["faults"]], ["pass through a guarded lane"])
        self.assertEqual((r["passes"], r["passes_lost"]), (1, 1))


class NewCode(unittest.TestCase):
    def test_running_player_takes_approved_code_and_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            ok, logs = Path(d) / "ok", []
            p = autoplay.AutoPlay(Link(), Guard(), log=logs.append)
            first, p.votes = p.__class__, 33
            with mock.patch.object(autoplay, "APPROVED", ok):
                p.take_new_code()
                self.assertIs(p.__class__, first)            # nothing approved
                ok.write_text("another version")
                p.code = "old"
                p.take_new_code()
                self.assertIs(p.__class__, first)            # approved text is not the file on disk
                ok.write_text(autoplay.fingerprint())
                p.take_new_code()
            self.assertIsNot(p.__class__, first)
            self.assertEqual(p.votes, 33)                    # what it learned in this match stays
            self.assertIs(p.old_class, first)


if __name__ == "__main__":
    code = autoplay.fingerprint()
    if len(sys.argv) == 1:                               # all tests, in parts side by side
        import subprocess
        names = [t.id().split(".", 1)[1] for group in unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]) for t in group]
        parts = [subprocess.Popen([sys.executable, __file__, *names[i::4]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") for i in range(4)]
        out = [q.communicate()[0] for q in parts]
        ran = sum(int(m) for o in out for m in re.findall(r"^Ran (\d+) test", o, re.M))
        good = all(q.returncode == 0 for q in parts) and ran == len(names) and code == autoplay.fingerprint()
        print(*[o for o, q in zip(out, parts) if q.returncode], f"Ran {ran} of {len(names)} tests", "OK" if good else "FAILED", sep="\n")
    else:
        sys.exit(not unittest.main(exit=False).result.wasSuccessful())
    if good:
        autoplay.APPROVED.write_text(autoplay.fingerprint())
        print("Approved: a running match takes this code now")
    sys.exit(not good)