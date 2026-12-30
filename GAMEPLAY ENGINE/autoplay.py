"""Plays a match by itself, on this computer, without Claude.

It reads the small map and the words on the buttons many times a second (perception/radar.py),
chooses run, pass, through ball, shot or tackle, and presses the buttons. It starts only after it
has seen the word Restart in the pause menu, which only matches against the computer have.

    python "GAMEPLAY ENGINE/autoplay.py" [--seconds 60] [--debug FOLDER]
"""
import argparse
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from adb_controller.adb import Adb, PhoneError, load_config  # noqa: E402
from connection_manager import session  # noqa: E402
from perception.radar import LENGTH, SPOTS, WIDTH, Radar, normal  # noqa: E402
from scrcpy_manager.link import ScrcpyLink  # noqa: E402
from techniques import bonus  # noqa: E402
from touch_controller.touch import BUTTON, DOWN, MOVE, UP, TouchController  # noqa: E402

STICK, TRAVEL = (0.156, 0.766), 0.13
SCREENS = ROOT / "GAMEPLAY ENGINE" / "perception" / "screens"   # pictures of the menu buttons it may press
UNKNOWN = ROOT / "LOGS" / "unknown_screens"
JOURNAL = ROOT / "LOGS" / "autoplay.jsonl"
TRACES = ROOT / "LOGS" / "trace"                        # every tenth of a second of every match
SCORE = ((127, 155), (161, 189))                       # the two numbers on the score board, pixels at 1280 wide
APPROVED = ROOT / "LOGS" / "autoplay.approved"         # fingerprint of the code that passed test_autoplay.py
MENUS = ("menu_to_match", "menu_ok", "menu_tap_to_close", "go_next", "go_skip")   # all it may press between two matches
SHOT_RANGE = 20
PLAYER = ROOT / "LOGS" / "player.txt"                   # "bot" or "clone", written by the dashboard
STYLE = ROOT / "LOGS" / "playing_style.json"          # their way of playing, and our own additions (style.py)
BOOK = ROOT / "LOGS" / "playbook.json"                 # what playbook.py learned from the opponents' and our own matches
# degrees the body may be off the kick. 553 passes of the game's AI: 86-89 % arrive at every angle, 159 of ours: no difference either.
# Waiting until he had turned to 20 degrees only let the free man be marked; that rule is gone. Settling on the ball stays: it did help
TURN = {"clear": 100, "shoot": 45, "through": 95, "pass": 95}


def gap(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def who_plays():
    """"bot" (my rules and proven lessons) or "clone" (the copy of the game's AI), chosen in the dashboard. The bot unless the clone was chosen."""
    try:
        return "clone" if PLAYER.read_text(encoding="utf-8").strip() == "clone" else "bot"
    except OSError:
        return "bot"


def as_first_phone(frame):
    """The menu pictures were taken on a Note10+ (1280x606). The game draws its menus by the height of the screen, so on the longer
    Note20 Ultra (1280x597) the letters are 1.5 % smaller and several buttons were not recognised."""
    h, w = frame.shape[:2]
    return cv2.resize(frame, None, fx=606 / h, fy=606 / h) if w == 1280 and 560 <= h < 604 else frame


def cross_way(me, ball, speed, side, pace=7.0):
    """Towards the way of a ball they play across my goal, else None. Bilbao scored so twice on 30 December: my man stood and watched it go by."""
    own = (0.0 if side > 0 else LENGTH, WIDTH / 2)
    if gap(ball, own) > 28 or math.hypot(*speed) < 8:
        return None
    for k in range(1, 13):
        t = k / 10
        spot = (ball[0] + speed[0] * t, ball[1] + speed[1] * t)
        if not (0 < spot[0] < LENGTH and 0 < spot[1] < WIDTH):
            return None
        if gap(spot, own) < 15 and gap(me, spot) <= pace * t + 0.5:
            return unit(me, spot) if gap(me, spot) > 0.3 else (0.0, 0.0)
    return None


def wing_run(ball, mates, foes, side, facing, onside, clean=lambda way, far: True):
    """What the owner asked on 30 December, 14:51: a man on the wing with room runs with the ball, and when there is space in the middle
    he plays the through ball there. -> a choice of attack(), or None."""
    left = (LENGTH - ball[0]) if side > 0 else ball[0]          # metres to their goal line
    if abs(ball[1] - WIDTH / 2) < 13 or not 1 < left < 62:
        return None
    best = None
    for m in mates:
        if abs(m[1] - WIDTH / 2) > 13 or not onside(m) or (m[0] - ball[0]) * side < -4:
            continue
        spot = (m[0] + 7 * side, m[1] + 0.15 * (WIDTH / 2 - m[1]))
        far, open_ = gap(ball, spot), min((gap(o, spot) for o in foes), default=20)
        if not (3 < spot[0] < LENGTH - 5 and 9 < far < 32) or off(facing, unit(ball, spot)) > 100 or not clean(unit(ball, spot), far):
            continue
        room = pass_lane(ball, spot, foes)
        if room > 2 and open_ > gap(m, spot) * 0.8 and (best is None or room + open_ > best[0]):
            best = (room + open_, spot, room, far)
    if best:
        return "through", unit(ball, best[1]), 0.07 + best[3] * 0.004, f"from the wing into the middle, {best[3]:.0f} m, lane {best[2]:.1f}"
    if left < 22:      # 30 December, 14:53: he ran on to the goal line and lost it there, with three of us free before the goal
        for m in mates:
            far, open_ = gap(ball, m), min((gap(o, m) for o in foes), default=20)
            if abs(m[1] - WIDTH / 2) > 15 or (LENGTH - m[0] if side > 0 else m[0]) > 26 or not 8 < far < 38 or not onside(m):
                continue
            to = unit(ball, m)
            room = pass_lane(ball, m, foes)
            if room > 1.2 and open_ > 2 and off(facing, to) < 115 and clean(to, far) and (best is None or min(room, 4) + min(open_, 6) > best[0]):
                best = (min(room, 4) + min(open_, 6), m, room, far)
        if best:
            return "pass", unit(ball, best[1]), 0.07 + best[3] * 0.004, f"cut back from the wing, {best[3]:.0f} m, lane {best[2]:.1f}"
    ahead = min((gap(o, (ball[0] + k * side, ball[1])) for o in foes for k in (3, 6, 10)), default=20)
    if left > 16 and ahead > 5 and min((gap(o, ball) for o in foes), default=20) > 3:
        return "sprint", (float(side), 0.0), 0, f"run down the wing, room {ahead:.0f} m"
    return None


def cut_off(me, ball, speed, pace=7.0):
    """Where he can meet a ball that rolls away from him, else None. 30 December 14:41, Bilbao's second goal: a free ball 4 m away, the nearest
    opponent 10 m, and he ran 2.4 s behind it, towards where it was."""
    away = unit(me, ball)
    if gap(me, ball) < 1.5 or speed[0] * away[0] + speed[1] * away[1] < 1:
        return None
    for k in range(1, 26):
        t = k / 10
        roll = t * (1 - 0.15 * t)                    # the grass slows it down
        spot = (min(LENGTH, max(0, ball[0] + speed[0] * roll)), min(WIDTH, max(0, ball[1] + speed[1] * roll)))
        if gap(me, spot) <= pace * t:
            return spot
    return spot


def curve(facing, way, most):
    """Turn like a runner: in a bend of at most so many degrees at a time, never on the spot."""
    if not facing or off(facing, way) <= most:
        return way
    left = facing[0] * way[1] - facing[1] * way[0] >= 0
    a = math.atan2(facing[1], facing[0]) + math.radians(most if left else -most)
    return math.cos(a), math.sin(a)


def arrives(book, ball, to, others, side, facing):
    """The chance that a pass arrives, as learned from all recorded passes; None while that knowledge is too weak."""
    b = (book or {}).get("pass")
    if not b or b["studied"] < 120 or b["skill"] < max(0.62, b["old_skill"] + 0.02):
        return None
    from playbook import features
    z = b["base"] + sum(w * (x - m) / s for w, x, m, s in zip(b["weights"], features(ball, to, others, side, facing), b["mid"], b["wide"]))
    return 1 / (1 + math.exp(-z))


OWNER_CALM = 0.0     # metres forward are not held back in the owner's area: 69 % of the owner's passes at the back go forward (AI 60 %)
OWNER_BACK = 0.25    # my fear of a ball back, points a metre (0.5 without the owner's lesson)


def as_owner(book, ball, side):
    """The owner's lesson (owner_style.py) where the owner beats the AI: building up, up to 66 m from my own goal line. Else None."""
    c = (book or {}).get("owner")
    if not c or c["studied"] < 80 or c["skill"] <= c["old_skill"] or (book or {}).get("clone"):
        return None
    return c if (ball[0] if side > 0 else LENGTH - ball[0]) < c["area"] else None


def as_the_ai(book, ball, mates, others, side, facing):
    """How much the game's AI would like to pass to each man (imitate.py); None while that is not known better than my own rule."""
    c = (book or {}).get("choice")
    if not c or not mates or c["studied"] < 150 or c["skill"] < c["old_skill"] + 0.05:
        return None
    from imitate import options
    c = as_owner(book, ball, side) or c
    x = options(ball, mates, others, side, facing)
    return ((x - np.array(c["mid"])) / np.array(c["wide"])) @ np.array(c["weights"])


def behind_them(ball, mates, foes, side):
    """The ball into the space behind the defence, as the game's AI plays it -> (spot, the man who runs) or None.
    81 of them from 48-80 m: 77 % kept, 75 % in the box within 6 s; forward balls to feet 29 %. All five goals of the AI had one."""
    line, best = offside_line(ball, foes, side), None
    for m in mates:
        room = line - m[0] * side
        if not 1.0 <= room <= 8 or not 4 < gap(ball, m) < 34:
            continue
        for reach in (8, 12, 16):
            for k in (-5, 0, 5):
                p = (m[0] + reach * side, min(WIDTH - 5, max(5, m[1] + k)))
                if not 7 < (p[0] if side > 0 else LENGTH - p[0]) < 98 or p[0] * side < line + 1 or not 9 < gap(ball, p) < 38 or (p[0] - ball[0]) * side < 7:
                    continue
                run, foe, way = gap(m, p), min(gap(o, p) for o in foes), pass_lane(ball, p, foes)
                if foe < 0.9 * run or way < 1.0:
                    continue
                v = 4 * min(foe / run, 2) + min(way, 4) - 0.15 * gap(p, (LENGTH if side > 0 else 0.0, WIDTH / 2)) - 0.1 * abs(gap(ball, p) - 22)
                if best is None or v > best[0]:
                    best = (v, p, m)
    return best[1:] if best else None


def lane(a, b, others):
    """Distance from the line a-b to the nearest of the others that could reach it."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy or 1
    best = 99.0
    for o in others:
        t = ((o[0] - a[0]) * dx + (o[1] - a[1]) * dy) / n
        if 0.05 < t < 1.1:
            best = min(best, gap(o, (a[0] + t * dx, a[1] + t * dy)) - 1.5 * t)
    return best


def pass_lane(a, b, others):
    """Like lane, for a rolling pass: a good defender starts to run and reaches further the longer it rolls."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy or 1
    reach, best = 0.16 * math.sqrt(n), 99.0
    for o in others:
        t = ((o[0] - a[0]) * dx + (o[1] - a[1]) * dy) / n
        if 0.03 < t < 1.1:
            best = min(best, gap(o, (a[0] + t * dx, a[1] + t * dy)) - reach * min(t, 0.85))
    return best


def unit(a, b):
    n = gap(a, b) or 1
    return (b[0] - a[0]) / n, (b[1] - a[1]) / n


def off(a, b):
    """Degrees between two directions, 0 when one of them is unknown."""
    if not a or not b:
        return 0.0
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def offside_line(ball, theirs, side):
    """How far forward (x * side) a receiver may stand: the second last opponent, the ball or the halfway line."""
    deep = sorted((o[0] * side for o in theirs), reverse=True)
    if len(deep) > 11:                       # one dot too many: a wrong one must not move the line back
        deep = deep[len(deep) - 11:]
    end = LENGTH if side > 0 else 0.0
    return max(deep[1] if len(deep) > 1 else -end - LENGTH, ball[0] * side, LENGTH / 2 * side)


# ------------------------------------------------------------ decisions, no phone needed
CALM_BACK = 0.3      # at the back the AI plays 54 % of its passes forward, we played 93 % at the same moments; with this 69 %


def attack(ball, mine, theirs, side, can_shoot, may_kick=True, still=0.0, heading=None, facing=None, rise=0.0, can_clear=False, counter=False, book=None, held=0.0):
    """-> (action, direction, seconds, reason). side: 1 = my team attacks to the right."""
    goal = (LENGTH if side > 0 else 0.0, WIDTH / 2)
    to_goal = gap(ball, goal)
    foes = list(theirs)
    pressure = min((gap(o, ball) for o in foes), default=50)
    mates = [m for m in mine if gap(m, ball) > 4]
    # Finishing as the opponents do it: near the goal they keep running at it with a defender only a few metres away
    lesson = (book or {}).get("finish") or {}
    lesson = lesson if lesson.get("shots", 0) >= 10 else {}
    shot_range = max(SHOT_RANGE, min(24, lesson.get("far", SHOT_RANGE)))
    enough = max(3.0, min(5.5, lesson.get("room", 4.4)))         # metres of room that are enough to run on
    final = to_goal < 43
    # They pass on after 0.7 s; whoever keeps the ball long loses it. After twice that time any reasonable pass will do
    patience = max(1.8, min(2.5, 2 * ((book or {}).get("style") or {}).get("seconds_on_ball", 0.7)))
    tactic = (book or {}).get("tactic") or {}     # WHAT to do, chosen by strategy.py for this opponent; HOW stays here
    patience -= 0.5 * tactic.get("hurry", 0)
    late = held > patience
    spot_x = goal[0] - 15 * side
    target = (spot_x, WIDTH / 2 + max(-8, min(8, 0.4 * (ball[1] - WIDTH / 2)))) if final and (spot_x - ball[0]) * side > 1 else goal
    open_way = min((gap(o, ball) for o in foes if off(unit(ball, goal), unit(ball, o)) < 40), default=30)
    if may_kick and can_shoot and to_goal < max(30, shot_range + 6):
        keeper = min(theirs, key=lambda o: gap(o, goal), default=goal)
        corners = [(goal[0], WIDTH / 2 - 2.9), (goal[0], WIDTH / 2 + 2.9)]
        block = [o for o in foes if o is not keeper]
        aim = max(corners, key=lambda c: min(lane(ball, c, block), 4) + 0.5 * abs(c[1] - keeper[1]))
        free = lane(ball, aim, block)
        angle = abs(math.atan2(ball[1] - WIDTH / 2, abs(goal[0] - ball[0])))
        way = unit(ball, goal)
        front = [o for o in block if (o[0] - ball[0]) * way[0] + (o[1] - ball[1]) * way[1] > 0.5]
        if to_goal > 13 and angle < 1.0 and gap(ball, keeper) > (11 if to_goal < 20 else 7) and lane(ball, goal, front) > 4 and pressure > 1.3:
            return "sprint", way, 0, f"alone with the goalkeeper, {to_goal:.0f} m"
        if angle < 1.15 and (to_goal < 13 or (to_goal < shot_range and (free > 0.8 or pressure < 3))
                             or (to_goal < max(30, shot_range + 4) and free > 2 and pressure > 2.5 and angle < 0.8 and off(facing, way) < 60 and open_way < 7)):      # five matches without a shot: an open way from 30 m is a chance
            return "shoot", unit(ball, aim), 0.06 + 0.0055 * to_goal, f"{to_goal:.0f} m from goal, lane {free:.1f}"
    # Offside: the picture is a moment old and defenders step up, so a receiver needs room behind the line
    line = offside_line(ball, theirs, side)
    safe = (0.8 if to_goal < 38 else 1.5) + 0.5 * min(max(rise, 0.0), 6.0)      # near their goal the AI passes to men 0-1.5 m before the line, and play was never stopped (few cases: watch it)

    def onside(m):
        x = m[0] * side
        return x <= ball[0] * side - 0.5 or x <= LENGTH / 2 * side - 0.5 or x <= line - safe
    caught = [m for m in mates if not onside(m)]

    def clean(way, far):
        """The game picks the receiver by direction: no offside player may stand near that direction."""
        return not any(off(way, unit(ball, m)) < 14 and gap(ball, m) < far + 14 for m in caught)

    def worth(p):
        """How good it is to have the ball at p."""
        near = min((gap(o, p) for o in theirs), default=20)
        return -gap(p, goal) + 1.2 * min(near, 9) - 0.12 * abs(p[1] - WIDTH / 2)

    def turn(way):
        """A kick across or behind the body is weak and needs a turn first."""
        return max(0.0, off(facing, way) - 45) / 45 * (3.5 if pressure > 7 else 7 if pressure > 3 else 11)
    here, best = worth(ball), None
    home = (LENGTH - goal[0], WIDTH / 2)
    danger = max(0.0, 1 - gap(ball, home) / 45)      # 1 on my own goal line, 0 from the middle on
    middle = not final and gap(ball, home) > 38      # they come through midfield in 64 % of their attacks, we did in 19 %: too many balls back
    push = 0.3 if gap(ball, home) > 35 else 0.0      # out of my own third the ball has to go forward
    liked = as_the_ai(book, ball, mates, foes, side, heading or facing) if may_kick else None
    owner = as_owner(book, ball, side) if liked is not None else None
    calm_back = OWNER_CALM if owner else CALM_BACK
    if may_kick:
        for i, m in enumerate(mates):
            far = gap(ball, m)
            if not 6 < far < 45 or not onside(m) or not clean(unit(ball, m), far):
                continue
            # aim at his feet, or a little to the side that is free when the straight way is guarded
            to, foe = unit(ball, m), min(foes, key=lambda o: gap(o, m), default=None)
            marked = gap(foe, m) if foe else 20
            spots = [m] + [(m[0] - k * to[1], m[1] + k * to[0]) for k in (-min(1.3, far * 0.08), min(1.3, far * 0.08))]
            spot = max(spots, key=lambda s: min(pass_lane(ball, s, foes), 5) + 0.4 * min(gap(foe, s) if foe else 9, 6) + (1.5 if s is m else 0))
            free = pass_lane(ball, spot, foes)
            # In their half 36 forward passes of the AI through a lane of 0-1 m: 81 % arrived and 61 % led into the box, as with a wide lane; 24 passes back: none did
            bold = liked is not None and to_goal < 48 and (m[0] - ball[0]) * side > 4
            if free < (0.0 if bold else 1.0 if liked is not None else 1.3 if late else 2.0) + 1.6 * danger:      # the AI's passes with 1-2 m of lane: 87 % of 55 arrived, below 1 m 78 % of 85
                continue                     # a ball lost near my own goal is a chance for them
            if final and pressure > 2 and off(facing, to) > 100:      # at their goal with room: do not turn round to give it back
                continue
            if danger > 0 and pressure < 6 and off(facing, to) > 100:      # turning round in front of my goal with a man on him
                continue
            if marked < (1.6 if late or liked is not None else 3.2 if pressure > 5 else 2.2) + danger:      # with time on the ball, wait for a man who is really free     # a defender stands on him
                continue
            # How sure is it to arrive? An open way and an open man count, how near he is does not
            sure = 0.6 * min(free, 6) / 6 + 0.4 * min(marked, 8) / 8
            if liked is None and sure < (0.6 if pressure < 3 or pressure > 6 else 0.45) and (pressure > 4 or pressure < 3) and not late:      # 37 % of the passes under a man's feet were lost
                continue
            ahead = (m[0] - ball[0]) * side
            back = (OWNER_BACK if owner and gap(m, home) > 25 else 0.5) * max(0.0, -ahead) * (gap(m, home) < 45)       # going back into my own half ends in front of my goal
            v = 14 * sure + (0.6 if middle else 0.5 if counter else 0.3) * max(-15, min(25, ahead)) - back - (0.4 * max(0.0, -ahead) if middle and pressure > 3 else 0) - (6 if gap(m, home) < 20 else 0) - turn(unit(ball, m)) - 8 * danger * (gap(m, home) < 16)
            if liked is not None:            # the man the AI would take; my own fear for my goal stays
                v = 8 + 2.5 * float(liked[i]) - (calm_back * max(0.0, ahead) if gap(ball, home) < 38 else 0) - back - (3 if to_goal < 48 and ahead < -4 else 0) - 8 * danger * (gap(m, home) < 16) - (6 if gap(m, home) < 20 else 0)
            if tactic:                       # a leaning, never stronger than the difference between a good and a bad pass
                v += max(-3.0, min(3.0, 2 * tactic.get("wide", 0) * (abs(m[1] - WIDTH / 2) / 14 - 1) + 1.5 * tactic.get("long", 0) * (far - 16) / 8 + 0.08 * tactic.get("hurry", 0) * (m[0] - ball[0]) * side))
            v += bonus(book, ball, spot, theirs, side)      # proven techniques only, at most 1.5
            gain = to_goal - gap(spot, goal)
            if final and gain > 2 and gap(spot, goal) < shot_range and marked > 3:
                v += 4                       # he can shoot at once
            chance = arrives(book, ball, spot, foes, side, facing)
            if chance is not None:
                v += 8 * (chance - 0.85)
            if best is None or v > best[0]:
                best = (v, "pass", unit(ball, spot), 0.13 + far * 0.0008, f"pass {far:.0f} m, sure {sure:.2f}, lane {free:.1f}, onside {line - m[0] * side:.1f}" + ("" if spot is m else ", free side"), gain)
            # a high defence leaves the field behind it empty: play the ball there for a man who starts near their line
            behind = max(0.0, LENGTH - line * side if side > 0 else -line) if theirs else 0.0     # metres between their line and their goal
            high = behind > 28 and line - m[0] * side < 14
            reach = 15 if high else 11
            runs = [(m[0] + reach * side, min(WIDTH - 4, max(4, m[1] + k))) for k in ((WIDTH / 2 - m[1]) * 0.15, 0, 5, -5)]
            run = max(runs, key=lambda q: min(pass_lane(ball, q, foes), 5) + 0.3 * min((gap(o, q) for o in theirs), default=20))
            if 3 < run[0] < LENGTH - 3 and far < 34 and (m[0] - ball[0]) * side > 2:
                room, open_ = pass_lane(ball, run, foes), min((gap(o, run) for o in theirs), default=20)
                ahead_of = min((gap(o, run) for o in theirs if (o[0] - run[0]) * side > -2), default=20)      # who is already there, not who must turn round
                free_run = open_ > gap(m, run) * 0.95 or high and ahead_of > gap(m, run) * 0.9 and open_ > gap(m, run) * 0.6
                # from my own half such balls were lost in 7 of 15, passes in 14 %; the AI plays short there.
                # Only over a line that stands high, and never from my own third
                if (to_goal < 52 or high and gap(ball, home) > 40) and room > 2 and danger < (0.6 if high else 0.4) and free_run and clean(unit(ball, run), far + 11):
                    v = 14 * (0.6 * min(room, 6) / 6 + 0.4 * min(open_ - 0.95 * gap(m, run), 6) / 6) + (0.6 if middle else 0.3) * min(25, (run[0] - ball[0]) * side) + (4 if high else 1) + (3 if counter else 0) - turn(unit(ball, run))
                    if best is None or v > best[0]:
                        best = (v, "through", unit(ball, run), 0.07 + far * 0.004, f"ball into space, lane {room:.1f}, onside {line - m[0] * side:.1f}", to_goal - gap(run, goal))
    if may_kick and 25 < to_goal < 57 and len(foes) > 6:
        deep = behind_them(ball, [m for m in mates if onside(m)], foes, side)
        if deep and clean(unit(ball, deep[0]), gap(ball, deep[0]) - 10) and off(facing, unit(ball, deep[0])) < 100:
            spot, m = deep
            best = (30, "through", unit(ball, spot), 0.07 + gap(ball, m) * 0.004, f"behind their defence, {gap(ball, spot):.0f} m, his run {gap(m, spot):.0f} m", to_goal - gap(spot, goal))
    slow = not best or off(facing, best[2]) > 70                                  # he would first have to turn round
    # No hoofing: with nobody within 4 m a clearance was lost in 56 % of 18, a pass in 6 % of 65. Out with it only with a man on him
    # and no pass to play, or right in front of the goal when he would have to turn first
    if may_kick and can_clear and pressure < 4.5 and (gap(ball, home) < 26 and not best or gap(ball, home) < 17 and slow):
        wing = -1 if ball[1] < WIDTH / 2 else 1
        # the way he already looks: turning 112 degrees first cost a goal on matchday 4. Never across my own goal
        ways = [unit((0, 0), w) for w in ((side, 0.6 * wing), (side, 0.0), (0.25 * side, wing))]      # the third way led to the middle: Bilbao's corner
        away = min(ways, key=lambda w: off(facing, w) + (40 if lane(ball, (ball[0] + 8 * w[0], ball[1] + 8 * w[1]), foes) < 1 else 0))
        return "clear", away, 0.3, f"danger, {gap(ball, home):.0f} m from my goal"
    # The owner's way: up to 66 m the ball goes on at once. 87 passes held under 0.4 s: 93 % arrived; held 1-2 s: 70 % of 53. We held it 1.0-1.1 s.
    # In 29 of 133 such moments my wing run came first, the owner passed: the run down the wing begins past the halfway line.
    # Also the ball back: the owner plays 21 % back in midfield, to start again on the other side
    if may_kick and owner and best and best[1] in ("pass", "through") and (LENGTH - abs(goal[0] - ball[0]) < 53 or abs(ball[1] - WIDTH / 2) < 18):
        return best[1:4] + ("as the owner: " + best[4],)
    run = wing_run(ball, mates, foes, side, facing, onside, clean) if may_kick and still < 1.5 and not tactic.get("no_wing") else None
    if run:
        return run
    # Near my own goal the ball goes to a free man at once: after 19 early passes the opponents had it there again once,
    # after 128 runs with the ball in 26 %. The first goal on 30 December, 13:17, began with such a run
    # The same up to 50 m: the AI plays it on after 0.6-1.1 s there, we after 1.1-1.4 s, and against Getafe 8 of our 12 lost build-ups
    # ended with a man who still had the ball (AI 9 of 35). Not a ball back: that is no build-up
    if may_kick and best and best[1] == "pass" and (gap(ball, home) < 30 or gap(ball, home) < 50 and best[5] > -2):
        return best[1:5]
    # With 8 m of open way to the goal the opponents gain 6.3 m in 1.5 s and are in the box within 5 s in 52 % of 215 cases, the AI in 33 %, we in 3 %:
    # we stopped and turned round for a pass. Now he goes, unless a pass brings the ball much nearer; and with room nobody plays it back
    going = bool(heading) and off(heading, unit(ball, goal)) < 45      # already on his way: a man at 6 m is no reason to stop
    if (final and open_way > (5 if going else 8) or to_goal < 50 and open_way > 16) and pressure > 2 and to_goal > 13 and still < 1.5 and (not best or best[5] < 6):
        return "sprint", unit(ball, target), 0, f"open way to the goal, {to_goal:.0f} m, nobody for {open_way:.0f} m"
    # Free at 55-70 m the AI goes 3.0 m with the ball and plays 13 % back; we went 1.3 m and played 34 % back
    if best and pressure > 4.5 and still < 1.5 and (final and best[5] < 0 or to_goal < 50 and best[5] < -4 and held < 1.6):
        best = None
    # nobody is free and an opponent is near: keep the ball, move to where there is room, win time for the others
    shield = may_kick and pressure < 4.5 and not best and to_goal > 13
    ways = []
    for k in range(16):
        a = k * math.pi / 8
        w = (math.cos(a), math.sin(a))
        p = (ball[0] + 7 * w[0], ball[1] + 7 * w[1])
        if not (1.5 < p[0] < LENGTH - 1.5 and 2 < p[1] < WIDTH - 2):
            continue
        room = min((gap(o, (ball[0] + s * w[0], ball[1] + s * w[1])) for o in foes for s in (2, 4, 7)), default=20)
        if final:
            v = (gap(ball, target) - gap(p, target)) * (0.8 if shield else 1.5) + 2.2 * min(room, enough)
        elif middle and not shield:
            v = 1.3 * (to_goal - gap(p, goal)) + 2.1 * min(room, 6.5)
        else:
            v = (to_goal - gap(p, goal)) * (0.35 if shield else 1.2 if push else 0.9) + (2.6 if shield else 2.0) * min(room, 7)
        if heading:
            v += 1.5 * (w[0] * heading[0] + w[1] * heading[1])
        ways.append((v, w, room))
    v, way, room = max(ways, default=(0, (side, 0), 0))
    # a sure pass comes before any dribble; only with a free field ahead he runs on
    closer = gap(ball, target) - gap((ball[0] + 7 * way[0], ball[1] + 7 * way[1]), target)
    if (final or middle and pressure > 8 and held < 0.6) and best and best[5] < 3 and room > (enough if final else 6) and closer > 3 and still < 1.5 and (not late or room > 7):
        return ("sprint" if room > 5.5 and (final or counter) else "dribble"), way, 0, f"{'at the goal' if final else 'forward through midfield'}, {to_goal:.0f} m, room {room:.1f}"
    if best and (late or still > 1.5 or pressure < 7 or best[0] > (9 if room > 6 and way[0] * side > 0.5 else 5)):
        return best[1:5]
    ready = [m for m in mates if onside(m) and clean(unit(ball, m), gap(ball, m))]
    if may_kick and still > 2.5 and ready:
        m = max(ready, key=lambda q: min(pass_lane(ball, q, foes), 6) - 0.1 * abs(gap(q, ball) - 14))
        return "pass", unit(ball, m), 0.10, "nothing moves: restart of play"
    if shield:
        return "shield", way, 0, f"no free pass, room {room:.1f}"
    fast = room > 7 and pressure > 4 and way[0] * side > 0.3 and (final or counter)      # otherwise calm: keep the ball at walking pace and look for the pass
    return ("sprint" if fast else "dribble"), way, 0, f"room {room:.1f}"


def defend(me, ball, ball_speed, mine, side, may_switch=True, theirs=(), style="contain", can_tackle=True, counter=False, keep=None, leave=False):
    """-> (action, direction, reason): press or switch. leave: the game itself plays the last two defenders, I take a midfielder."""
    goal = (0.0 if side > 0 else LENGTH, WIDTH / 2)
    ahead = (ball[0] + 0.5 * ball_speed[0], ball[1] + 0.5 * ball_speed[1])
    post = 1 if ball[1] > WIDTH / 2 else -1
    if abs(ball[0] - goal[0]) < 4 and abs(ball[1] - WIDTH / 2) > 29 and math.hypot(*ball_speed) < 1.5 and gap(me, ball) > 7:
        # their corner: matchday 4, he ran 30 m to the flag and left the box open for the header. Stay at the near post
        stand = (goal[0] + side * 6.0, WIDTH / 2 + post * 5.0)
        return "hold", unit(me, stand) if gap(me, stand) > 1 else (0.0, 0.0), f"their corner, near post, {gap(me, stand):.0f} m to go"
    if math.hypot(*ball_speed) > 8:                  # a pass is rolling: go to the player who will get it
        way = unit((0, 0), ball_speed)
        there = []
        for o in theirs:
            along = (o[0] - ball[0]) * way[0] + (o[1] - ball[1]) * way[1]
            off = abs((o[0] - ball[0]) * way[1] - (o[1] - ball[1]) * way[0])
            if along > 3 and off < 2 + along * 0.25:
                there.append((along + 3 * off, o))
        if there:
            ahead = min(there)[1]
    back = unit(ahead, goal)
    d = gap(me, ball)
    behind = (me[0] - ball[0]) * back[0] > -1        # already between the ball and my goal
    drop = min(d * (0.15 if behind else 0.35), 2 if behind else 5)
    block = (ahead[0] + back[0] * drop, ahead[1] + back[1] * drop)
    near_home = gap(ball, goal) < 35                 # here the game often hands me a man 8-10 m away: take the nearer one at once
    if may_switch and mine and d > (4 if near_home else 5) and gap(me, ahead) > (4 if near_home else 5):
        field = [m for m in mine if gap(m, goal) > 9 or gap(ball, goal) < 9]
        if gap(ball, goal) > 35 and len(field) > 4:      # learned from the opponents: the last two stay home, a midfielder goes
            field = sorted(field, key=lambda m: gap(m, goal))[2:]
        deep = min(9.0, 0.4 * d)                     # the man who can cut off the way to goal, not the one behind the runner
        cross = (ahead[0] + back[0] * deep, ahead[1] + back[1] * deep)
        other = min(field, key=lambda m: gap(m, cross), default=me)
        if gap(other, cross) + (2.5 if near_home else 4) < gap(me, cross):
            return "switch", unit(me, other), f"a teammate is closer, at {other[0]:.0f},{other[1]:.0f}"
    rival = min((gap(o, ball) for o in theirs), default=0)
    home_way = unit(ball, goal)
    coming = ball_speed[0] * home_way[0] + ball_speed[1] * home_way[1]      # a ball that keeps coming at my goal has a man under its mark
    near_goal = gap(ball, goal) < 40
    if len(theirs) >= 11 and rival > 2.5 and (d < 3 and coming < 2.5 if near_goal else d < rival + 4 and coming < 5):      # nobody has it: be there first
        run = (ball[0] + 0.25 * ball_speed[0], ball[1] + 0.25 * ball_speed[1])
        return "press", unit(me, run), f"loose ball, {d:.0f} m"
    cover = [m for m in mine if gap(m, goal) < gap(ball, goal) - 1 and gap(m, ball) < 14]
    if style == "hunt" and d < 9:             # straight at the man with the ball, a little ahead of him
        return "press", unit(me, (ball[0] + 0.2 * ball_speed[0] + 0.6 * back[0], ball[1] + 0.2 * ball_speed[1] + 0.6 * back[1])), f"{d:.0f} m, hunting"
    to_goal = unit(ball, goal)
    # a beaten man in front of the goal is a goal: like their defenders, dive in there only with two men behind me
    # the Tackle button is a sliding tackle: in my own box it gave a penalty and a yellow card on 2026-12-30
    box = abs(ball[0] - goal[0]) < 18.5 and abs(ball[1] - WIDTH / 2) < 22
    risky = 18 < gap(ball, goal) < 42 and len(cover) < 2 and math.hypot(*ball_speed) > 2
    deeper = sum(9 < gap(m, goal) < gap(me, goal) for m in mine)
    if style == "contain" and len(mine) > 4 and deeper < 2 and gap(ball, goal) > 35 and d > 6:
        others = [m for m in sorted((m for m in mine if gap(m, goal) > 9), key=lambda m: gap(m, goal))[1:] if gap(m, ball) < 24]
        if leave and may_switch and others:
            other = min(others, key=lambda m: gap(m, ball) + (4 if gap(m, goal) > gap(ball, goal) else 0))
            return "switch", unit(me, other), f"{d:.0f} m, the last line is left to the game, at {other[0]:.0f},{other[1]:.0f}"
        # I am one of the last two: keep my place between the ball and the goal, as their defenders do
        n = min(9.0, 0.25 * gap(ball, goal))
        stand = (ball[0] + 0.4 * ball_speed[0] + to_goal[0] * n, ball[1] + 0.4 * ball_speed[1] + to_goal[1] * n)
        return "hold", unit(me, stand) if gap(me, stand) > 1 else (0.0, 0.0), f"{d:.0f} m, last line keeps its place, {gap(me, stand):.0f} m to go"
    front = (me[0] - ball[0]) * to_goal[0] + (me[1] - ball[1]) * to_goal[1]      # metres I am on the goal side of the ball
    if front < 0 and d > 2 and may_switch and mine and gap(ball, goal) < 65:
        # beaten: chasing him from behind failed in nearly every goal. The button gives the man nearest to the ball: take him if he is in front of the runner
        ready = [m for m in mine if 9 < gap(m, goal) < gap(ball, goal) - 1.5 and gap(m, ball) < 16]
        if ready:                                     # the one who stands best in his way, not the one who is only near
            way_in = (ball[0] + 0.4 * ball_speed[0] + 5 * to_goal[0], ball[1] + 0.4 * ball_speed[1] + 5 * to_goal[1])
            first = min(ready, key=lambda m: gap(m, way_in))
            return "switch", unit(me, first), f"{d:.0f} m, beaten: the man in front of him takes over, at {first[0]:.0f},{first[1]:.0f}"
    if style == "contain" and front < 0 and gap(ball, goal) > 6:
        # beaten: running at his back never catches him, run to the point where he will have to pass me
        lead = min(1.2, 0.35 + d / 10)
        deep = min(3 + 0.35 * d, 0.6 * gap(ball, goal))
        cut = (ball[0] + lead * ball_speed[0] + deep * to_goal[0], ball[1] + lead * ball_speed[1] + deep * to_goal[1])
        return "press", unit(me, cut), f"{d:.0f} m, beaten: back between ball and goal"
    if style == "contain" and front > 1 and 2 < d < 10 and coming > 1.5 and 16 < gap(ball, goal) < 45 and math.hypot(*ball_speed) < 9:
        # 28 goals against us: six seconds before, my man was on the goal side in 82 %, three seconds later in 46 %. He ran at him and was passed.
        # The game's AI delays him, going back slowly: beaten in 11 % instead of 24 %. In 377 such moments the way to goal was open 2.5 s later
        # in 33 % when the man gave way at 0-2 m/s, 48 % when he ran at him. Dash only when he is about to be passed
        lead, n = 0.4, 2.0 + 0.15 * d
        stand = (ball[0] + lead * ball_speed[0] + n * to_goal[0], ball[1] + lead * ball_speed[1] + n * to_goal[1])
        return "press" if coming > 4.5 and front < 3 else "contain", unit(me, stand) if gap(me, stand) > 0.7 else to_goal, f"{d:.0f} m, going back with him"
    if keep and d > 3.5 and gap(ball, goal) > 42:
        # learned from them: far from the goal do not run at the ball, close the way forward and let them come
        n = max(4.0, min(8.0, keep))
        stand = (ball[0] + 0.4 * ball_speed[0] + to_goal[0] * n, ball[1] + 0.4 * ball_speed[1] + to_goal[1] * n)
        return "hold", unit(me, stand) if gap(me, stand) > 1 else (0.0, 0.0), f"{d:.0f} m, closing the way as they do, {gap(me, stand):.0f} m to go"
    # a tackle is the only thing that drove him back (-1.9 m, 13 times); running along gives him 7-8 m
    if style == "contain" and d <= 2.0 and front > 0.3 and can_tackle and cover and not risky and not box:
        return "tackle", unit(me, ball), f"{d:.1f} m, {len(cover)} behind me"
    if style == "contain" and front > 0.3 and d < 3.5 and len(cover) >= (2 if counter or risky else 1) and can_tackle:      # somebody is behind me: go and take it off him
        return "press", unit(me, (ball[0] + 0.15 * ball_speed[0], ball[1] + 0.15 * ball_speed[1])), f"{d:.1f} m, winning the ball"
    if style == "contain" and box and front > 0 and d <= 2.2:      # take it off him on my feet
        return "press", unit(me, ball), f"{d:.1f} m, winning the ball in the box, no slide"
    if style == "contain" and 0 < front and d <= 1.4 and can_tackle and gap(ball, goal) < 20 and not box:      # the last chance before a shot
        return "tackle", unit(me, ball), f"{d:.1f} m, last chance"
    if style == "contain" and front >= 0 and d < 6 and math.hypot(*ball_speed) < 9 and (len(cover) < 2 or gap(ball, goal) < 40 or d <= 1.6):
        # 1 040 seconds of defending: within 2 m he gains 2-5 m and we win 25-41 %, from 2 m on he gains 6-10 m. So stand tight
        far = 1.0
        stand = (ball[0] + 0.25 * ball_speed[0] + to_goal[0] * far, ball[1] + 0.25 * ball_speed[1] + to_goal[1] * far)
        if gap(ball, goal) < 25 and d > 2.2:      # their 46 shots came with my nearest man 4 m away: no room, get to him
            near = (ball[0] + 0.25 * ball_speed[0] + to_goal[0], ball[1] + 0.25 * ball_speed[1] + to_goal[1])
            return "press", unit(me, near), f"{d:.0f} m, closing the shooter down"
        if coming > 4 and d < 3.5 and gap(ball, goal) > 14:      # he runs: jockeying is too slow, run back in front of him
            return "press", unit(me, stand), f"{d:.0f} m, running back in front of him"
        return "contain", unit(me, stand), f"{d:.0f} m, between ball and goal"
    return "press", unit(me, block if d > 3 else ahead), f"{d:.0f} m from the ball"


def defend_view(me, ball, ball_speed, mine, theirs, side):
    """What the man sees while defending, measured along the way from the ball to my goal -> (numbers, that way, the way across)."""
    goal = (0.0 if side > 0 else LENGTH, WIDTH / 2)
    g = gap(ball, goal) or 1.0
    u = unit(ball, goal)
    w = (-u[1] * side, u[0] * side)

    def rel(p):
        return ((p[0] - ball[0]) * u[0] + (p[1] - ball[1]) * u[1], (p[0] - ball[0]) * w[0] + (p[1] - ball[1]) * w[1])

    (x, y), d = rel(me), gap(me, ball)
    c = rel(min(mine, key=lambda m: gap(m, ball)))
    vx, vy = ball_speed[0] * u[0] + ball_speed[1] * u[1], ball_speed[0] * w[0] + ball_speed[1] * w[1]
    foe = min(gap(o, ball) for o in theirs)
    t = min((rel(o) for o in theirs if gap(o, ball) > 3 and rel(o)[0] > -5), key=lambda p: math.hypot(*p), default=(0, 20))
    cover = sum(rel(m)[0] > 1 and gap(m, ball) < 14 for m in mine)
    close = 1.0 if d < 4 else 0.0
    return [1.0, x / 10, y / 10, x * d / 100, y * d / 100, vx / 5, vy / 5, g / 50, x * g / 500, y * g / 500, c[0] / 10, c[1] / 10, min(foe, 10) / 5,
            t[0] / 20, t[1] / 20, cover / 3, close, close * x / 4, close * y / 4], u, w


def defend_like_ai(me, ball, ball_speed, mine, theirs, side, lesson):
    """Where the game's AI would run with this man -> (direction, run or walk), or None. Learned by defend_lesson.py from its own matches:
    on matches left out its way was missed by 27 degrees, by my rules 40. It heads for its own goal in 58 % of the moments, my rules in 26 %."""
    # Not in shooting distance: there the AI goes from 5.5 to 2.9 m in a second, this lesson only to 3.8, and the ball came on my goal
    # in 68 % of 25 moments (my rules 48 %, the AI 44 %). Three goals on 30 December
    if not lesson or len(mine) < 5 or len(theirs) < 6 or not gap(me, ball) < 10 or not 27 < gap(ball, (0.0 if side > 0 else LENGTH, WIDTH / 2)) < 75:
        return None
    f, u, w = defend_view(me, ball, ball_speed, mine, theirs, side)
    if len(lesson["along"]) != len(f):
        return None
    a, b = (sum(p * q for p, q in zip(lesson[k], f)) for k in ("along", "across"))
    way = (a * u[0] + b * w[0], a * u[1] + b * w[1])
    n = math.hypot(*way)
    # only the direction is proven; the learned pace is too slow when he comes fast, so his own pace decides: run when he runs or is past me
    coming, front = f[5] * 5, f[1] * 10
    # at 5-10 m the AI gives way at 0.9 m/s only; running there we gave way at 2.2 and left him the room
    run = coming > 4 and gap(me, ball) < 5 or front < 0.5
    return ((way[0] / n, way[1] / n) if n > 0.5 or run and n > 0 else (0.0, 0.0)), run


def close_in(me, ball, ball_speed, mine, side, since):
    """He has walked beside the man with the ball for a while: now take it off him -> direction or None.
    Duels that went on: at 2-4 m the ball was won in 8 % of 50 (the AI 11 % of 18), under 2 m in 42 % of 24. Only with somebody behind me."""
    goal = (0.0 if side > 0 else LENGTH, WIDTH / 2)
    d, u = gap(me, ball), unit(ball, goal)
    front = (me[0] - ball[0]) * u[0] + (me[1] - ball[1]) * u[1]
    if since < 0.7 or not 1.0 < d < 4 or front < 0.3 or ball_speed[0] * u[0] + ball_speed[1] * u[1] > 4:
        return None
    if not any(gap(m, goal) < gap(ball, goal) - 1 and gap(m, ball) < 14 for m in mine):
        return None
    return unit(me, (ball[0] + 0.25 * ball_speed[0] + 0.4 * u[0], ball[1] + 0.25 * ball_speed[1] + 0.4 * u[1]))


def as_clone(clone, book, ball, speed, mine, theirs, side, can_shoot, facing=None, heading=None, rise=0.0, held=0.0):
    """What the game's AI did in the moments most like this one (clone.py) -> (action, direction, seconds, reason) or None."""
    mates = [m for m in mine if gap(m, ball) > 4]
    said = clone.attack(ball, speed, mates, theirs, side, held) if mates and len(theirs) > 5 else None
    if not said:
        return None
    act, way, pace = said
    goal = (LENGTH if side > 0 else 0.0, WIDTH / 2)
    if act == "shoot" and can_shoot:
        keeper = min(theirs, key=lambda o: gap(o, goal))
        aim = max(((goal[0], goal[1] - 2.9), (goal[0], goal[1] + 2.9)), key=lambda c: min(lane(ball, c, [o for o in theirs if o is not keeper]), 4) + 0.5 * abs(c[1] - keeper[1]))
        return "shoot", unit(ball, aim), 0.06 + 0.0055 * gap(ball, goal), f"[clone] {gap(ball, goal):.0f} m from goal"
    if act in ("pass", "through", "shoot"):
        line, safe = offside_line(ball, theirs, side), 0.8 + 0.5 * min(max(rise, 0.0), 6.0)
        open_ = [m for m in mates if m[0] * side <= max(ball[0] * side - 0.5, LENGTH / 2 * side - 0.5, line - safe)]
        deep = behind_them(ball, open_, theirs, side) if act == "through" else None
        if deep:
            return "through", unit(ball, deep[0]), 0.07 + gap(ball, deep[1]) * 0.004, f"[clone] behind their defence, {gap(ball, deep[0]):.0f} m"
        open_ = [m for m in open_ if 5 < gap(ball, m) < 45]
        liked = as_the_ai(book, ball, open_, theirs, side, heading or facing)
        if liked is not None:
            m = open_[int(np.argmax(liked))]
            return "pass", unit(ball, m), 0.13 + gap(ball, m) * 0.0008, f"[clone] pass {gap(ball, m):.0f} m, {(m[0] - ball[0]) * side:+.0f} m forward"
        return None
    return ("sprint" if pace > 5.5 else "dribble"), way, 0, f"[clone] runs {pace:.1f} m/s"


def running_shot(me, ball, theirs, side, can_shoot):
    """Through on goal with the ball a few metres ahead of him: shoot in his stride. -> (direction, seconds, reason) or None.
    On 2026-12-30 he ran 20 m alone after such a ball and the goalkeeper took it."""
    goal = (LENGTH if side > 0 else 0.0, WIDTH / 2)
    far, d = gap(ball, goal), gap(me, ball)
    if not can_shoot or d > 6 or not 5 < far < 23 or abs(ball[1] - goal[1]) > 16:
        return None
    keeper = min(theirs, key=lambda o: gap(o, goal), default=goal)
    rest = [o for o in theirs if o is not keeper]
    if min((gap(o, ball) for o in rest), default=50) < d + 0.5 or gap(me, goal) < far:
        return None
    # With nobody in front of him 15-25 m from the goal the AI brings the ball to 12 m (43 times), we to 17 m (12 times): time enough, so go nearer
    if far > 14 and min((min(gap(o, ball) - d, gap(o, me) - 5) for o in rest), default=50) > 3 and gap(keeper, ball) > d + 5:      # nobody at his heels either
        return None
    aim = max(((goal[0], goal[1] - 2.9), (goal[0], goal[1] + 2.9)), key=lambda c: min(lane(ball, c, rest), 4) + 0.5 * abs(c[1] - keeper[1]))
    return unit(ball, aim), 0.06 + 0.0055 * far, f"in his stride, {far:.0f} m from goal, ball {d:.1f} m ahead"


def keeper_penalty(frame):
    """A penalty against me: None, "wait", or "now" when the taker is at the ball. Pictures are 1280 wide."""
    white = (frame.min(axis=2) > 165)
    posts = [white[175:285, a:b].mean(axis=0).max() for a, b in ((402, 445), (836, 879))]
    bar = white[145:172, 460:820].mean(axis=1).max()
    if min(posts) < 0.8 or bar < 0.7:
        return None
    b, g, r = (frame[172:206, 622:660, k].astype(int) for k in range(3))
    if ((b > 180) & (g > 180) & (r < 90)).sum() < 25:            # my mark is not on the goalkeeper: it is my penalty
        return None
    f = frame[335:455, 565:715].astype(int)
    grass = (f[..., 1] > f[..., 2] + 12) & (f[..., 1] > f[..., 0] + 20)
    grass[:, 50:100] = True                                      # the ball itself
    return "now" if (~grass).mean() > 0.04 else "wait"


def fingerprint():
    eyes = Path(__file__).with_name("perception") / "radar.py"
    return hashlib.sha256(Path(__file__).read_bytes() + eyes.read_bytes()).hexdigest()


# ------------------------------------------------------------ the player
class AutoPlay:
    def __init__(self, link, guard, log=print, debug=None):
        self.link, self.guard, self.log, self.debug = link, guard, log, debug
        self.touch = TouchController(link, guard)
        self.radar = Radar()
        self.screens = {f.stem: cv2.imread(str(f)) for f in SCREENS.glob("*.png")} if SCREENS.exists() else {}
        self.side, self.votes = 1, 0
        self.held = None                    # button under the second finger
        self.count, self.time_in = Counter(), Counter()
        self.balls = deque(maxlen=12)       # (time, x, y)
        self.steps = deque(maxlen=20)       # my player: (time, x, y)
        self.facing = None                  # where his body points: the way he last ran
        self.control_since = self.turn_since = None
        self.kick_at = self.switch_at = self.saved_at = self.tapped_at = 0.0
        self.none_since = None
        self.heading = None
        self.samples = []
        self.stopped = False
        self.last_text = ""
        self.finished = False

    # -------------------------------------------- fingers
    def hold(self, name):
        if self.held == name:
            return
        self.let_go()
        if name:
            self.guard()
            x, y = SPOTS[name]
            self.link.touch(DOWN, BUTTON, x, y)
            self.held = name

    def let_go(self):
        if self.held:
            x, y = SPOTS[self.held]
            self.link.touch(UP, BUTTON, x, y)
            self.held = None

    def steer(self, way):
        self.touch.move_stick(STICK, TRAVEL, *way)

    def kick(self, name, way, seconds):
        name = "shoot" if name == "clear" else name          # the same button
        self.let_go()
        self.steer(way)
        time.sleep(0.05)
        self.touch.press(SPOTS[name], min(seconds, 0.45))

    def release(self):
        try:
            self.let_go()
            self.touch.release_all()
        except PhoneError:
            self.held = None                # the link is closed, so no finger is down

    # -------------------------------------------- screens
    def find(self, frame, name, least=0.9):
        """Centre of a known button picture, as fractions of the screen."""
        t = self.screens.get(name)
        if t is None:
            return None
        frame = as_first_phone(frame)
        r = cv2.matchTemplate(frame, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, (x, y) = cv2.minMaxLoc(r)
        h, w = frame.shape[:2]
        return ((x + t.shape[1] / 2) / w, (y + t.shape[0] / 2) / h) if v >= least else None

    def fresh(self, wait=0.5):
        f = self.link.wait_frame(self.link.frame_id, wait)
        return normal(self.link.frame if f is None else f)

    def prove_offline(self):
        """Open the pause menu and look for Restart. Matches against people do not have it."""
        for i in range(20):
            f = self.fresh()
            p = self.find(f, "quit_cancel") or self.find(f, "go_next")
            if p:                                           # a question about quitting, or half-time
                self.touch.press(p, 0.08)
                time.sleep(2)
                continue
            if self.find(f, "pause_restart"):
                p = self.find(f, "pause_back")
                if p:
                    self.touch.press(p, 0.08)
                    time.sleep(1.2)
                    self.log("Offline match confirmed: the pause menu has Restart")
                    return
            if self.radar.read_words(f):                    # only during play: elsewhere this key offers to quit the game
                self.guard()
                self.link.adb.shell("input keyevent 4")     # Android's back key pauses the match
                self.log("Pausing to look for Restart")
            elif self.debug:
                cv2.imwrite(str(Path(self.debug) / f"prove_{i:02}.jpg"), f)
            time.sleep(1.5)
        raise PhoneError("I could not confirm that this is an offline match. Open a match against the computer, pause it and start again.")

    # -------------------------------------------- the loop
    def run(self, seconds=0):
        started, before, fid = time.time(), time.time(), 0
        while time.time() - self.guard.checked > 2:
            time.sleep(0.1)
        self.prove_offline()
        try:
            while not self.stopped and not self.finished and (not seconds or time.time() - started < seconds):
                f = self.link.wait_frame(fid, 0.3)
                now = time.time()
                if not self.link.alive:
                    raise PhoneError(f"The phone link was lost. {self.link.error or ''}")
                if not session.is_granted():
                    self.log("Stopped")
                    break
                if f is None:
                    if now - before > 2:
                        self.release()
                        f = self.link.frame              # a still screen sends no pictures
                    else:
                        continue
                fid = self.link.frame_id
                if now - self.looked_at > 1:
                    self.looked_at = now
                    self.take_new_code()
                try:
                    self.tick(normal(f), now, now - before)
                except PhoneError:
                    raise
                except Exception as exc:
                    if not self.old_class:
                        raise
                    self.__class__, self.old_class = self.old_class, None
                    self.release()
                    self.log(f"The new code failed ({exc}). Playing on with the old code")
                before = now
        finally:
            self.release()
        return self.report()

    looked_at = 0.0
    covered_since = None
    corners = 0
    lost_at = None
    won_at = 0.0
    book_now = None
    held_since = None

    @property
    def book(self):
        if self.book_now is None:
            try:
                self.book_now = json.loads(BOOK.read_text())
                style = json.loads(STYLE.read_text(encoding="utf-8"))
                self.book_now["style"] = {**style["learned"], **style.get("own", {})}      # our own additions win
            except (OSError, ValueError, KeyError):
                self.book_now = self.book_now or {}
            try:
                self.book_now["choice"] = json.loads((ROOT / "LOGS" / "choice.json").read_text())
            except (OSError, ValueError):
                pass
            try:
                self.book_now["owner"] = json.loads((ROOT / "LOGS" / "owner_choice.json").read_text())
            except (OSError, ValueError):
                pass
            try:
                self.book_now["defend"] = json.loads((ROOT / "LOGS" / "defend.json").read_text())
            except (OSError, ValueError):
                pass
            try:
                if who_plays() == "clone":
                    import clone
                    self.book_now["clone"] = importlib.reload(clone).Clone(json.loads((ROOT / "LOGS" / "clone.json").read_text()))
            except (OSError, ValueError, KeyError, ImportError, IndexError):
                pass
            try:                                 # what live.py has proven; {} as long as nothing is
                self.book_now["proven"] = json.loads((ROOT / "LOGS" / "techniques.json").read_text(encoding="utf-8"))["techniques"]
            except (OSError, ValueError, KeyError):
                pass
        return self.book_now

    @property
    def bend(self):
        """Degrees of one step of a turn. The opponents seldom turn sharply under pressure; the more they do it, the more we may."""
        return 45 + 60 * min(0.5, self.book.get("them", {}).get("sharp_pressed", 0.25))
    counter_time = 5.0                       # seconds opponents need from winning the ball to my box, learned from the last matches

    def learn_opponents(self):
        """Before a match: how fast did the last opponents break?"""
        try:
            from match_review import load
            import playbook
            from opponent_report import study
            seen = [f.stat().st_mtime for d in (TRACES, ROOT / "LOGS" / "watched") for f in d.glob("*.jsonl") if f.stat().st_size > 50_000]
            made = [f.stat().st_mtime if f.exists() else 0 for f in (BOOK, STYLE, ROOT / "LOGS" / "choice.json")]
            if min(made) < max(seen, default=1) - 900:     # half a minute of study, only when there is something new: a start must be quick
                # Beside the match, never before it: 46 s of study at the start of 30 December left the team without a player
                import subprocess
                work = "import sys; sys.path[:0] = sys.argv[1:]; import clone, playbook, style, imitate, owner_style, defend_lesson; clone.main(); playbook.main(); style.main(); imitate.main(); owner_style.main(); defend_lesson.main()"
                quiet = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen([sys.executable, "-W", "ignore", "-c", work, *[p for p in sys.path if p]], cwd=ROOT, creationflags=quiet, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.log("Studying the newest matches beside the game")
            self.book_now = None
            fast = sorted(t for f in sorted(TRACES.glob("*.jsonl"))[-3:] for t in study(load(f))["fast"])
        except Exception as exc:             # an old or broken file must not stop a match
            self.log(f"Could not study the last matches: {exc}")
            return
        if len(fast) >= 6:
            self.counter_time = max(3.0, min(8.0, fast[len(fast) // 2]))
            self.log(f"The last opponents reached my box in {fast[len(fast) // 2]:.1f} s after winning the ball")

    turns = 0
    style = "guard"
    tackle_at = 0.0
    slides = False
    kick_way = None
    dash_at = 0.0
    far_since = None
    old_class = None
    code = fingerprint()
    player = who_plays()

    def take_new_code(self):
        """Code that passed the tests goes into the running match, without a pause. So does another choice of player in the dashboard."""
        if who_plays() != self.player:
            self.player, self.book_now = who_plays(), None
            self.log(f"The {self.player} plays now")
        try:
            wanted = APPROVED.read_text().strip()
            if wanted == self.code or wanted != fingerprint():
                return
            self.code = wanted                   # one try for each version
            spec = importlib.util.spec_from_file_location("autoplay_" + wanted[:8], __file__)
            new = importlib.util.module_from_spec(spec)
            sys.modules.pop("perception.radar", None)       # the eyes are read again too
            spec.loader.exec_module(new)
            fresh = new.AutoPlay(self.link, self.guard, self.log, self.debug)
        except OSError:
            return
        except Exception as exc:
            self.log(f"New code could not be loaded: {exc}")
            return
        self.release()
        for name, value in vars(fresh).items():
            if name not in vars(self) or name == "screens":
                setattr(self, name, value)
        self.radar.__class__, self.radar.words = fresh.radar.__class__, fresh.radar.words
        self.book_now = None                 # the lessons are read again too
        self.old_class, self.__class__ = self.__class__, new.AutoPlay
        self.log("New code is playing now, the match did not stop")

    owner_leads = False                      # My League: wait for the owner in menus the bot does not know yet
    home_seen = 0

    def lit(self, frame, name):
        """find(), but not a button that lies dimmed under another window."""
        p, t = self.find(frame, name), self.screens.get(name)
        if p is None or t is None:
            return p
        frame = as_first_phone(frame)
        x, y = round(p[0] * frame.shape[1] - t.shape[1] / 2), round(p[1] * frame.shape[0] - t.shape[0] / 2)
        return p if abs(float(frame[y:y + t.shape[0], x:x + t.shape[1]].mean()) - float(t.mean())) < 25 else None

    def league_button(self, f):
        """My League, from the points notice to the kick-off: the one button of a screen I know, else None. Never a shop.
        The level is confirmed only while the tick stands at Legend. LOGS/HOLD_MENUS stops this (for exchanging points)."""
        if (ROOT / "LOGS" / "HOLD_MENUS").exists():
            return None
        for sign, button in (("league_points", "league_ok"), ("league_failed", "league_seen"), ("league_key", "league_seen"), ("league_keylegend", "league_seen"), ("league_legend", "league_confirm"), ("league_kit", "go_next"), ("league_plan", "menu_to_match")):
            if self.lit(f, sign):
                p = self.lit(f, button)
                return (button, p) if p else None
        self.home_seen = self.home_seen + 1 if self.lit(f, "league_home") else 0
        p = self.lit(f, "menu_to_match") if self.home_seen >= 4 else None        # some seconds for the owner to go elsewhere
        return ("menu_to_match", p) if p else None

    def to_next_match(self):
        """From the result to the next kick-off. Presses only the known buttons in MENUS."""
        while time.time() - self.guard.checked > 2:
            time.sleep(0.1)
        seen = time.time()
        first = True
        last, idle = None, 0
        while time.time() - seen < (1800 if self.owner_leads else 60):
            f = self.fresh()
            if self.owner_leads:                 # the owner walks through the menus: keep one picture of every screen, to learn the way
                if not session.is_granted():
                    raise PhoneError("Stopped by the owner")
                small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 30)).astype(np.int16)
                if last is None or np.abs(small - last).mean() > 8:
                    last = small
                    folder = ROOT / "LOGS" / "menus"
                    folder.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(folder / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"), f)
            if first and self.find(f, "end_full_time"):       # the statistics are complete now
                cv2.imwrite(str(UNKNOWN.parent / f"stats_{time.strftime('%Y%m%d_%H%M%S')}.jpg"), f)
            first = False
            if self.radar.read_words(f) or self.find(f, "pause_restart"):
                return
            known = self.league_button(f) if self.owner_leads else None
            if known:
                self.touch.press(known[1], 0.12)         # the game misses shorter ones here
                self.log(f"League: pressed {known[0].split('_', 1)[1].replace('_', ' ')}")
                seen = time.time()
                self.home_seen = 0
                time.sleep(3)
                continue
            # In the league menus are also shops: press only on the result screens right after a match, nowhere else
            for name in MENUS if not self.owner_leads or self.finished and idle < 4 else ():
                if self.owner_leads and name == "menu_to_match":
                    continue                         # it would lead back to the tour event
                p = self.find(f, name)
                if p and name == "menu_ok" and not self.find(f, "note_event_points"):
                    continue                         # OK only under the points notice, never on another question
                if p:
                    self.touch.press(p, 0.08)
                    self.log(f"Pressed {name.split('_', 1)[1].replace('_', ' ')}")
                    seen = time.time()
                    idle = -1
                    break
            idle += 1                            # some seconds without a known button: from here on the owner has the screen
            time.sleep(2)
        UNKNOWN.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(UNKNOWN / f"menu_{time.strftime('%H%M%S')}.jpg"), f)
        raise PhoneError("The game shows a screen I do not know. Open the next match yourself, then press START GAMEPLAY.")

    def tick(self, frame, now, elapsed):
        v = self.radar.read(frame)
        self.watch_score(frame, now)
        self.time_in[v.phase] += elapsed
        if v.phase == "none" and self.save_penalty(frame, now):
            return
        if v.phase == "none":
            self.none_since = self.none_since or now
            if now - self.none_since > 0.4:
                self.release()
                self.between(frame, now, now - self.none_since)
            return
        self.none_since = None
        if self.radar.mine_colour is None:
            self.samples.append(frame)
            if len(self.samples) >= 20:
                if self.radar.learn_teams(self.samples):
                    self.log("Learned the colours of both teams")
                self.samples = self.samples[10:]
        elif v.me and 20 < v.me[0] < LENGTH - 20:      # near a goal it may be my goalkeeper, who wears another colour
            shirt = self.radar.vote(frame)
            self.team = max(-12, min(30, self.team + shirt))
            self.agreed += shirt
            # Twelve pictures in the shade changed the teams in minute 60 on 30 December, and the bot played towards its own goal:
            # what the whole match has shown weighs more than a few pictures
            if self.team <= -12 and self.agreed <= 0:
                self.agreed = 0
                self.radar.swap()
                self.team, self.votes = 12, -self.votes
                self.side = -self.side
                self.log("Corrected which team is mine")
        if len(v.mine) > 5 and len(v.theirs) > 5:
            # each goalkeeper is the last player on his side
            left = min(x for x, _ in v.mine) < min(x for x, _ in v.theirs)
            right = max(x for x, _ in v.mine) > max(x for x, _ in v.theirs)
            if left != right:
                self.votes = max(-40, min(40, self.votes + (1 if left else -1)))
                side = 1 if self.votes > 0 else -1
                if side != self.side and abs(self.votes) > 15:
                    self.side = side
                    self.log(f"My team attacks to the {'right' if side > 0 else 'left'}")
        if self.radar.mine_colour is not None and len(v.mine) + len(v.theirs) < 8:      # the result banner covers the map after a goal: what looks like a ball is not one
            self.covered_since = self.covered_since or now
            if now - self.covered_since < 8:
                self.let_go()
                self.steer((0.0, 0.0))
                self.balls.clear()
                return
        else:
            self.covered_since = None
        if not v.ball or not v.me:
            return
        if self.balls and now - self.balls[-1][0] < 0.35 and gap(self.balls[-1][1:], v.ball) > 14:
            return                           # the ball cannot jump: a yellow shirt behind the map
        speed = (0.0, 0.0)
        if self.balls and now - self.balls[-1][0] < 0.5:
            t, x, y = self.balls[0]
            if now - t > 0.1:
                speed = ((v.ball[0] - x) / (now - t), (v.ball[1] - y) / (now - t))
                n = math.hypot(*speed)
                if n > 25:
                    speed = (speed[0] * 25 / n, speed[1] * 25 / n)
        else:
            self.balls.clear()
        self.balls.append((now, *v.ball))
        if len(self.balls) > 2:                              # one bad reading must not turn the player around
            v.ball = tuple(sorted(b[k] for b in list(self.balls)[-3:])[1] for k in (1, 2))
            if v.phase == "attack" and not v.coming:
                v.me = v.ball
        self.keep_place(v, now, math.hypot(*speed))
        self.remember_hidden(v, now)
        self.watch_body(v.me, now)
        self.speed_now = speed
        if v.phase == "attack" and not v.coming and v.apart < 2.6:
            if self.lost_at is not None:
                self.won_at = now            # just won: they are not in order yet, go forward as they do
            self.lost_at = None
        if v.phase != "attack" or v.coming:
            self.control_since = self.turn_since = self.held_since = None
        if v.coming:                        # run to meet the pass
            self.still_since = None
            meet = (v.ball[0] + 0.5 * speed[0], v.ball[1] + 0.5 * speed[1])
            rolling = cut_off(v.me, v.ball, speed)
            meet = rolling or meet
            self.steer(unit(v.me, meet))
            rival = min((gap(o, meet) for o in v.theirs), default=50)
            # always run to meet it: walking to it (tried on 2026-12-30) let opponents take passes to free men, 94 % arrived before, 70 % then
            self.hold("dash" if rolling or gap(v.me, meet) > 4 or rival < gap(v.me, meet) + 4 else None)
            self.note("receive", f"{gap(v.me, v.ball):.0f} m away", v, frame, now)
        elif v.phase == "attack":
            self._attack(v, frame, now)
        else:
            self.still_since = None
            self.heading = None
            if self.lost_at is None:         # each time the ball is lost another way of defending gets its turn
                self.lost_at = now
                self.turns += 1
                self.style = "contain"
            # The AI changes its man 21-26 times a minute, we did 32-44 times, four of ten again within a second: nobody ever got to him.
            # So a man keeps his job for a second, or two far from the ball
            action, way, why = defend(v.me, v.ball, speed, [m for m in v.mine if gap(m, v.me) > 2], self.side, now - self.switch_at > (1.0 if gap(v.me, v.ball) > (6 if gap(v.ball, (0 if self.side > 0 else LENGTH, WIDTH / 2)) < 35 else 12) else 2.0), v.theirs, self.style, now - self.tackle_at > 1.4, now - self.lost_at < self.counter_time,
                                      # tried on 2026-12-30: with one man this never won the ball (0 of 13) and goals doubled, so only on request
                                      self.book.get("style", {}).get("nearest") if self.book.get("style", {}).get("drop_back") else None,
                                      leave=self.turns % 2 == 0)        # every other attack of theirs, to compare
            why = f"[{self.style}] {why}"
            # he moves as the AI's man does. Two matches on 30 December: 2 of 11 attacks reached my box this way, 13 of 27 by my rules
            if action in ("press", "contain", "hold") and not any(k in why for k in ("loose", "corner", "winning")):
                rest = [m for m in v.mine if gap(m, v.me) > 1.5]
                same = self.book["clone"].defend(v.me, v.ball, speed, rest, v.theirs, self.side) if self.book.get("clone") and len(rest) > 4 and len(v.theirs) > 5 else None
                like = None if same else defend_like_ai(v.me, v.ball, speed, rest, v.theirs, self.side, self.book.get("defend"))
                if same:
                    way = same[0] if same[1] > 0.8 else (0.0, 0.0)
                    action, why = ("press" if same[1] > 4.2 else "contain"), f"[clone] {gap(v.me, v.ball):.0f} m, {same[1]:.1f} m/s"
                elif like:
                    way = like[0]
                    action, why = ("press" if like[1] else "contain"), f"[ai] {gap(v.me, v.ball):.0f} m, moving as the AI does, {'running' if like[1] else 'walking'}"
            cross = cross_way(v.me, v.ball, speed, self.side) if action != "switch" and not self.book.get("clone") else None
            if cross:
                action, way, why = "press", cross, "[contain] loose ball across my goal, into its way"
            own = (0.0 if self.side > 0 else LENGTH, WIDTH / 2)
            # far from my goal and already on the goal side of him: keep the shape and the strength, walk
            calm = action == "press" and gap(v.ball, own) > 50 and gap(v.me, own) < gap(v.ball, own) - 2 and "loose" not in why and gap(v.me, v.ball) > 4
            # near my goal and between him and it: stay in front of him at walking pace, as the game's AI does. Its own matches: ball won
            # in 29 % and 4.4 m given away when the man walks, 16 % and 6.8 m when he sprints at him
            calmly = action == "press" and 3 < gap(v.me, v.ball) < 14 and gap(v.ball, own) < 40 and gap(v.me, own) < gap(v.ball, own) and not any(k in why for k in ("loose", "shooter", "beaten", "with him"))
            self.beside_since = (self.beside_since or now) if gap(v.me, v.ball) < 4 else None
            if why.startswith("[ai]"):
                take = close_in(v.me, v.ball, speed, [m for m in v.mine if gap(m, v.me) > 1.5], self.side, now - (self.beside_since or now))
                if take:
                    action, way, why = "press", take, f"[ai] {gap(v.me, v.ball):.1f} m, closing in to win the ball"
                calm = calmly = False            # the lesson brings its own speed
            elif why.startswith("[clone]"):
                calm = calmly = False
            self.steer(way)
            if action == "switch":
                self.let_go()
                # the button has arrows: a slide points at the man I want, a tap leaves the choice to the game. Half and half until it is clear
                self.slides = not self.slides
                if self.slides:
                    self.touch.flick(SPOTS["pass"], way[0], way[1], 0.13, 0.05)
                    why += ", slide"
                else:
                    self.touch.press(SPOTS["pass"], 0.05)
                    why += ", tap"
                self.switch_at = now
            elif action == "hold":
                self.hold("dash" if gap(v.me, v.ball) > 14 or "beaten" in why or int(re.search(r"(\d+) m to go", why)[1]) > 4 else None)
            elif action == "contain" or calmly:
                self.hold("through")          # Match-up: stay in front of him, do not dive in
                why += ", closing in calmly" if calmly else ""
            elif action == "tackle":
                self.let_go()
                self.touch.press(SPOTS["shoot"], 0.06)
                self.tackle_at = now
            else:
                self.hold(None if calm else "dash")
                why += ", calmly" if calm else ""
            self.note(action, why, v, frame, now)

    beside_since = None
    speed_now = (0.0, 0.0)
    feet_at = feet_apart = 0.0

    def keep_place(self, v, now, ball_speed):
        """He had the ball a moment ago, nobody kicked it and it lies still: then he has it now, whatever light blue thing
        elsewhere on the map looks like his mark. In 3-7 % of the time on the ball he was "seen" up to 60 m away,
        ran the wrong way and never came to the pass."""
        if v.phase != "attack":
            self.feet_at = 0.0
        elif not v.coming:
            self.feet_at, self.feet_apart = now, min(v.apart, 2.5)
        elif now - self.feet_at < 2 and now - self.kick_at > 0.9 and ball_speed < 7.5 and gap(v.me, v.ball) > 8:
            v.coming, v.apart = False, self.feet_apart
            v.me = v.body = v.ball

    foes_seen = ()                            # opponents: [x, y, vx, vy, last seen]

    def remember_hidden(self, v, now):
        """The marks of the ball and of my player cover the opponent who is closest. He is still there."""
        left, new = list(v.theirs), []
        for f in self.foes_seen:
            t = now - f[4]
            guess = (f[0] + f[2] * t, f[1] + f[3] * t)
            o = min(left, key=lambda q: gap(q, guess), default=None)
            if o and gap(o, guess) < 2.5 + 6 * t:
                left.remove(o)
                k = min(1.0, t / 0.3)            # smooth speed
                vx, vy = ((o[0] - f[0]) / t, (o[1] - f[1]) / t) if t > 0.01 else (f[2], f[3])
                n = max(1.0, math.hypot(vx, vy) / 9)
                new.append((*o, f[2] + k * (vx / n - f[2]), f[3] + k * (vy / n - f[3]), now))
            elif t < 3 and len(v.theirs) < 11:
                near = min([v.ball, v.me, *v.mine], key=lambda q: gap(q, guess))      # whose mark covers him
                if gap(near, guess) < (5 if t < 0.5 else 9):
                    if gap(near, guess) > 2.5:       # he marks that man and moves with him
                        w = unit(near, guess)
                        guess = (near[0] + 2.5 * w[0], near[1] + 2.5 * w[1])
                    new.append(f)
                    v.theirs.append(guess)
        self.foes_seen = new + [(*o, 0.0, 0.0, now) for o in left]

    def watch_body(self, me, now):
        """A running player faces the way he runs. Standing still he keeps his last direction."""
        if self.steps and (gap(self.steps[-1][1:], me) > 4 or now - self.steps[-1][0] > 0.5):
            self.steps.clear()               # another player
            self.facing = None
        self.steps.append((now, *me))
        old = [s for s in self.steps if 0.2 < now - s[0] < 0.4]
        if old and gap(old[-1][1:], me) > 0.6:
            self.facing = unit(old[-1][1:], me)

    team = 0
    agreed = 0                               # shirts seen in my colours minus shirts in theirs, the whole match
    set_pieces = 0
    still_since = None
    still_at = None

    def line_rise(self, v, now):
        """Metres a second at which their defence steps up, away from their goal."""
        if len(v.theirs) < 8:
            return 3.0                       # not all seen: be careful
        line = sorted((o[0] * self.side for o in v.theirs), reverse=True)[1]
        self.lines = [q for q in list(self.lines) if now - q[0] < 0.6 and q[2] == self.side] + [(now, line, self.side)]
        t, first, _ = self.lines[0]
        return (first - line) / (now - t) if now - t > 0.25 else 0.0

    lines = ()
    chase_since = None

    def _attack(self, v, frame, now):
        if self.kick_way and now - self.kick_at < 0.5:
            self.let_go()                    # the foot has not met the ball yet: turning the stick now would spoil the kick
            self.steer(self.kick_way)
            return
        self.kick_way = None
        if self.still_since is None or gap(self.still_at, v.ball) > 1.2:
            self.still_since, self.still_at = now, v.ball
        action, way, seconds, why = attack(v.ball, v.mine, v.theirs, self.side, v.can_shoot, now - self.kick_at > 0.6,
                                           now - self.still_since, self.heading, self.facing, self.line_rise(v, now), v.words.get("shoot") == "clear", now - self.won_at < self.counter_time, self.book, now - (self.held_since or now))
        # The copy of the AI decides. My rules stay for what its recordings do not show: dead balls, and a shot that is on
        if self.book.get("clone") and action != "shoot" and "alone with" not in why and now - self.still_since < 1.2 and now - self.kick_at > 0.6:
            same = as_clone(self.book["clone"], self.book, v.ball, self.speed_now, v.mine, v.theirs, self.side, v.can_shoot, self.facing, self.heading, self.line_rise(v, now), now - (self.held_since or now))
            if same:
                action, way, seconds, why = same
        self.held_since = self.held_since or now
        self.control_since = self.control_since or now
        dead = v.apart < 7 and now - self.still_since > 1.2      # a free kick or goal kick: the ball waits for him
        # A ball across my own goal, 30 December 14:39, Bilbao: 0.4 s long it could be played, he wanted to settle and turn, and Inaki Williams put it in.
        # Within 17 m of my goal with an opponent about it goes at once; a pass he can play straight away still comes first
        own = (0.0 if self.side > 0 else LENGTH, WIDTH / 2)
        near_own = not self.book.get("clone") and not dead and gap(v.ball, own) < 17 and now - self.kick_at > 0.6 and min((gap(o, v.ball) for o in v.theirs), default=50) < 12
        playable = action in ("pass", "through") and v.apart <= 2.6 and off(self.facing, way) <= 70
        if near_own and v.apart < 4.5 and not playable and v.words.get("shoot") == "clear":
            out = unit((0, 0), (self.side, -0.6 if v.ball[1] < WIDTH / 2 else 0.6))      # to the nearer wing, never across the goal
            self.kick("clear", out, 0.3)
            self.kick_at, self.kick_way, self.held_since = time.time(), out, None
            self.note("clear", f"at once, {gap(v.ball, own):.0f} m from my goal", v, frame, now)
            return
        shot = running_shot(v.body, v.ball, v.theirs, self.side, v.can_shoot) if v.apart > 2.6 and v.body and not dead and now - self.kick_at > 0.8 else None
        if v.apart <= 2.6:
            self.chase_since = None
        else:
            self.chase_since = self.chase_since or now
        end = (LENGTH if self.side > 0 else 0.0, WIDTH / 2)
        if shot and (now - self.chase_since > 0.7 or min((gap(o, v.ball) for o in v.theirs if gap(o, end) < 25), default=50) < 9):      # it will not come to his feet by itself, or the goalkeeper comes
            self.chase_since = None
            self.kick("shoot", *shot[:2])
            self.kick_at, self.kick_way, self.held_since = time.time(), shot[0], None
            self.note("shoot", shot[2], v, frame, now)
            return
        if v.apart > 2.6 and v.body and not dead:         # not at his feet: go and get it first, whatever comes next
            rolling = cut_off(v.body, v.ball, self.speed_now)
            self.steer(unit(v.body, rolling or v.ball))
            self.hold("dash" if rolling or v.apart > 3.5 else None)
            self.control_since = self.turn_since = None
            self.note("collect", f"ball {v.apart:.1f} m away", v, frame, now)
            return
        if action in TURN:
            close = min((gap(o, v.ball) for o in v.theirs), default=50)
            limit = TURN[action]
            ready = (dead or off(self.facing, way) <= limit) and now - self.control_since > (0.2 if close > 3.5 else 0.06)
            if action in ("pass", "through") and not dead:      # settle first: 26 % of the hurried passes were lost, 18 % of the calm ones
                # The AI passes on 0.7 s after the ball came, we after 1.4 s: 48 % of our time on the ball in midfield went into waiting, with the
                # body turned by only 22 degrees, and 37 % of those balls were lost before any pass (AI 13 %). Looking the right way already: play it
                there = off(self.facing, way) < 45
                early = there and as_owner(self.book, v.ball, self.side) is not None      # the owner's quick passes arrive: no waiting when he looks that way
                ready = ready and now - self.control_since > (0.1 if early else (0.25 if there else 0.35) if close > 5 else 0.2 if close > 3 else 0.1)
                if close > 4:
                    ready = ready and now - self.dash_at > (0.15 if there else 0.3)
            if action == "clear" and close < 6 or near_own and playable:      # out with it, now
                ready = True
            if action == "shoot":            # calm feet: a shot straight out of a sprint is weak and wild
                calm = 0.12 if close < 1.6 else 0.3
                ready = ready and not self.held and now - self.dash_at > calm
            self.turn_since = self.turn_since or now
            if not ready and now - self.turn_since < (0.2 if close < 3 else 0.45 if close < 5 else 0.9 if close < 7 else 1.2):
                self.let_go()                # turn the body first, without sprinting
                self.steer(curve(self.facing, way, self.bend if close < 5 else 90))
                self.note("turn", f"{off(self.facing, way):.0f} degrees before {action}", v, frame, now)
                return
            why += f", body {off(self.facing, way):.0f}"
            self.turn_since = None
        if action in ("pass", "through"):     # 0.85 and 1.15 were tried on 257 passes: no difference
            why = "strength 1.0, " + why
        if action in TURN:
            if action != "clear" and not dead and off(self.facing, way) > (60 if action == "shoot" else 110) and close > 2:
                self.steer(way)              # still the wrong way round: keep the ball rather than give it away
                self.note("turn", f"{off(self.facing, way):.0f} degrees, no {action}", v, frame, now)
                return
            self.kick(action, way, seconds)
            self.kick_at = time.time()
            self.held_since = None
            self.kick_way = way
            self.heading = None
        else:
            self.turn_since = None
            close_foe = min((gap(o, v.ball) for o in v.theirs), default=50)
            self.heading = way
            self.steer(curve(self.facing, way, self.bend) if close_foe < 7 else way)
            self.hold("dash" if action == "sprint" else None)
            if self.held:
                self.dash_at = now
        self.note(action, why, v, frame, now)

    dived_at = 0.0
    penalty_seen = 0.0

    def save_penalty(self, frame, now):
        """The goalkeeper dives when the taker reaches the ball. Keeps pictures, to see which sign he obeys."""
        state = keeper_penalty(frame)
        if state is None or now - self.dived_at < 6:
            return False
        if now - self.penalty_seen > 10:
            self.log("Penalty against me: the goalkeeper is ready")
        self.penalty_seen = now
        if state == "wait":
            return True
        self.dived_at = now
        side = 1 if int(now * 1000) % 2 else -1
        self.let_go()
        self.steer((float(side), 0.0))
        self.touch.flick((0.80, 0.60), side, 0, 0.22, 0.08)
        self.log(f"The goalkeeper dives to the {'right' if side > 0 else 'left'}")
        folder = ROOT / "LOGS" / "penalties"
        folder.mkdir(parents=True, exist_ok=True)
        end = time.time() + 1.5
        while time.time() < end:
            cv2.imwrite(str(folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time() % 1:.2f}_{side}.jpg"), self.fresh(0.1))
        self.release()
        return True

    def film_corner(self, button):
        """Learning the short corner: press the button, try the stick and a pass, and keep pictures."""
        def film(tag, seconds):
            end = time.time() + seconds
            while time.time() < end:
                cv2.imwrite(str(self.debug / f"corner_{time.time() % 100000:09.2f}_{tag}.jpg"), self.fresh(0.2))
                time.sleep(0.2)
        self.log("Trying a short corner")
        self.touch.press(button, 0.08)
        time.sleep(0.5)
        name, y = (("sideline", 0.344), ("two", 0.622), ("diagonal", 0.760), ("deep", 0.483))[self.corners % 4]
        self.corners += 1
        self.touch.press((0.85, y), 0.08)
        film(name, 2.4)
        self.touch.flick((0.86, 0.90), 0, -1, 0.07, 0.10)      # a short slide: a soft kick
        film(name + "_kick", 2.0)
        self.tapped_at = time.time()

    def between(self, frame, now, waited):
        """No buttons on the screen: replay, half-time, result or something unknown."""
        if now - self.tapped_at < 1.2:
            return
        if self.find(frame, "pause_restart"):                # paused by the owner: leave it alone
            return
        if self.find(frame, "set_piece"):                    # corner or free kick: a slide on the right side kicks
            self.set_pieces += 1
            p = self.find(frame, "short_corner")
            if p and self.debug:
                self.film_corner(p)
                return
            self.touch.flick((0.86, 0.90), 0, -1, 0.16 if self.set_pieces % 2 else 0.24, 0.22)
            self.tapped_at = now
            self.log("Took a set piece")
            return
        for name in sorted(self.screens):
            if name.startswith("go_"):
                p = self.find(frame, name)
                if p:
                    self.touch.press(p, 0.08)
                    self.tapped_at = now
                    self.log(f"Pressed {name[3:].replace('_', ' ')}")
                    return
            if name.startswith("end_") and self.find(frame, name):
                self.finished = True
                UNKNOWN.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(UNKNOWN.parent / f"result_{time.strftime('%Y%m%d_%H%M%S')}.jpg"), frame)
                self.log("The match is over")
                return
        if waited > 2 and now - self.saved_at > 4:
            self.saved_at = now
            UNKNOWN.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(UNKNOWN / f"{time.strftime('%H%M%S')}.jpg"), frame)

    trace = None
    traced_at = score_at = 0.0
    first_board = None                       # the board as this match began: when it comes back a new match has begun
    boards = (None, None, 0)                  # score board: accepted, candidate, times the candidate was seen

    def write_trace(self, line):
        """The whole match on file, for match_review.py."""
        if self.trace is None:
            TRACES.mkdir(parents=True, exist_ok=True)
            self.trace = TRACES / time.strftime("%Y%m%d_%H%M%S.jsonl")
        with self.trace.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, separators=(",", ":")) + "\n")
        if self.look_up and time.time() - self.looked_at > 45:
            self.looked_at = time.time()
            self.know_opponent()

    look_up = False                          # main() turns it on: only in a real match
    looked_at = 0.0
    known_as = None
    chosen = None                            # {"do": .., "name": "wing+quick"}, only once strategies have passed their examination

    def know_opponent(self):
        """Every 45 s: whom does this opponent play like (school.py, in a process of its own), and what is known against that one?"""
        try:
            now = json.loads((ROOT / "LOGS" / "opponent_now.json").read_text(encoding="utf-8"))
            if now["trace"] == self.trace.name:
                if now["like"] and now["like"][0][0] != self.known_as:
                    self.known_as = now["like"][0][0]
                    self.log(f"This opponent plays like {self.known_as}")
                if "choice" in now and "choice" in self.book:      # its worth was measured in school.examine
                    self.book["choice"].update(now["choice"])
        except (OSError, ValueError, KeyError):
            pass
        try:
            now = json.loads((ROOT / "LOGS" / "tactic_now.json").read_text(encoding="utf-8"))
            if now["trace"] == self.trace.name:
                proven = json.loads((ROOT / "LOGS" / "school" / "strategies.json").read_text(encoding="utf-8"))["use"]
                fresh = {"do": now["do"], "name": "+".join(now["parts"])} if proven and now["parts"] else None
                said = f"The opponent {', '.join(now['opponent']['style'])}" + (f"; against that: {fresh['name']}" if fresh else "")
                if said != self.last_said:
                    self.last_said = said
                    self.log(said)
                self.chosen = fresh
        except (OSError, ValueError, KeyError):
            pass
        for reader in ("school.py", "strategy.py"):
            self.study_apart(reader)

    last_said = None

    def tactic_now(self):
        """Every second pair of attacks is played without the tactic, so its worth can be measured. -> name for the trace"""
        on = self.chosen and self.turns // 2 % 2 == 0
        self.book["tactic"] = self.chosen["do"] if on else None
        return None if not self.chosen else self.chosen["name"] if on else "-"

    def techniques_now(self):
        """Every other attack is played without the proven techniques, to see whether they help. -> 1, 0 or None for the trace"""
        proven = self.book.get("proven")
        on = bool(proven) and self.turns % 2 == 0
        self.book["techniques"] = proven if on else None
        return int(on) if proven else None

    def study_apart(self, reader):
        try:
            subprocess.Popen([sys.executable, "-W", "ignore", str(ROOT / "GAMEPLAY ENGINE" / reader), "--opponent", str(self.trace)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        except OSError as exc:
            self.log(f"Could not study the opponent: {exc}")

    def watch_score(self, frame, now):
        """Notices a goal: one of the two numbers on the score board has changed."""
        if now - self.score_at < 0.7:
            return
        self.score_at = now
        cells = [frame[18:46, a:b] for a, b in SCORE]
        if any(c[..., 1].mean() < 70 or c[..., 2].mean() < 70 or c[..., 0].mean() > 0.6 * c[..., 1].mean() for c in cells):
            return                           # the board is not shown
        look = [cv2.threshold(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), 110, 255, 0)[1].astype(np.int16) for c in cells]
        old, new, seen = self.boards

        def same(a, b):
            return [np.abs(x - y).mean() < 8 for x, y in zip(a, b)]
        if old is not None and all(same(old, look)):
            self.boards = (old, None, 0)
        elif new is not None and all(same(new, look)):
            self.boards = (old, look, seen + 1)
            if seen + 1 >= 3:
                if old is not None:
                    changed = [i for i, s in enumerate(same(old, look)) if not s]
                    if len(changed) == 2:        # nobody scores on both sides at once: another picture on the board, or a new match if it stays
                        if seen + 1 >= 12:
                            self.boards = (look, None, 0)
                        return
                    if not all(same(self.first_board, look)):
                        self.write_trace({"t": round(now, 2), "goal": changed})
                else:
                    self.first_board = look
                self.boards = (look, None, 0)
        else:
            self.boards = (old, look, 0)

    def note(self, action, why, v, frame, now):
        if now - self.traced_at >= 0.1 or action in ("pass", "through", "shoot", "clear", "tackle"):      # a kick is always written: two thirds of the passes were missing
            self.traced_at = now
            self.write_trace({"t": round(now, 2), "k": self.tactic_now(), "q": self.techniques_now(), "p": v.phase, "c": v.coming, "a": action, "w": why, "s": self.side, "b": [round(float(c), 1) for c in v.ball],
                              "me": [round(float(c), 1) for c in (v.body or v.me)], "m": [[round(float(c)) for c in q] for q in v.mine], "o": [[round(float(c)) for c in q] for q in v.theirs]})
        if action != self.last_text or action in ("pass", "through", "shoot", "switch", "clear"):
            self.count[action] += 1
            with JOURNAL.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(now, 2), "action": action, "why": why, "ball": [round(float(c), 1) for c in v.ball],
                                    "side": self.side, "mine": len(v.mine), "theirs": len(v.theirs)}) + "\n")
            if self.debug and (action in ("pass", "through", "shoot") or np.random.random() < (0.4 if v.phase == "defend" else 0.12)):
                cv2.putText(frame, f"{action}: {why}", (420, 30), 0, .7, (255, 255, 255), 2)
                cv2.imwrite(str(self.debug / f"{now % 100000:09.2f}_{action}.jpg"), frame)
        self.last_text = action

    def report(self):
        return {"actions": dict(self.count), "seconds": {k: round(s) for k, s in self.time_in.items()}, "finished": self.finished}


def somebody_plays(adb):
    """Is another copy of the bot connected to the phone? Two of them would fight over the stick."""
    return "efpt-scrcpy-server" in adb.shell("ps -A -o ARGS")


def main(seconds=0, debug=None, log=print, holder=None, pause_after=False, go_on=False, owner_leads=False):
    """Everything for one match. The caller must have the owner's permission (session.grant)."""
    video = load_config("settings.json")["video"]
    adb = Adb()
    adb.check()
    if adb.foreground() != adb.cfg["game_package"]:
        raise PhoneError("eFootball is not open on the phone.")
    if somebody_plays(adb):
        raise PhoneError("The bot is already playing on this phone.")
    link = ScrcpyLink(adb, 1280, video["max_fps"], video["bit_rate"]).start()
    guard = session.Guard(adb)
    try:
        player = AutoPlay(link, guard, log, debug)
        player.owner_leads = owner_leads
        player.look_up = True
        player.learn_opponents()
        if holder is not None:
            holder.append(player)
        if go_on:
            player.to_next_match()       # does nothing when a match is already open
        r = player.run(seconds)
        if go_on and player.finished:
            time.sleep(3)
            player.to_next_match()
        if pause_after and not player.finished and player.radar.read_words(normal(link.frame)) and guard.front == guard.package:
            adb.shell("input keyevent 4")
            time.sleep(1.5)
        if debug:
            cv2.imwrite(str(debug / "end.jpg"), link.frame)
        return r
    finally:
        guard.close()
        link.stop()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seconds", type=float, default=0)
    a.add_argument("--debug", type=Path)
    a.add_argument("--go-on", action="store_true", help="open the next match after this one")
    a.add_argument("--owner-leads", action="store_true", help="wait in unknown menus until the owner has opened the match")
    o = a.parse_args()
    if o.debug:
        o.debug.mkdir(parents=True, exist_ok=True)
    session.grant()
    try:
        battery = Adb().battery()
        if battery < load_config("settings.json")["minimum_battery_percent"]:
            raise PhoneError(f"The phone battery is at {battery}%. Charge it before playing.")
        result = main(o.seconds, o.debug, lambda t: print(time.strftime("%H:%M:%S"), t, flush=True), pause_after=bool(o.seconds), go_on=o.go_on, owner_leads=o.owner_leads)
        print(result)
        if o.go_on and not result["finished"]:
            sys.exit(2)                      # the owner pressed STOP
    except PhoneError as exc:
        sys.exit(f"Stopped: {exc}")
    finally:
        session.revoke()
