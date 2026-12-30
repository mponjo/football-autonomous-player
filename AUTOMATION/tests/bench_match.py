"""A test bench, NOT eFootball: a small football world driven only by the engine's real touches.

It finds faults in the loop (timing, aiming, judging results) and compares
versions. Its physics differ from the engine's assumptions on purpose. Scores
from here are never match results and are never stored as such.

Usage: bench_match.py [player] [matches] [seconds] [first seed]   player: engine, random, forward
Tune on seeds 0-99 only. Judge a change on seeds from 1000, which were not used for tuning.
"""
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
from action_controller.actions import ActionController  # noqa: E402
from autopilot import Autopilot  # noqa: E402
from decision_engine.engine import Decision  # noqa: E402
from perception.vision import Scene  # noqa: E402
from touch_controller import touch as touch_module  # noqa: E402

SPOT = {"a": (.9, .85), "b": (.8, .9), "c": (.9, .65), "d": (.8, .7), "stick": (.15, .75)}
CONTROLS = {"controls": {name: {"x": SPOT[s][0], "y": SPOT[s][1], "radius": .05} for name, s in (
    ("joystick", "stick"), ("pass", "a"), ("pressure", "a"), ("through", "b"), ("switch", "b"),
    ("shoot", "c"), ("dash", "d"), ("match_up", "d"))}}
SHAPE = [(-38, 0), (-30, -22), (-32, -7), (-32, 7), (-30, 22), (-16, -10), (-16, 10), (-4, 0), (6, -20), (10, 0), (6, 20)]
STEP, PX = 1 / 60, 298 / 34        # the camera shows 34 m of height
RUN, SPRINT = 6.2, 7.8


class World:
    """Metres, with the centre spot at (0, 0). My team attacks to the right."""
    size, alive, error, frame_id = (1280, 596), True, None, 0

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.clock = 0.0
        self.fingers = {}
        self.count = dict.fromkeys(("goals_for", "goals_against", "passes", "passes_ok", "shots", "mine_time",
                                    "their_time", "touch_lag", "button_presses", "stuck_buttons"), 0)
        self.camera = [0.0, 0.0]
        self.kickoff("mine")

    def kickoff(self, side):
        self.men = {"mine": [list(p) for p in SHAPE], "theirs": [[-x, y] for x, y in SHAPE]}
        self.men[side][9] = [0.0, 0.0]
        self.owner, self.ball, self.flight, self.me = (side, 9), [0.0, 0.0], None, 9
        self.protect = self.clock + 1.0

    # ---- the phone side: raw touches in, as the real game would get them
    def touch(self, action, finger, x, y):
        if action == 0:
            self.fingers[finger] = [(x, y), (x, y), self.clock]
        elif action == 2 and finger in self.fingers:
            self.fingers[finger][1] = (x, y)
        elif action == 1 and finger in self.fingers:
            start, _, began = self.fingers.pop(finger)
            if finger == 2:
                self.button(min(SPOT, key=lambda s: math.dist(SPOT[s], start)), self.clock - began)

    def stick(self):
        """The game reads the joystick only after it has been moved for two frames."""
        held = self.fingers.get(1)
        if not held or self.clock - held[2] < 0.034:
            return None
        dx, dy = (held[1][0] - held[0][0]) * 1280, (held[1][1] - held[0][1]) * 596
        size = math.hypot(dx, dy)
        return (dx / size, dy / size) if size > 5 else None

    def button(self, name, held):
        self.count["button_presses"] += 1
        if held > 1.5:
            self.count["stuck_buttons"] += 1
        if not self.owner or self.owner[0] != "mine":
            if name == "b":
                self.me = min(range(1, 11), key=lambda i: math.dist(self.men["mine"][i], self.ball))
            return
        man = self.men["mine"][self.owner[1]]
        aim = self.stick() or (1.0, 0.0)
        if name in "ab":
            def fit(i):
                other = self.men["mine"][i]
                gap = math.dist(man, other) or 1
                return ((other[0] - man[0]) * aim[0] + (other[1] - man[1]) * aim[1]) / gap - gap / 160
            to = max((i for i in range(11) if i != self.owner[1]), key=fit)
            spot = list(self.men["mine"][to])
            if name == "b":
                spot[0] += 7
            self.count["passes"] += 1
            self.kick(spot, 17 + self.rng.random() * 3, ("mine", to))
        elif name == "c":
            self.count["shots"] += 1
            self.shoot("mine", man)

    # ---- the football side
    def kick(self, spot, speed, to):
        noise = math.dist(spot, self.ball) * 0.04
        spot = [spot[0] + self.rng.gauss(0, noise), spot[1] + self.rng.gauss(0, noise)]
        self.flight = [spot, speed, to, self.owner]
        self.owner = None
        self.protect = self.clock + 0.12

    def shoot(self, side, man):
        goal = 52.5 if side == "mine" else -52.5
        gap = math.dist(man, (goal, 0))
        others = self.men["theirs" if side == "mine" else "mine"][1:]
        crowd = sum(math.dist(o, man) < 2.5 for o in others)
        if self.rng.random() < 0.55 * math.exp(-max(gap - 4, 0) / 9) * 0.7 ** crowd:
            self.count["goals_for" if side == "mine" else "goals_against"] += 1
            self.kickoff("theirs" if side == "mine" else "mine")
        else:
            other = "theirs" if side == "mine" else "mine"
            self.owner, self.flight = (other, 0), None
            self.men[other][0] = [48.0 if other == "theirs" else -48.0, 0.0]
            self.ball = list(self.men[other][0])
            self.protect = self.clock + 1.5

    @staticmethod
    def walk(man, spot, speed):
        gap = math.dist(man, spot)
        if gap > 0.05:
            step = min(speed * STEP, gap)
            man[0] += (spot[0] - man[0]) / gap * step
            man[1] += (spot[1] - man[1]) / gap * step

    def step(self):
        self.clock += STEP
        held = self.fingers.get(2)
        pressed = min(SPOT, key=lambda s: math.dist(SPOT[s], held[0])) if held else None
        for side, sign in (("mine", 1), ("theirs", -1)):
            has = self.owner and self.owner[0] == side
            order = sorted(range(1, 11), key=lambda i: math.dist(self.men[side][i], self.ball))
            for i, man in enumerate(self.men[side]):
                if self.owner == (side, i) or (side == "mine" and i == self.me and not has):
                    continue
                if self.flight and self.flight[2] == (side, i):
                    self.walk(man, self.flight[0], SPRINT)
                elif not has and i == order[0] and side == "theirs":
                    self.walk(man, self.ball, SPRINT * 0.9)
                else:
                    x, y = SHAPE[i][0] * sign, SHAPE[i][1]
                    push = self.ball[0] * 0.65 + (9 * sign if has else -5 * sign)
                    self.walk(man, (max(-50, min(50, x + push)), y * 0.85 + self.ball[1] * 0.25), RUN * 0.8)
        if self.owner:
            self.count["mine_time" if self.owner[0] == "mine" else "their_time"] += STEP
            self.carry(pressed)
        elif self.flight:
            self.fly()
        if not (self.owner and self.owner[0] == "mine"):
            man, way = self.men["mine"][self.me], self.stick()
            if pressed == "a":
                self.walk(man, self.ball, SPRINT)
            elif way:
                self.walk(man, (man[0] + way[0] * 5, man[1] + way[1] * 5), SPRINT if pressed == "d" else RUN)
        for axis in (0, 1):
            self.camera[axis] += (self.ball[axis] - self.camera[axis]) * min(1, STEP * 3)

    def carry(self, pressed):
        side, index = self.owner
        man = self.men[side][index]
        if side == "mine":
            self.me = index
            way = self.stick()
            if way:
                self.walk(man, (man[0] + way[0] * 5, man[1] + way[1] * 5), RUN if pressed == "d" else RUN * 0.8)
            foes = self.men["theirs"]
        else:
            self.walk(man, (-52, man[1] * 0.7), RUN * 0.8)
            foes = self.men["mine"]
            if self.clock > self.protect:
                close = min(math.dist(man, f) for f in foes[1:])
                if math.dist(man, (-52.5, 0)) < 17 and self.rng.random() < STEP * 1.5:
                    return self.shoot(side, man)
                if self.rng.random() < STEP * (1.6 if close < 4 else 0.35):
                    to = max(range(1, 11), key=lambda i: -self.men[side][i][0] * 0.4 - math.dist(man, self.men[side][i]) * 0.3
                             + min(8, min(math.dist(self.men[side][i], f) for f in foes)) + self.rng.random() * 6 - 99 * (i == index))
                    return self.kick(list(self.men[side][to]), 17, (side, to))
        self.ball = [man[0], man[1]]
        if abs(man[0]) > 52.5 or abs(man[1]) > 34:  # out of play
            other = "theirs" if side == "mine" else "mine"
            near = min(range(1, 11), key=lambda i: math.dist(self.men[other][i], man))
            self.men[other][near] = [max(-51, min(51, man[0])), max(-33, min(33, man[1]))]
            self.owner, self.protect = (other, near), self.clock + 1
            return
        if self.clock > self.protect:
            other = "theirs" if side == "mine" else "mine"
            for i, foe in enumerate(foes):
                pushing = 2.4 if (other == "mine" and i == self.me and pressed == "a") or other == "theirs" else 0.7
                if math.dist(foe, man) < 1.3 and self.rng.random() < STEP * pushing:
                    self.owner, self.protect = (other, i), self.clock + 0.7
                    return

    def fly(self):
        spot, speed, to, sender = self.flight
        self.walk(self.ball, spot, speed)
        self.flight[1] = max(8, speed - 3 * STEP)
        if self.clock < self.protect:
            return
        for side in ("mine", "theirs"):
            for i, man in enumerate(self.men[side]):
                if (side, i) != sender and math.dist(man, self.ball) < 1.1:
                    self.owner, self.flight, self.protect = (side, i), None, self.clock + 0.35
                    self.count["passes_ok"] += side == "mine" == sender[0]
                    return
        if math.dist(self.ball, spot) < 0.2:
            self.flight[0] = list(self.ball)
            self.flight[2] = min(((s, i) for s in self.men for i in range(1, 11)),
                                 key=lambda k: math.dist(self.men[k[0]][k[1]], self.ball))

    # ---- what the camera shows, with realistic faults
    def scene(self):
        def screen(p):
            return ((p[0] - self.camera[0]) * PX + 320 + self.rng.gauss(0, 1), (p[1] - self.camera[1]) * PX + 149 + self.rng.gauss(0, 1))

        def team(side):
            dots = [screen(p) for p in self.men[side] if self.rng.random() > 0.05]
            return [d for d in dots if 0 < d[0] < 640 and 0 < d[1] < 298]
        mine = team("mine")
        me = screen(self.men["mine"][self.me])
        marker = min(mine, key=lambda p: math.dist(p, me), default=None)
        ball = screen((self.ball[0] + 0.5, self.ball[1])) if self.rng.random() > 0.10 else None
        return Scene(pitch_fraction=.8, mine=mine, theirs=team("theirs"), ball=ball, marker=marker,
                     radar_ball=((self.ball[0] + 52.5) / 105, (self.ball[1] + 34) / 68))


class Baseline:
    """Simple players to compare with. An engine that cannot beat them is not intelligent."""

    def __init__(self, kind, rng):
        self.kind, self.rng, self.until, self.last = kind, rng, 0, None

    def options(self, state, now):
        if now >= self.until or self.last is None:
            self.until = now + 0.4
            angle = self.rng.uniform(-math.pi, math.pi) if self.kind == "random" else self.rng.uniform(-.5, .5)
            way = math.cos(angle), math.sin(angle)
            acts = ("dribble", "dribble", "pass", "through", "shoot") if state.phase == "attack" else ("contain", "press", "switch")
            if self.kind == "forward":
                acts = (("shoot",) if (state.progress or 0) > .8 else ("dribble", "pass")) if state.phase == "attack" else ("press",)
            self.last = Decision(self.rng.choice(acts), way, 1, .1)
            return [self.last]
        return [Decision("dribble", self.last.direction, 1)]


def play(args):
    kind, seed, seconds = args
    world = World(seed)
    now = [0.0]

    def advance(duration):
        for _ in range(max(1, round(duration / STEP))):
            world.step()
        now[0] = world.clock
    clock = mock.Mock(wraps=touch_module.time)
    clock.sleep = advance
    clock.time = lambda: world.clock
    with mock.patch.object(touch_module, "time", clock):
        touch = touch_module.TouchController(world, lambda: None)
        vision = mock.Mock()
        vision.read = lambda frame: world.scene()
        pilot = Autopilot(world, vision, ActionController(touch, CONTROLS), touch, {})
        pilot.on_error = lambda text: print("FAULT", text, file=sys.stderr)
        if kind != "engine":
            simple = Baseline(kind, world.rng)
            pilot.engine.options = lambda state: simple.options(state, world.clock)
        before, longest, ticks, looked = 0.0, 0.0, 0, 0.0
        final_third = furthest = 0.0
        while world.clock < seconds:
            advance(1 / 30)
            gap = world.clock - before
            longest, ticks, looked = max(longest, world.clock - looked), ticks + 1, world.clock
            if world.owner and world.owner[0] == "mine":
                furthest = max(furthest, world.ball[0])
                final_third += (world.ball[0] > 17.5) / 30
            pilot._tick(None, world.clock, gap)
            before = world.clock
    count = world.count
    return {**{k: count[k] for k in count if k != "touch_lag"}, "looks_per_second": ticks / seconds, "longest_blind_gap": longest,
            "furthest": furthest, "final_third": final_third,
            "judged_passes": sum(pilot.verifier.counts.get(a, {}).get("tries", 0) for a in ("pass", "through")),
            "judged_ok": sum(pilot.verifier.counts.get(a, {}).get("wins", 0) for a in ("pass", "through")),
            "expected_ok": sum(pilot.weights.get(a, {}).get("expected", 0) for a in ("pass", "through")),
            "dead_flags": len(pilot.verifier.dead_controls())}


def run(kind="engine", matches=12, seconds=120, first=0, workers=5):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(play, [(kind, seed, seconds) for seed in range(first, first + matches)]))
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    share = total["mine_time"] / max(total["mine_time"] + total["their_time"], 1)
    differences = [r["goals_for"] - r["goals_against"] for r in rows]
    mean = sum(differences) / matches
    error = (sum((d - mean) ** 2 for d in differences) / max(matches - 1, 1) / matches) ** .5
    return {"player": kind, "bench_matches": matches, "goals": f"{total['goals_for']}-{total['goals_against']}",
            "goal_difference_per_match": f"{mean:+.2f} +/- {1.96 * error:.2f}", "possession": round(share, 2),
            "pass_success_true": round(total["passes_ok"] / max(total["passes"], 1), 2),
            "pass_success_judged": round(total["judged_ok"] / max(total["judged_passes"], 1), 2),
            "pass_success_predicted": round(total["expected_ok"] / max(total["judged_passes"], 1), 2),
            "passes_per_match": round(total["passes"] / matches, 1), "shots_per_match": round(total["shots"] / matches, 1),
            "looks_per_second": round(total["looks_per_second"] / matches, 1),
            "longest_blind_gap_s": round(max(r["longest_blind_gap"] for r in rows), 2),
            "final_third_seconds": round(total["final_third"] / matches, 1),
            "furthest_metres_past_halfway": round(total["furthest"] / matches, 1),
            "dead_button_false_alarms": total["dead_flags"], "stuck_buttons": total["stuck_buttons"]}


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "engine"
    print(json.dumps(run(kind, int(sys.argv[2]) if len(sys.argv) > 2 else 12, int(sys.argv[3]) if len(sys.argv) > 3 else 120,
                         int(sys.argv[4]) if len(sys.argv) > 4 else 0), indent=1))
