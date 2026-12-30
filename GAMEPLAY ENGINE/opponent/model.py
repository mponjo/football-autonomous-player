"""Opponent modelling: measured habits, how sure they are, and what to do about them.

Each habit has a slow average (the match so far) and a fast one (the last
seconds). When they drift apart the opponent has changed, so the old picture is
dropped. The exact formation is not read, because the camera shows only part of
the team. What is measured is how the visible team behaves.
"""
import json
import math
import re
import statistics
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "OPPONENT PROFILES"
FAST, SLOW = 15.0, 120.0     # seconds
# habit -> how large a change counts as a different opponent (screen heights, or share)
CHANGE = {"closing_distance": 0.07, "width": 0.09, "depth": 0.18, "attack_side": 0.22, "directness": 0.25}


class Habit:
    def __init__(self, value=None, seconds=0.0):
        self.fast = self.slow = value
        self.seconds = seconds

    def add(self, value, elapsed):
        if self.slow is None:
            self.fast = self.slow = value
        self.fast += (value - self.fast) * min(1.0, elapsed / FAST)
        # early on the slow average follows the plain mean, then it settles
        self.slow += (value - self.slow) * min(1.0, elapsed / min(SLOW, self.seconds + elapsed))
        self.seconds += elapsed

    @property
    def confidence(self):
        return self.seconds / (self.seconds + 45)


class OpponentModel:
    def __init__(self, name="unknown"):
        self.name = name
        self.habits = {key: Habit() for key in CHANGE}
        self.changes = []
        self.clock = 0.0

    def observe(self, state, forward, elapsed):
        """Add one frame. elapsed is limited, so a pause cannot count as evidence."""
        elapsed = min(max(elapsed, 0.0), 0.2)
        if state.confidence < 0.6 or not state.ball or not elapsed:
            return
        self.clock += elapsed
        height = state.size[1]
        if state.phase == "attack" and state.theirs:
            self._add("closing_distance", min(state.pressure / height, 0.6), elapsed)
        if len(state.theirs) >= 4:
            ys = [p[1] / height for p in state.theirs]
            xs = [p[0] / height for p in state.theirs]
            self._add("width", statistics.pstdev(ys), elapsed)
            self._add("depth", statistics.pstdev(xs), elapsed)
        if state.phase == "defend":
            side = state.lateral if state.lateral is not None else state.ball[1] / height
            self._add("attack_side", side, elapsed)
            speed = math.hypot(*state.ball_velocity)
            if speed > height * 0.15:
                self._add("directness", max(0.0, -state.ball_velocity[0] * forward / speed), elapsed)

    def _add(self, key, value, elapsed):
        habit = self.habits[key]
        habit.add(value, elapsed)
        if habit.seconds > 40 and abs(habit.fast - habit.slow) > CHANGE[key]:
            self.changes.append({"at_second": round(self.clock), "habit": key,
                                 "before": round(habit.slow, 2), "now": round(habit.fast, 2)})
            habit.slow, habit.seconds = habit.fast, FAST  # trust the new behaviour, with less certainty

    def readings(self):
        """Habits that stand out: (name, meaning, response, confidence)."""
        def value(key):
            habit = self.habits[key]
            return (habit.slow, habit.confidence) if habit.slow is not None else (None, 0.0)
        found = []
        close, sure = value("closing_distance")
        if close is not None and close < 0.11:
            found.append(("presses hard", "leaves space behind the press", "release early, then play forward", sure))
        elif close is not None and close > 0.22:
            found.append(("sits back", "gives time on the ball", "be patient and move them sideways", sure))
        width, sure = value("width")
        if width is not None and width < 0.13:
            found.append(("defends narrow", "the wings are open", "attack wide, then cut back", sure))
        side, sure = value("attack_side")
        if side is not None and abs(side - 0.5) > 0.12:
            where = "top" if side < 0.5 else "bottom"
            found.append((f"attacks the {where} side", "predictable route", f"lean the cover to the {where}", sure))
        direct, sure = value("directness")
        if direct is not None and direct > 0.6:
            found.append(("plays direct", "looks for balls behind the line", "drop off, do not lunge", sure))
        return found

    def advice(self):
        """Multipliers for the decision engine. Weak evidence gives almost no change."""
        result = {}
        for name, _, _, sure in self.readings():
            if sure < 0.3:
                continue
            if name == "presses hard":
                result.update(forward=1 + 0.35 * sure, dribble=1 - 0.35 * sure)
            elif name == "sits back":
                result.update(safety=1 + 0.35 * sure)
            elif name == "defends narrow":
                result.update(wide=1 + 0.30 * sure)
            elif name.startswith("attacks"):
                side = self.habits["attack_side"].slow
                result.update(lean=max(-0.06, min(0.06, (side - 0.5) * 0.25 * sure)))
            elif name == "plays direct":
                result.update(press=1 - 0.30 * sure)
        return result

    def report(self):
        return {
            "opponent": self.name, "seconds_observed": round(self.clock),
            "habits": [{"habit": n, "meaning": m, "response": r, "confidence": round(c, 2)}
                       for n, m, r, c in self.readings()],
            "changes_noticed": self.changes[-5:],
            "not_read": "exact formation (the camera shows only part of the team)",
        }

    @staticmethod
    def _path(name):
        return FOLDER / (re.sub(r"[^\w-]+", "_", name.strip().lower())[:50] + ".json")

    def save(self, result=None):
        path = self._path(self.name)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"meetings": []}
        old.update(name=self.name, habits={k: {"value": h.slow, "seconds": round(h.seconds, 1)}
                                           for k, h in self.habits.items() if h.slow is not None})
        old["meetings"].append({"result": result, **self.report()})
        FOLDER.mkdir(exist_ok=True)
        path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, name):
        """Start from an earlier meeting, but count that evidence as weak: people change."""
        model, path = cls(name), cls._path(name)
        if path.exists():
            for key, saved in json.loads(path.read_text(encoding="utf-8"))["habits"].items():
                model.habits[key] = Habit(saved["value"], min(saved["seconds"] * 0.25, 20))
        return model
