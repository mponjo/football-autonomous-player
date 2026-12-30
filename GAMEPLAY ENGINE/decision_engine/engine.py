"""PLAN and DECIDE: value every option as gain times chance, minus the cost of losing the ball.

    worth = chance x value(there) - (1 - chance) x cost(losing it there)

There is no fixed button sequence. Four things bend the numbers: the style
Claude chose, the score and clock, what the opponent has been doing, and how
earlier predictions compared with what really happened.
"""
import math
from dataclasses import dataclass, field

from decision_engine.prediction import (carry_chance, lane_clearance, loss_cost, pass_chance, pitch_place,
                                        possession_value, shot_value)
from decision_engine.situation import read_situation
from game_state.state import dist

# Reasons are in KNOWLEDGE BASE/tactical_philosophy.md
STYLES = {
    "balanced":      dict(forward=1.0, safety=1.0, dribble=1.0, shoot=1.0, press=1.0),
    "possession":    dict(forward=0.6, safety=1.5, dribble=0.8, shoot=0.9, press=1.0),
    "counter":       dict(forward=1.5, safety=0.8, dribble=1.1, shoot=1.0, press=0.9),
    "protect_lead":  dict(forward=0.4, safety=1.8, dribble=0.6, shoot=0.8, press=0.6),
    "chase_goal":    dict(forward=1.6, safety=0.6, dribble=1.2, shoot=1.3, press=1.4),
}
# What the moment asks for, on top of the style.
INTENTS = {
    "counter": dict(forward=1.5, safety=0.8),
    "retain": dict(forward=0.6, safety=1.5),
    "protect_goal": dict(press=1.2),  # in shooting range waiting is not free: challenge once goal-side
}
RISKY = ("pass", "through", "shoot", "press")
NO_ADVICE = {}


@dataclass
class Decision:
    action: str                 # pass, through, shoot, dribble, sprint, press, contain, switch, wait
    direction: tuple = (0.0, 0.0)
    score: float = 0.0
    power: float = 0.06         # seconds to hold the button
    reason: str = ""
    chance: float | None = None
    parts: dict = field(default_factory=dict)


def unit(a, b):
    length = dist(a, b) or 1.0
    return (b[0] - a[0]) / length, (b[1] - a[1]) / length


class DecisionEngine:
    def __init__(self, weights=None, style="balanced", attack_direction=1):
        self.weights = weights if weights is not None else {}
        self.style = style
        self.attack_direction = attack_direction
        self.lead = 0            # my goals minus theirs
        self.minute = None       # match clock, 0 to 90
        self.advice = NO_ADVICE  # multipliers from the opponent model
        self.situation = None

    def learned(self, action):
        """Successes divided by predicted successes, 0.6 to 1.4. Few tries barely move it."""
        record = self.weights.get(action, {})
        expected = record.get("expected", record.get("tries", 0) * 0.6)
        return min(1.4, max(0.6, (record.get("wins", 0) + 5) / (expected + 5)))

    def caution(self):
        """How much losing the ball hurts, from score and clock: 1 is normal."""
        if self.minute is None or self.lead == 0:
            return 1.0
        late = min(1.0, max(0.0, (self.minute - 45) / 45))
        return 1 + 0.8 * late if self.lead > 0 else 1 - 0.5 * late

    def pull(self, name):
        """Combined multiplier of style, moment and opponent for one tendency."""
        intent = INTENTS.get(self.situation.intent, {}) if self.situation else {}
        return STYLES[self.style].get(name, 1.0) * intent.get(name, 1.0) * self.advice.get(name, 1.0)

    def options(self, state):
        self.situation = read_situation(state, self.attack_direction)
        if state.phase == "attack":
            return self._attack(state)
        if state.phase == "defend":
            return self._defend(state)
        if state.phase == "loose" and state.ball and state.me:
            lead = tuple(b + v * 0.3 for b, v in zip(state.ball, state.ball_velocity))
            return [Decision("sprint", unit(state.me, lead), 1.0, reason="reach the loose ball first")]
        return [Decision("wait", reason="ball or players not visible")]

    def decide(self, state):
        return max(self.options(state), key=lambda d: d.score)

    def explain(self, state, count=4):
        """The best options side by side, with the numbers that separate them."""
        ranked = sorted(self.options(state), key=lambda d: d.score, reverse=True)[:count]
        rows = [{"action": d.action, "worth": round(d.score, 4), "chance": d.chance and round(d.chance, 2),
                 "reason": d.reason, **{k: round(v, 4) for k, v in d.parts.items()}} for d in ranked]
        why = ""
        if len(ranked) > 1:
            first, second = ranked[:2]
            why = f"{first.action} ({first.reason}) beats {second.action} ({second.reason})"
            if first.chance and second.chance:
                why += "; safer" if first.chance > second.chance + 0.05 else "; more to gain" if (
                    first.parts.get("gain", 0) > second.parts.get("gain", 0)) else "; close call"
        return {"moment": self.situation.intent, "danger": round(self.situation.danger, 2),
                "because": self.situation.reasons, "choice": why, "options": rows}

    def _worth(self, state, target, chance, action, bonus=1.0):
        """Expected worth of moving the ball to target."""
        here = pitch_place(state, state.ball, self.attack_direction)
        there = pitch_place(state, target, self.attack_direction)
        chance = min(0.98, chance * self.learned(action))
        now, then = possession_value(*here), possession_value(*there)
        gain = now + (then - now) * (self.pull("forward") if then > now else 1.0)
        if abs(there[1] - 0.5) > abs(here[1] - 0.5):
            gain *= self.advice.get("wide", 1.0)
        risk = loss_cost(*there) * self.pull("safety") * self.caution()
        return chance * gain * bonus - (1 - chance) * risk, chance, {"gain": gain * bonus, "risk": risk}

    def _attack(self, state):
        ball, height, forward = state.ball, state.size[1], self.attack_direction
        found = []

        if state.progress is not None and state.progress > 0.72:
            goal = (ball[0] + forward * height * 0.5, ball[1] + (0.5 - state.lateral) * height * 0.8)
            clear = min(1.0, lane_clearance(ball, goal, state.theirs) / (height * 0.07))
            chance = shot_value(state.progress, state.lateral, clear)
            found.append(Decision("shoot", unit(ball, goal), chance * self.pull("shoot") * self.learned("shoot"), 0.16,
                                  f"shot lane {clear:.1f} open", chance, {"gain": 1.0, "risk": 0.0}))

        for index, mate in enumerate(state.mine):
            length = dist(ball, mate)
            if length < height * 0.13 or mate == state.me:
                continue
            speed = state.mine_vel[index] if len(state.mine_vel) == len(state.mine) else (0.0, 0.0)
            travel = length / height / 0.75
            meet = (mate[0] + speed[0] * travel, mate[1] + speed[1] * travel)
            onward = sum(1 for other in state.mine if other not in (mate, state.me) and dist(other, meet) > height * 0.13
                         and lane_clearance(meet, other, state.theirs) > height * 0.07)
            bonus = 1 + 0.06 * min(onward, 2)  # a receiver with two ways out makes a triangle
            hold = 0.05 + min(length / height, 1.3) * 0.09
            worth, chance, parts = self._worth(state, meet, pass_chance(state, meet, index), "pass", bonus)
            found.append(Decision("pass", unit(ball, meet), worth, hold,
                                  f"teammate with {onward} onward passes", chance, parts))
            if (mate[0] - ball[0]) * forward > height * 0.12:
                run = (mate[0] + forward * height * 0.28 + speed[0] * 0.3, mate[1] + speed[1] * 0.3)
                worth, chance, parts = self._worth(state, run, pass_chance(state, run, index), "through")
                found.append(Decision("through", unit(ball, run), worth, hold + 0.02,
                                      "space behind the line", chance, parts))

        for step in range(8):
            angle = step * math.pi / 4
            way = (math.cos(angle), math.sin(angle))
            ahead = (ball[0] + way[0] * height * 0.22, ball[1] + way[1] * height * 0.22)
            if not (0.03 * state.size[0] < ahead[0] < 0.97 * state.size[0] and 0.08 * height < ahead[1] < 0.95 * height):
                continue
            worth, chance, parts = self._worth(state, ahead, carry_chance(state, ahead), "dribble")
            fast = chance > 0.93 and way[0] * forward > 0.6
            scale = self.pull("dribble") if worth > 0 else 1.0
            found.append(Decision("sprint" if fast else "dribble", way, worth * scale, 0.06,
                                  "carry into open space" if chance > 0.7 else "carry under pressure", chance, parts))
        return found or [Decision("wait", reason="no option seen")]

    def _defend(self, state):
        ball, height = state.ball, state.size[1]
        if not state.me:
            return [Decision("switch", score=1.0, reason="no controlled player seen")]
        back, danger = -self.attack_direction, self.situation.danger
        lead = (ball[0] + state.ball_velocity[0] * 0.25, ball[1] + state.ball_velocity[1] * 0.25)
        cover = height * (0.12 + 0.06 * danger)
        goal_side = (lead[0] + back * cover, lead[1] + self.advice.get("lean", 0.0) * height)
        mine_gap = dist(state.me, ball)
        nearest = min((dist(p, ball) for p in state.mine), default=mine_gap)
        behind_ball = (state.me[0] - ball[0]) * back > -height * 0.03
        found = [Decision("contain", unit(state.me, goal_side), 0.55 + 0.4 * danger,
                          reason="get goal-side and block the route")]
        if mine_gap < height * 0.17 and behind_ball:
            score = 0.95 * self.pull("press") * self.learned("press")
            found.append(Decision("press", unit(state.me, lead), score, 0.45, "close and goal-side, win the ball",
                                  0.5))
        if mine_gap > height * 0.38 and nearest < mine_gap * 0.6:
            found.append(Decision("switch", score=0.97, reason="a teammate is much closer"))
        if mine_gap > height * 0.35:
            found.append(Decision("sprint", unit(state.me, goal_side), 0.60 + 0.4 * danger, reason="recover position"))
        return found
