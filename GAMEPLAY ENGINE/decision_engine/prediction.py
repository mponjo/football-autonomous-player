"""PREDICT: who reaches a place first, and what holding the ball there is worth.

The ideas come from published football analytics: pitch control (arrival times)
and expected possession value. The numbers below are ASSUMPTIONS chosen by
reasoning, not measurements of eFootball. Real results correct them through
DecisionEngine.learned(), which compares predictions with outcomes.
"""
import math

import numpy as np

# Units: screen heights and seconds.
RUN_SPEED = 0.28
BALL_SPEED = 0.75
DRIBBLE_SPEED = 0.24
REACTION = 0.20
REACH = 0.03                 # a player covers this much without moving
SCREEN_TO_PITCH = 0.27       # one screen height as a share of the pitch length
PITCH_M = (105.0, 68.0)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def arrival(points, players, speeds, height):
    """Seconds until the first of these players reaches each point."""
    points = np.atleast_2d(np.asarray(points, float))
    if not len(players):
        return np.full(len(points), 9.0)
    players = np.asarray(players, float)
    speeds = np.asarray(speeds, float) if len(speeds) == len(players) else np.zeros_like(players)
    start = players + speeds * REACTION
    gap = np.linalg.norm(points[:, None] - start[None], axis=2) / height
    return (REACTION + np.maximum(gap - REACH, 0) / RUN_SPEED).min(axis=1)


def lane_clearance(start, end, opponents):
    """Smallest distance from any opponent to the straight line start-end."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    squared = dx * dx + dy * dy or 1.0
    best = 999.0
    for ox, oy in opponents:
        t = max(0.0, min(1.0, ((ox - start[0]) * dx + (oy - start[1]) * dy) / squared))
        best = min(best, math.hypot(ox - start[0] - t * dx, oy - start[1] - t * dy))
    return best


def pass_chance(state, target, receiver):
    """Probability that a pass from the ball to target reaches player number `receiver`."""
    height = state.size[1]
    start, end = np.asarray(state.ball, float), np.asarray(target, float)
    travel = np.linalg.norm(end - start) / height / BALL_SPEED
    steps = np.linspace(0.12, 1.0, 9)
    points = start + (end - start) * steps[:, None]
    theirs = arrival(points, state.theirs, state.theirs_vel, height)
    lane = float((1 - sigmoid((steps * travel - theirs) / 0.12))[:-1].min())
    if lane_clearance(state.ball, target, state.theirs) < height * 0.035:
        lane *= 0.15  # someone is standing in the way
    speed = [state.mine_vel[receiver]] if len(state.mine_vel) == len(state.mine) else []
    mine = arrival([target], [state.mine[receiver]], speed, height)[0]
    return lane * float(sigmoid((theirs[-1] - max(mine, travel)) / 0.18))


def carry_chance(state, target):
    """Probability of still having the ball after running to target."""
    height = state.size[1]
    seconds = math.dist(state.ball, target) / height / DRIBBLE_SPEED
    theirs = arrival([target], state.theirs, state.theirs_vel, height)[0]
    tight = max(0.0, 1 - state.pressure / (height * 0.16))
    return float(sigmoid((theirs - seconds) / 0.25)) * (1 - 0.30 * tight)


def pitch_place(state, point, forward):
    """(progress, lateral) of a screen point. Without the radar, midfield is assumed."""
    height = state.size[1]
    base = 0.5 if state.progress is None else state.progress
    side = point[1] / height if state.lateral is None else (
        state.lateral + (point[1] - state.ball[1]) / height * SCREEN_TO_PITCH * PITCH_M[0] / PITCH_M[1])
    along = base + (point[0] - state.ball[0]) * forward / height * SCREEN_TO_PITCH
    return min(max(along, 0.0), 1.0), min(max(side, 0.0), 1.0)


def possession_value(progress, lateral):
    """Rough chance of a goal from having the ball here. Central and advanced is worth more."""
    central = 1 - 0.35 * min(1.0, abs(lateral - 0.5) * 2) * progress
    return (0.01 + 0.09 * progress ** 2.5) * central


def loss_cost(progress, lateral):
    """Rough chance of conceding after losing the ball here."""
    return possession_value(1 - progress, lateral)


def shot_value(progress, lateral, clearance):
    """Rough chance of scoring. Distance and angle dominate; clearance is 0 blocked .. 1 open."""
    ahead, wide = (1 - progress) * PITCH_M[0], abs(lateral - 0.5) * PITCH_M[1]
    distance = math.hypot(ahead, wide)
    angle = ahead / distance if distance > 0.5 else 1.0
    return 0.75 * math.exp(-distance / 7.5) * (0.35 + 0.65 * angle) * (0.35 + 0.65 * clearance)
