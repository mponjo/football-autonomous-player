"""INTERPRET: turn single frames into a steady picture of what is happening."""
import math
import time
from dataclasses import dataclass, field
from statistics import median

from perception.tracking import Confidence, PlayerTracks


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class GameState:
    phase: str = "not_playing"   # not_playing, unknown, attack, defend, loose
    ball: tuple | None = None
    ball_seen_ago: float = 99.0
    ball_velocity: tuple = (0.0, 0.0)
    me: tuple | None = None      # the player I control
    mine: list = field(default_factory=list)
    theirs: list = field(default_factory=list)
    mine_vel: list = field(default_factory=list)    # same order as mine
    theirs_vel: list = field(default_factory=list)
    progress: float | None = None  # 0 my goal .. 1 their goal, from the radar only
    lateral: float | None = None   # 0..1 across the pitch, from the radar only
    pressure: float = 999.0        # distance from the ball to the nearest opponent
    possession_age: float = 99.0   # seconds since the ball changed teams
    confidence: float = 1.0        # how far the picture can be trusted
    doubts: list = field(default_factory=list)
    holder_number: int | None = None  # my player on the ball, stable from frame to frame
    camera: tuple = (0.0, 0.0)        # how far the picture has moved since the start
    size: tuple = (640, 298)


class StateTracker:
    """Smooths possession so one bad frame does not flip attack and defence."""

    def __init__(self, attack_direction=1):
        self.attack_direction = attack_direction  # 1 = to the right, -1 = to the left
        self.ball = None
        self.ball_time = 0.0
        self.velocity = (0.0, 0.0)
        self.owner = 0.0           # -1 theirs .. +1 mine
        self.holder = None
        self.holder_since = 0.0
        self.mine, self.theirs = PlayerTracks(), PlayerTracks()
        self.confidence = Confidence()
        self.pan = (0.0, 0.0)      # camera movement per second, in the picture
        self.camera = (0.0, 0.0)
        self.last_time = None

    def _follow_camera(self, now, shift):
        """The grass shows the camera movement. Without it the players' median movement is used;
        with few players even that is a guess, so then no movement is assumed."""
        moves = self.mine.moves + self.theirs.moves
        seen = (median(m[0] for m in moves), median(m[1] for m in moves)) if len(moves) >= 5 else (0.0, 0.0)
        if shift and self.last_time is not None and 0 < now - self.last_time < 0.5:
            seen = tuple(s / (now - self.last_time) for s in shift)
        self.pan = tuple(old + (new - old) * 0.3 for old, new in zip(self.pan, seen))
        if self.last_time is not None and now - self.last_time < 0.5:
            self.camera = tuple(c + p * (now - self.last_time) for c, p in zip(self.camera, seen))
        self.last_time = now

    def _without_camera(self, speeds):
        return [(vx - self.pan[0], vy - self.pan[1]) for vx, vy in speeds]

    def update(self, scene, now=None):
        now = time.time() if now is None else now
        height = scene.size[1]
        if not scene.in_play:
            self.owner, self.holder = 0.0, None
            return GameState(size=scene.size)

        if scene.ball:
            gap = now - self.ball_time
            if self.ball and 0 < gap < 0.5:
                fresh = tuple((b - a) / gap for a, b in zip(self.ball, scene.ball))
                self.velocity = tuple(old + (new - old) * 0.5 for old, new in zip(self.velocity, fresh))
            else:
                self.velocity = (0.0, 0.0)
            self.ball, self.ball_time = scene.ball, now
        ago = now - self.ball_time
        ball = self.ball if ago < 0.8 else None

        mine_vel = self.mine.update(scene.mine, now, height)
        theirs_vel = self.theirs.update(scene.theirs, now, height)
        self._follow_camera(now, scene.shift)
        state = GameState(
            phase="unknown", ball=ball, ball_seen_ago=ago, camera=self.camera,
            ball_velocity=self._without_camera([self.velocity])[0],
            mine=scene.mine, theirs=scene.theirs, size=scene.size,
            mine_vel=self._without_camera(mine_vel), theirs_vel=self._without_camera(theirs_vel),
            confidence=self.confidence.judge(scene, ago), doubts=self.confidence.reasons,
        )
        if scene.radar_ball:
            x, y = scene.radar_ball
            state.progress = x if self.attack_direction > 0 else 1 - x
            state.lateral = y
        if ball and (scene.mine or scene.theirs):
            to_mine = min((dist(ball, p) for p in scene.mine), default=999.0)
            to_theirs = min((dist(ball, p) for p in scene.theirs), default=999.0)
            state.pressure = to_theirs
            reach = height * 0.10
            if to_mine <= min(reach, to_theirs):
                nearest = min(range(len(scene.mine)), key=lambda i: dist(ball, scene.mine[i]))
                state.holder_number = self.mine.numbers[nearest]
            if min(to_mine, to_theirs) > reach:
                vote = 0.0
            else:
                vote = 1.0 if to_mine <= to_theirs else -1.0
            self.owner += (vote - self.owner) * 0.35
            state.phase = "attack" if self.owner > 0.25 else "defend" if self.owner < -0.25 else "loose"
            if state.phase != "loose" and state.phase != self.holder:
                # the first possession seen after a break is not a ball just won
                self.holder_since = now if self.holder else now - 99
                self.holder = state.phase
            state.possession_age = now - self.holder_since
        state.me = scene.marker or (
            min(scene.mine, key=lambda p: dist(p, ball)) if ball and scene.mine else None
        )
        return state
