"""INTERPRET: follow players from frame to frame, and judge how far the picture can be trusted."""
import math
from collections import deque
from statistics import median


class PlayerTracks:
    """Matches dots between frames to estimate where each player is heading."""

    def __init__(self):
        self.tracks = []  # [x, y, vx, vy, last_seen, number]
        self.numbers = []  # number of each player in the last update, stable while visible
        self.moves = []    # (vx, vy) between the last two frames, for the camera estimate
        self.next_number = 1

    def update(self, points, now, height):
        free = list(self.tracks)
        result, kept, self.moves = [], [], []
        for x, y in points:
            best = None
            for track in free:
                gap = max(now - track[4], 1e-3)
                miss = math.hypot(track[0] + track[2] * gap - x, track[1] + track[3] * gap - y)
                if miss < height * (0.05 + 0.5 * gap) and (best is None or miss < best[0]):
                    best = (miss, track, gap)
            if best:
                _, old, gap = best
                free.remove(old)
                self.moves.append(((x - old[0]) / gap, (y - old[1]) / gap))
                share = min(1.0, gap / 0.2)  # smooth over about a fifth of a second
                vx = old[2] + ((x - old[0]) / gap - old[2]) * share
                vy = old[3] + ((y - old[1]) / gap - old[3]) * share
                top = height * 0.45
                size = math.hypot(vx, vy)
                if size > top:
                    vx, vy = vx * top / size, vy * top / size
                track = [x, y, vx, vy, now, old[5]]
            else:
                track = [x, y, 0.0, 0.0, now, self.next_number]
                self.next_number += 1
            kept.append(track)
            result.append((track[2], track[3]))
        self.numbers = [t[5] for t in kept]
        self.tracks = kept + [t for t in free if now - t[4] < 0.4]
        return result


class Confidence:
    """0 = do not trust the picture, 1 = clear. Low values pause risky commands."""

    def __init__(self):
        self.counts = deque(maxlen=20)
        self.last_ball = None
        self.reasons = []

    def judge(self, scene, ball_ago):
        mine, theirs, height = len(scene.mine), len(scene.theirs), scene.size[1]
        total = mine + theirs
        self.reasons = []
        usual = median(self.counts) if self.counts else total
        self.counts.append(total)

        ball = 1.0 if ball_ago < 0.15 else max(0.0, 1 - ball_ago / 0.8)
        if ball < 0.5:
            self.reasons.append("ball not visible")
        steady = max(0.0, 1 - abs(total - usual) / max(usual, 1))
        if steady < 0.5:
            self.reasons.append("number of players jumps")
        score = 0.45 * ball + 0.25 * min(1.0, total / 6) + 0.30 * steady
        if mine > 11 or theirs > 11:
            score *= 0.4
            self.reasons.append("more than eleven players in one team: colours need calibration")
        if not mine or not theirs:
            score *= 0.7
            self.reasons.append("one team is not visible")
        if scene.ball and self.last_ball and ball_ago < 0.1:
            if math.dist(scene.ball, self.last_ball) > height * 0.5:
                score *= 0.5
                self.reasons.append("ball jumped across the screen")
        if scene.ball:
            self.last_ball = scene.ball
        return round(score, 2)
