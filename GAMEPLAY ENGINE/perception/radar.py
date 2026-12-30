"""Reads the small map and the words on the buttons.

The map shows all players, the ball (yellow) and my controlled player (cyan) whatever the camera
does. The words on the buttons say who has the ball: Pass/Dash is my team, Switch/Tackle is theirs.
Pitch positions are in metres: x 0..105 from the left goal, y 0..68 from the far touchline.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

BOX = (0.4428, 0.8046, 0.5578, 0.9470)      # touchlines of the map, fractions of the screen
LENGTH, WIDTH = 105.0, 68.0
SIZE = 1280                                  # pictures are read at this width
WORDS = Path(__file__).with_name("words")
SPOTS = {"pass": (0.773, 0.822), "through": (0.799, 0.599), "shoot": (0.904, 0.544), "dash": (0.896, 0.804)}


@dataclass
class View:
    phase: str = "none"                      # none, attack, defend, other (buttons shown, words unknown)
    words: dict = field(default_factory=dict)
    me: tuple | None = None
    ball: tuple | None = None
    mine: list = field(default_factory=list)
    theirs: list = field(default_factory=list)
    coming: bool = False
    apart: float = 0.0                       # metres between my player and the ball, in attack
    body: tuple | None = None                # my player's own mark

    @property
    def can_shoot(self):
        return self.words.get("shoot") == "shoot"


def _disc(r0, r1, n=17):
    y, x = np.mgrid[:n, :n] - n // 2
    d = np.hypot(x, y)
    return ((d >= r0) & (d < r1)).astype(np.float32)


RING, OUT, CORE = _disc(5.2, 7.6), _disc(9.5, 11.5, 25), _disc(0, 3.6)


def _eighths(ring):
    n = ring.shape[0]
    y, x = np.mgrid[:n, :n] - n // 2
    a = np.floor((np.arctan2(y, x) + np.pi) / (np.pi / 4)).astype(int) % 8
    return [ring * (a == k) / (ring * (a == k)).sum() for k in range(8)]


SECTORS, OUTSIDE = _eighths(RING), np.stack(_eighths(OUT))


def _marks():
    """The ball mark is a dot with four arcs around it, my player's mark is a ring. Both are found as a whole."""
    y, x = np.mgrid[:25, :25] - 12
    d, turn = np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 90
    arcs, dot = (d >= 7.5) & (d < 11) & (abs(turn - 45) < 30), d < 3.2
    empty = ((d >= 4.5) & (d < 6.8)) | ((d >= 12) & (d < 12.4))
    ball = 0.65 * arcs / arcs.sum() + 0.35 * dot / dot.sum() - 0.5 * empty / empty.sum()
    ring, out = (d >= 5.5) & (d < 10.5), (d >= 11.5) & (d < 12.5)
    return ball.astype(np.float32), (ring / ring.sum() - 0.4 * out / out.sum()).astype(np.float32)


BALL, ME = _marks()
GRASS = 90                                   # a dot has pitch on at least three of its eight sides


def load_words():
    return {f.stem: cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in WORDS.glob("*.png")}


def normal(frame):
    return frame if frame.shape[1] == SIZE else cv2.resize(frame, (SIZE, round(frame.shape[0] * SIZE / frame.shape[1])), interpolation=cv2.INTER_AREA)


def word_patch(frame, spot, dx=34, dy=20):
    """The white letters of one button."""
    h, w = frame.shape[:2]
    x, y = int(SPOTS[spot][0] * w), int(SPOTS[spot][1] * h)
    p = frame[y - dy:y + dy, x - dx:x + dx]
    return cv2.inRange(cv2.cvtColor(p, cv2.COLOR_BGR2HSV), (0, 0, 175), (180, 70, 255))


class Radar:
    def __init__(self, mine_colour=None, theirs_colour=None):
        self.words = load_words()             # names look like "pass.switch": spot, then word
        self.mine_colour, self.theirs_colour = mine_colour, theirs_colour

    def read_words(self, frame):
        out = {}
        for spot in SPOTS:
            p = word_patch(frame, spot, 38, 23)
            best, name = 0.62, None
            for key, t in self.words.items():
                s, word = key.split(".")
                if s == spot:
                    v = float(cv2.matchTemplate(p, t, cv2.TM_CCOEFF_NORMED).max())
                    if v > best:
                        best, name = v, word.rstrip("0123456789")
            if name:
                out[spot] = name
        return out

    def dots(self, frame):
        """[(x, y, centre colour)] in metres, plus the map picture at twice its size."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = BOX[0] * w, BOX[1] * h, BOX[2] * w, BOX[3] * h
        pad = 8
        crop = frame[int(y0) - pad:int(y1) + pad, int(x0) - pad:int(x1) + pad]
        big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        def metres(px, py):
            return ((px / 2 + int(x0) - pad - x0) / (x1 - x0) * LENGTH, (py / 2 + int(y0) - pad - y0) / (y1 - y0) * WIDTH)
        white = big.min(axis=2).astype(np.float32)
        weakest = np.min([cv2.filter2D(white, -1, s) for s in SECTORS], axis=0)
        around = cv2.filter2D(white, -1, OUT / OUT.sum())
        score = weakest - 0.35 * around
        found = []
        core = cv2.filter2D(big.astype(np.float32), -1, CORE / CORE.sum())
        field = cv2.copyMakeBorder(white, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
        for _ in range(45):
            _, v, _, (x, y) = cv2.minMaxLoc(score)
            if v < 70:
                break
            cv2.circle(score, (x, y), 7, -999, -1)
            sides = (OUTSIDE * field[y:y + 25, x:x + 25]).sum(axis=(1, 2))
            if np.sort(sides)[2] > GRASS:     # the body of a player in white behind the see-through map
                continue
            found.append((*metres(x, y), core[y, x].copy()))
        return found, big, metres

    @staticmethod
    def _mark(hsv, low, high, metres, shape, least):
        """Centre of the place that looks most like the whole mark, and how much it does."""
        like = cv2.filter2D(cv2.inRange(hsv, low, high).astype(np.float32) / 255, -1, shape)
        (ax, ay), (bx, by) = metres(0, 0), metres(1, 1)      # only on the map itself: the big ring on the grass is not a mark
        x, y = ax + np.arange(like.shape[1]) * (bx - ax), ay + np.arange(like.shape[0]) * (by - ay)
        for _ in range(6):
            _, v, _, at = cv2.minMaxLoc(like)
            if -2 < y[at[1]] < WIDTH + 2 and -2 < x[at[0]] < LENGTH + 2:
                break
            cv2.circle(like, at, 16, -1, -1)
            v = -1
        return metres(*at) if v >= least else None

    @staticmethod
    def _my_mark(hsv, metres, ball):
        """The cyan ring. Turquoise shirts behind the map and teammates' dots have nearly the same colour."""
        mask = cv2.inRange(hsv, (78, 90, 140), (104, 255, 255))
        bright = cv2.inRange(hsv, (82, 140, 190), (104, 255, 255))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):                 # a body in the shade: large and dull, while the ring is bright
            if st[i][2] > 32 or st[i][3] > 32:
                mask[(lab == i) & (bright == 0)] = 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(bright)
        h, w = mask.shape
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if bw > 32 or bh > 32 or (area > 60 and (x < 2 or y < 2 or x + bw > w - 2 or y + bh > h - 2)):      # larger than a ring: a player's body
                mask[cv2.dilate((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
        like = cv2.filter2D(mask.astype(np.float32) / 255, -1, ME)
        near = None
        for _ in range(6):
            _, v, _, at = cv2.minMaxLoc(like)
            p = metres(*at)
            if v < 0.1:
                break
            if -2 < p[0] < LENGTH + 2 and -2 < p[1] < WIDTH + 2:
                if v >= 0.5:                  # the whole ring is in sight
                    return p
                far = np.hypot(p[0] - ball[0], p[1] - ball[1]) if ball else 99
                if near is None and (far < 2 or far < 5 and v >= 0.3):      # a weak one further away is a teammate's dot
                    near = p                  # partly under the ball mark
            cv2.circle(like, at, 12, -1, -1)
        return near or ball

    def read(self, frame):
        frame = normal(frame)
        v = View(words=self.read_words(frame))
        kinds = set(v.words.values())
        if kinds & {"switch", "tackle", "press", "matchup"}:
            v.phase = "defend"
        elif kinds & {"pass", "dash", "clear", "shoot", "through"}:
            v.phase = "attack"
        else:
            return v
        found, big, metres = self.dots(frame)
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        v.ball = self._mark(hsv, (18, 110, 150), (38, 255, 255), metres, BALL, 0.24)
        v.me = self._my_mark(hsv, metres, v.ball)
        if v.phase == "attack":               # both marks lie on the player with the ball
            apart = v.me and v.ball and np.hypot(v.me[0] - v.ball[0], v.me[1] - v.ball[1]) > 4.5
            v.coming = bool(apart)            # a pass is on its way to my player
            v.body = v.me
            v.apart = float(np.hypot(v.me[0] - v.ball[0], v.me[1] - v.ball[1])) if v.me and v.ball else 0.0
        if v.phase == "attack" and not v.coming:
            v.me = v.ball = v.ball or v.me
        if self.mine_colour is not None:
            paint = cv2.dilate(cv2.inRange(hsv, (15, 90, 130), (40, 255, 255)), np.ones((3, 3), np.uint8))
            (ax, ay), (bx, by) = metres(0, 0), metres(1, 1)
            for x, y, c in found:
                if v.ball and np.hypot(x - v.ball[0], y - v.ball[1]) < 6:      # the yellow mark colours him: look at the clean part only
                    px, py = round((x - ax) / (bx - ax)), round((y - ay) / (by - ay))
                    yy, xx = np.mgrid[max(0, py - 4):py + 5, max(0, px - 4):px + 5]
                    ok = (yy < big.shape[0]) & (xx < big.shape[1]) & (np.hypot(yy - py, xx - px) < 4)
                    yy, xx = yy[ok], xx[ok]
                    clean = paint[yy, xx] == 0
                    c = big[yy[clean], xx[clean]].mean(axis=0) if clean.sum() >= 8 else self.theirs_colour
                if not (-1.5 < x < LENGTH + 1.5 and -1.5 < y < WIDTH + 1.5) or (v.phase == "attack" and v.ball and np.hypot(x - v.ball[0], y - v.ball[1]) < 2.2):
                    continue                  # pitch lines behind the map, or the player under the ball mark
                mine = np.linalg.norm(c - self.mine_colour) < np.linalg.norm(c - self.theirs_colour)
                (v.mine if mine else v.theirs).append((x, y))
        return v

    def learn_teams(self, frames):
        """Find the two dot colours. Which one is mine is settled by vote()."""
        cores = []
        for f in map(normal, frames):
            cores += [c for _, _, c in self.dots(f)[0]]
        if len(cores) < 60:
            return False
        data = np.array(cores, np.float32)
        _, labels, mid = cv2.kmeans(data, 2, None, (3, 50, 0.5), 5, cv2.KMEANS_PP_CENTERS)
        share = np.bincount(labels.ravel(), minlength=2) / len(labels)
        if share.min() < 0.25 or np.linalg.norm(mid[0] - mid[1]) < 40:
            return False
        self.mine_colour, self.theirs_colour = mid
        if sum(self.vote(f) for f in map(normal, frames)) < 0:
            self.swap()
        return True

    def swap(self):
        self.mine_colour, self.theirs_colour = self.theirs_colour, self.mine_colour

    def vote(self, frame):
        """1 when the shirt under my marker looks like my dots, -1 when like the other team, 0 unknown."""
        s = self.shirt(frame)
        if s is None:
            return 0
        a, b = (float(np.abs(s.mean(axis=0) - m).sum()) for m in (self.mine_colour, self.theirs_colour))
        return 0 if abs(a - b) < 30 else 1 if a < b else -1

    @staticmethod
    def marker(frame):
        """Point of the filled cyan triangle over my player, in pixels."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (86, 150, 190), (98, 255, 255))
        h, w = m.shape
        m[:int(0.19 * h)] = 0
        m[int(0.78 * h):] = 0
        n, lab, st, c = cv2.connectedComponentsWithStats(m)

        def arrow(i):
            """Wide at the top, one point at the bottom, the same on both sides. Advertising boards and shirts are not."""
            x, y, bw, bh = st[i][:4]
            rows = (lab[y:y + bh, x:x + bw] == i).sum(axis=1)
            third = max(1, bh // 3)
            return (rows[:third].max() >= 0.8 * bw and rows[-1] <= 0.4 * bw and rows[-third:].mean() < 0.55 * rows[:third].mean()
                    and 0.42 <= st[i][4] / (bw * bh) <= 0.8 and abs(c[i][0] - (x + (bw - 1) / 2)) < 0.12 * bw)
        good = [i for i in range(1, n) if 25 <= st[i][4] <= 160 and 7 <= st[i][2] <= 18 and 6 <= st[i][3] <= 16 and arrow(i)]
        return tuple(c[max(good, key=lambda i: st[i][4])]) if good else None

    def shirt(self, frame):
        """Colours of the shirt under the marker."""
        p = self.marker(frame)
        if not p:
            return None
        x, y = int(p[0]), int(p[1])
        s = frame[y + 15:y + 32, max(0, x - 5):x + 6].reshape(-1, 3).astype(np.float32)
        g = s[(s[:, 1] < s[:, 2] + 12) | (s[:, 1] < s[:, 0] + 12)]          # without grass
        return g if len(g) > 15 else None
