"""OBSERVE: find the pitch, players, ball and marker in one live frame.

Colours are not guessed. They come from CONFIG/vision_calibration.json, which
Claude fills by pointing at real players in the current match.
Positions are in a WIDTH-pixel-wide copy of the frame.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

WIDTH = 640
PAINTED_AFTER = 24  # frames without moving on the grass: probably a painted spot, not the ball


@dataclass
class Scene:
    pitch_fraction: float = 0.0
    mine: list = field(default_factory=list)    # [(x, y)] at the players' feet
    theirs: list = field(default_factory=list)
    ball: tuple | None = None
    marker: tuple | None = None                 # my controlled player
    radar_ball: tuple | None = None             # (0..1, 0..1) on the whole pitch
    shift: tuple | None = None                  # pixels the grass moved since the last frame
    size: tuple = (WIDTH, 298)

    @property
    def in_play(self):
        return self.pitch_fraction > 0.35


def shrink(frame):
    height = round(frame.shape[0] * WIDTH / frame.shape[1])
    return cv2.resize(frame, (WIDTH, height), interpolation=cv2.INTER_AREA)


def sample_colour(frame, nx, ny):
    """Median Lab colour of a small patch at a screen fraction."""
    small = shrink(frame)
    height, width = small.shape[:2]
    x, y = int(nx * width), int(ny * height)
    patch = small[max(y - 2, 0):y + 3, max(x - 1, 0):x + 2]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return [float(v) for v in np.median(lab, axis=0)]


def _distance(lab, colours):
    """Per-pixel distance to the nearest calibrated colour. Lightness counts half."""
    if not colours:
        return None
    light, a, b = cv2.split(lab)
    best = None
    for cl, ca, cb in colours:
        dl, da, db = cv2.subtract(light, float(cl)), cv2.subtract(a, float(ca)), cv2.subtract(b, float(cb))
        gap = cv2.multiply(dl, dl, scale=0.25)
        cv2.accumulateSquare(da, gap)
        cv2.accumulateSquare(db, gap)
        best = gap if best is None else cv2.min(best, gap)
    return cv2.sqrt(best)


class Vision:
    def __init__(self, calibration, controls):
        self.calibration = calibration
        self.controls = controls
        self.last_ball = None      # (x, y, frames missed)
        self.last_grey = None
        self.still = []            # white spots followed on the grass: [x, y, frames seen, frames missed]

    def missing(self):
        return [k for k in ("my_kit", "opponent_kit") if not self.calibration.get(k)]

    def _hide_overlay(self, mask):
        """Blank out on-screen buttons, joystick and radar so they are not seen as players."""
        height, width = mask.shape
        for control in self.controls.get("controls", {}).values():
            if control and control.get("x") is not None:
                centre = (int(control["x"] * width), int(control["y"] * height))
                cv2.circle(mask, centre, int(control.get("radius", 0.08) * height), 0, -1)
        for box in self.calibration.get("ignore_boxes", []) + [self.calibration.get("radar_box")]:
            if box:
                x0, y0, x1, y1 = box
                mask[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = 0

    def read(self, frame):
        small = shrink(frame)
        height, width = small.shape[:2]
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        green = cv2.inRange(hsv, (30, 45, 40), (90, 255, 255))
        scene = Scene(pitch_fraction=float(green.mean()) / 255, size=(width, height))
        scene.radar_ball = self._radar(lab)
        if not scene.in_play:
            return scene

        # The pitch with player-sized holes filled in; crowd and boards stay outside it.
        area = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        area = cv2.erode(area, np.ones((3, 3), np.uint8))
        self._hide_overlay(area)

        near = {k: _distance(lab, self.calibration.get(k)) for k in ("my_kit", "opponent_kit", "marker")}
        limit = self.calibration.get("tolerance", 22)
        turf = _distance(lab, self._grass(lab, green, area))
        if near["my_kit"] is not None and near["opponent_kit"] is not None:
            inside = area > 0
            mine = (near["my_kit"] < limit) & (near["my_kit"] < near["opponent_kit"]) & (near["my_kit"] < turf)
            theirs = (near["opponent_kit"] < limit) & ~mine & (near["opponent_kit"] < turf)
            scene.mine = self._players(mine & inside, theirs, height)
            scene.theirs = self._players(theirs & inside, mine, height)
        scene.shift = self._grass_shift(small, area, scene.mine + scene.theirs)
        if near["marker"] is not None:
            scene.marker = self._marker((near["marker"] < limit) & (area > 0), scene.mine, height)
        scene.ball = self._ball(hsv, green, area, scene, height)
        return scene

    def _grass_shift(self, small, area, players):
        """How far the pitch itself moved between two frames, from its lines and stripes.
        Players are blanked out: they often all run the same way."""
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        middle = float(np.median(grey))
        grey[area == 0] = middle
        for x, y in players:
            cv2.rectangle(grey, (int(x) - 9, int(y) - 32), (int(x) + 12, int(y) + 4), middle, -1)
        grey = cv2.resize(grey, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        before, self.last_grey = self.last_grey, grey
        if before is None or before.shape != grey.shape:
            return None
        window = cv2.createHanningWindow(grey.shape[::-1], cv2.CV_32F)
        (dx, dy), trust = cv2.phaseCorrelate(before, grey, window)
        return (dx * 2, dy * 2) if trust > 0.15 and math.hypot(dx, dy) < 20 else None

    def _painted(self, spots, shift):
        """0 to 1 for every spot: how surely it is fixed on the grass."""
        if shift is None:
            self.still = []
            return [0.0] * len(spots)
        followed = [[x + shift[0], y + shift[1], seen, missed + 1] for x, y, seen, missed in self.still if missed < 8]
        result = []
        for spot in spots:
            old = min(followed, key=lambda s: math.hypot(s[0] - spot[0], s[1] - spot[1]), default=None)
            if old and old[3] and math.hypot(old[0] - spot[0], old[1] - spot[1]) < 4:
                # follow slowly: rounding is forgiven, a rolling ball is not
                old[0] += (spot[0] - old[0]) * 0.15
                old[1] += (spot[1] - old[1]) * 0.15
                old[2], old[3] = old[2] + 1, 0
                result.append(min(1.0, old[2] / PAINTED_AFTER))
            else:
                followed.append([spot[0], spot[1], 1, 0])
                result.append(0.0)
        self.still = followed
        return result

    @staticmethod
    def _grass(lab, green, area):
        """The two shades of the mown stripes, measured in every frame."""
        few = lab[::4, ::4]
        turf = few[(green[::4, ::4] > 0) & (area[::4, ::4] > 0)]
        if len(turf) < 50:
            return [[128.0, 100.0, 150.0]]
        middle = np.median(turf[:, 0])
        parts = turf[turf[:, 0] <= middle], turf[turf[:, 0] > middle]
        return [np.median(p, axis=0).tolist() for p in parts if len(p)]

    @staticmethod
    def _players(mask, other_team, height):
        mask = mask.astype(np.uint8) * 255
        # pitch lines and socks are thinner than a shirt
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        players = []
        for i in range(1, count):
            left, top, w, h, size = stats[i]
            if 14 <= size <= 900 and h >= 4 and w < height * 0.16 and h < height * 0.25 and w < h * 3:
                # shorts in my colour under an opponent's shirt are not my player
                above = other_team[max(top - 3, 0):top + 1, left:left + w]
                if above.size and above.any(axis=0).mean() > 0.4:
                    continue
                # the feet are roughly one and a half shirts below the shirt; same-coloured
                # shorts make the patch longer, so its width limits the shirt's height
                shirt = min(h, 1.4 * w)
                players.append((float(centres[i][0]), float(min(top + shirt * 2.4, height - 1))))
        return players

    @staticmethod
    def _marker(mask, mine, height):
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        best = None
        for i in range(1, count):
            if 3 <= stats[i][cv2.CC_STAT_AREA] <= 200:
                mx, my = centres[i]
                for player in mine:
                    gap = abs(player[0] - mx) + abs(player[1] - my) * 0.5
                    if my < player[1] + 4 and gap < height * 0.15 and (best is None or gap < best[0]):
                        best = (gap, player)
        return best[1] if best else None

    def _ball(self, hsv, green, area, scene, height):
        """The ball is a small round white spot with grass around it. Socks have a leg above
        them, lines are long, and the painted spots are usually far from every player."""
        white = cv2.bitwise_and(cv2.inRange(hsv, (0, 0, 150), (180, 75, 255)), area)
        count, _, stats, centres = cv2.connectedComponentsWithStats(white)
        spots = []
        for i in range(1, count):
            x, y, w, h, size = stats[i]
            if not (4 <= size <= 90 and max(w, h) <= height * 0.045 and max(w, h) <= 2 * min(w, h)):
                continue
            cx, cy = float(centres[i][0]), float(centres[i][1])
            x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), x + w + 2, y + h + 2
            box = green[y0:y1, x0:x1] > 0
            ring = np.ones(box.shape, bool)
            ring[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
            above = green[max(y - 4, 0):max(y - 1, 1), x:x + w] > 0
            spots.append((cx, cy, float(box[ring].mean()), float(above.mean()) if above.size else 0.0, w, h, size))
        best, players = None, scene.mine + scene.theirs
        for (cx, cy, ring, above, w, h, size), painted in zip(spots, self._painted(spots, scene.shift)):
            if ring < 0.45 or above < 0.3:
                continue
            near = min((math.hypot(px - cx, py - cy) for px, py in players), default=height)
            score = ring + 0.5 * above + 0.5 * size / (w * h) - 0.15 * abs(w - h) - min(1.4 * near / height, 0.7)
            score -= 0.6 * painted  # still chosen when nothing else is there, as at a free kick
            if self.last_ball:
                bx, by, missed = self.last_ball
                jump = math.hypot(cx - bx, cy - by) / height
                score += 0.8 * (1 - painted) * max(0.0, 1 - jump / (0.10 + 0.05 * missed))
            if best is None or score > best[0]:
                best = (score, (cx, cy))
        if best and best[0] > 0.8:
            self.last_ball = (*best[1], 0)
            return best[1]
        if self.last_ball:
            bx, by, missed = self.last_ball
            self.last_ball = (bx, by, missed + 1) if missed < 12 else None
        return None

    def _radar(self, lab):
        """Ball position on the small map, when that has been calibrated."""
        box, colour = self.calibration.get("radar_box"), self.calibration.get("radar_ball")
        if not box or not colour:
            return None
        height, width = lab.shape[:2]
        x0, y0, x1, y1 = (int(v * s) for v, s in zip(box, (width, height, width, height)))
        gap = _distance(lab[y0:y1, x0:x1], colour)
        if gap is None or gap.size == 0 or gap.min() > 20:
            return None
        ys, xs = np.nonzero(gap <= gap.min() + 4)
        return float(xs.mean() / (x1 - x0)), float(ys.mean() / (y1 - y0))
