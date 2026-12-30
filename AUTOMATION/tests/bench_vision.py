"""Measures the fast vision on drawn pictures that are harder than the unit tests.

Striped grass, pitch lines, penalty spot, white socks, shadows, adverts and video
compression. Still drawings: the real game must be measured separately.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
from perception.vision import Vision, sample_colour  # noqa: E402

W, H = 1280, 596
KITS = {"red v blue": ((40, 40, 200), (190, 70, 30)), "white v blue": ((235, 235, 235), (190, 70, 30)),
        "yellow v black": ((40, 210, 235), (35, 35, 35)), "green v red": ((70, 120, 20), (40, 40, 200))}


def grass(shift):
    image = np.zeros((H, W, 3), np.uint8)
    for x in range(0, W, 80):
        image[:, x:x + 80] = (45, 135, 60) if ((x + shift) // 80) % 2 else (50, 150, 70)
    white = (225, 235, 225)
    cv2.line(image, (640 - shift, 60), (640 - shift, H), white, 3)
    cv2.ellipse(image, (640 - shift, 330), (150, 95), 0, 0, 360, white, 3)
    cv2.circle(image, (640 - shift, 330), 5, white, -1)
    cv2.line(image, (0, 75), (W, 75), white, 3)
    cv2.rectangle(image, (1080 - shift, 170), (1400 - shift, 500), white, 3)
    cv2.circle(image, (1180 - shift, 335), 5, white, -1)
    image[:60] = (90, 60, 50)
    cv2.putText(image, "eFootball   ADVERT   eFootball", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (240, 240, 240), 3)
    return image


def player(image, x, y, kit, stride):
    """x, y are the feet."""
    cv2.ellipse(image, (x + 8, y), (16, 4), 0, 0, 360, (25, 80, 35), -1)
    for side in (-1, 1):
        cv2.line(image, (x, y - 18), (x + side * stride, y - 7), (120, 160, 210), 5)
        cv2.line(image, (x + side * stride, y - 7), (x + side * stride, y), (240, 240, 240), 5)
    cv2.rectangle(image, (x - 7, y - 24), (x + 7, y - 16), (230, 230, 230), -1)
    cv2.rectangle(image, (x - 8, y - 44), (x + 8, y - 24), kit, -1)
    cv2.circle(image, (x, y - 51), 6, (120, 160, 210), -1)


def picture(rng, kits, shift):
    image = grass(shift)
    spots = []
    while len(spots) < 16:
        x, y = int(rng.integers(60, W - 60)), int(rng.integers(140, H - 25))
        if all(abs(x - a) > 34 or abs(y - b) > 62 for a, b in spots):
            spots.append((x, y))
    teams = spots[:8], spots[8:]
    for x, y in sorted(spots, key=lambda p: p[1]):
        player(image, x, y, kits[0] if (x, y) in teams[0] else kits[1], int(rng.integers(3, 9)))
    carrier = spots[int(rng.integers(0, 16))]
    ball = carrier[0] + int(rng.choice([-1, 1])) * int(rng.integers(16, 60)), min(carrier[1] + int(rng.integers(-3, 6)), H - 8)
    cv2.circle(image, ball, 5, (250, 250, 250), -1)
    cv2.circle(image, ball, 2, (120, 120, 120), -1)
    data = cv2.imencode(".jpg", cv2.GaussianBlur(image, (3, 3), 0), [cv2.IMWRITE_JPEG_QUALITY, 55])[1]
    return cv2.imdecode(data, cv2.IMREAD_COLOR), teams, ball


def match(found, truth, limit):
    """(correct, invented) with every true player used once."""
    left, hits = list(truth), 0
    for point in found:
        near = min(left, key=lambda t: math.dist(t, point), default=None)
        if near and math.dist(near, point) < limit:
            left.remove(near)
            hits += 1
    return hits, len(found) - hits


def run(frames=60):
    result = {}
    for name, kits in KITS.items():
        rng = np.random.default_rng(7)
        vision, seen, invented, balls, wrong_ball = None, 0, 0, 0, 0
        for i in range(frames):
            image, teams, ball = picture(rng, kits, int(rng.integers(0, 300)))
            if vision is None:
                points = [[(x / W, (y - 34) / H) for x, y in team[:4]] for team in teams]
                vision = Vision({"tolerance": 22, "my_kit": [sample_colour(image, *p) for p in points[0]],
                                 "opponent_kit": [sample_colour(image, *p) for p in points[1]]}, {})
            vision.last_ball = None  # the pictures are unrelated, so no memory between them
            scene = vision.read(image)
            for found, truth in ((scene.mine, teams[0]), (scene.theirs, teams[1])):
                good, bad = match([(x * 2, y * 2) for x, y in found], truth, 30)
                seen, invented = seen + good, invented + bad
            if scene.ball:
                close = math.dist((scene.ball[0] * 2, scene.ball[1] * 2), ball) < 14
                balls, wrong_ball = balls + close, wrong_ball + (not close)
        result[name] = {"players_found": round(seen / (16 * frames), 2),
                        "invented_players_per_frame": round(invented / frames, 1),
                        "ball_right": round(balls / frames, 2), "ball_wrong": round(wrong_ball / frames, 2)}
    return result


def clip(seed, frames=150):
    """A moving picture: the camera follows a ball that is carried and passed."""
    rng = np.random.default_rng(seed)
    men = [[float(rng.integers(100, 1500)), float(rng.integers(150, H - 30)), 0.0, 0.0] for _ in range(16)]
    owner, shift, target, vision, scores = 0, 200.0, None, None, []
    ball = [men[0][0] + 18, men[0][1]]
    pans = []
    for i in range(frames):
        for man in men:
            if rng.random() < 0.03 or i == 0:
                man[2], man[3] = rng.normal(1.5, 2.5), rng.normal(0, 1.5)  # both teams drift the same way
            man[0] = min(max(man[0] + man[2], 60), 1800)
            man[1] = min(max(man[1] + man[3], 140), H - 25)
        if target is None:
            ball = [men[owner][0] + 18, men[owner][1]]
            if rng.random() < 0.02:
                target = int(rng.integers(0, 16))
        else:
            gap = math.dist(ball, men[target][:2])
            step = min(1.0, 11 / max(gap, 1))
            ball = [b + (m - b) * step for b, m in zip(ball, men[target])]
            if gap < 14:
                owner, target = target, None
        old = shift
        shift += (ball[0] - 640 - shift) * 0.08
        image = grass(round(shift))
        for n in sorted(range(16), key=lambda k: men[k][1]):
            player(image, round(men[n][0]) - round(shift), round(men[n][1]), KITS["red v blue"][n % 2], 4 + (i // 4 + n) % 5)
        spot = round(ball[0]) - round(shift), min(round(ball[1]) + 2, H - 8)
        cv2.circle(image, spot, 5, (250, 250, 250), -1)
        cv2.circle(image, spot, 2, (120, 120, 120), -1)
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)
        if vision is None:
            sample = np.zeros((H, W, 3), np.uint8)
            kits = []
            for kit in KITS["red v blue"]:
                sample[:] = kit
                kits.append([sample_colour(sample, .5, .5)])
            vision = Vision({"tolerance": 22, "my_kit": kits[0], "opponent_kit": kits[1]}, {})
        scene = vision.read(image)
        right = scene.ball is not None and math.dist((scene.ball[0] * 2, scene.ball[1] * 2), spot) < 14
        scores.append((right, scene.ball is None))
        if i and scene.shift:
            pans.append(abs(scene.shift[0] * 2 + (round(shift) - round(old))))
    longest = run_length = 0
    for right, missing in scores:
        run_length = 0 if right or missing else run_length + 1
        longest = max(longest, run_length)
    return (sum(r for r, _ in scores) / frames, sum(not r and not m for r, m in scores) / frames, longest / 30,
            float(np.mean(pans)) if pans else 99.0, len(pans) / (frames - 1))


def clips(count=8):
    rows = np.array([clip(seed) for seed in range(count)])
    return {"ball_right": round(rows[:, 0].mean(), 2), "ball_wrong": round(rows[:, 1].mean(), 2),
            "longest_wrong_s": round(rows[:, 2].max(), 1), "camera_error_px": round(rows[:, 3].mean(), 1),
            "camera_seen": round(rows[:, 4].mean(), 2)}


if __name__ == "__main__":
    print("moving picture", json.dumps(clips()))
    for kit, numbers in run().items():
        print(kit, json.dumps(numbers))
