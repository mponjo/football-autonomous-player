"""Learns football from the recorded matches: from every pass and every run with the ball, theirs and ours.

python playbook.py       study LOGS/trace, compare both teams, write LOGS/playbook.json
"""
import json
import math
import statistics as st
import sys

import numpy as np

from match_review import ROOT, TRACES, load

BOOK = ROOT / "LOGS" / "playbook.json"
NAMES = ("lane", "marked", "pressure", "far", "forward", "turn")


def lane(a, b, others):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy or 1
    best = 12.0
    for o in others:
        t = ((o[0] - a[0]) * dx + (o[1] - a[1]) * dy) / n
        if 0.05 < t < 1.1:
            best = min(best, math.dist(o, (a[0] + t * dx, a[1] + t * dy)))
    return best


def angle(a, b):
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def features(ball, to, others, side, heading=None):
    """The same numbers for a pass of either team. side: 1 = the passing team attacks towards x = 105."""
    way = (to[0] - ball[0], to[1] - ball[1])
    return [min(lane(ball, to, others), 12), min(min((math.dist(o, to) for o in others), default=12), 12),
            min(min((math.dist(o, ball) for o in others), default=12), 12), math.hypot(*way) / 10, way[0] * side / 10,
            angle(heading, way) / 90 if heading and math.hypot(*heading) > 0.3 else 0.5]


def moments_at(rows, who):
    """Every pass of one team with the whole situation: [(row at the kick, movement of the ball before it, where it went, kept)]."""
    at = []
    moments(rows, at)
    return [a[1:] for a in at if a[0] == who]


def moments(rows, at=None):
    """-> passes [(who, features, arrived)], carries [(who, speed, turn in 0.4 s, pressure)], seconds on the ball [(who, s)]."""
    rows = [r for r in rows if "a" in r and len(r["o"]) > 6 and len(r["m"]) > 6]
    passes, carries, holds = [], [], []
    i, since = 6, None
    while i < len(rows) - 16:
        r = rows[i]
        who = "us" if r["p"] == "attack" else "them"
        side = r["s"] if who == "us" else -r["s"]
        others = r["o"] if who == "us" else r["m"] + [r["me"]]
        a, c = rows[i - 4], rows[i + 4]
        if not (0.25 < r["t"] - a["t"] < 0.8 and 0.25 < c["t"] - r["t"] < 0.8) or a["p"] != r["p"]:
            since = None
            i += 1
            continue
        before = (r["b"][0] - a["b"][0], r["b"][1] - a["b"][1])
        after = (c["b"][0] - r["b"][0], c["b"][1] - r["b"][1])
        v0, v1 = math.hypot(*before) / (r["t"] - a["t"]), math.hypot(*after) / (c["t"] - r["t"])
        since = since or r["t"]
        if v1 > 11 and v0 < 9:                                    # the ball leaves his foot
            j = i + 4
            while j < len(rows) - 6 and rows[j + 1]["t"] - r["t"] < 3 and math.dist(rows[j]["b"], rows[min(j + 2, len(rows) - 1)]["b"]) / max(0.05, rows[min(j + 2, len(rows) - 1)]["t"] - rows[j]["t"]) > 7:
                j += 1
            to = rows[j]["b"]
            later = [q for q in rows[j:j + 14] if 0.3 < q["t"] - rows[j]["t"] < 1.2]
            if math.dist(r["b"], to) > 5 and later:
                kept = sum(q["p"] == r["p"] for q in later) > len(later) / 2
                # aim: where the ball was going, not where it was cut off
                aim = to
                if not kept:
                    n = math.hypot(*after) or 1
                    team = r["m"] if who == "us" else r["o"]
                    ahead = [m for m in team if math.dist(m, r["b"]) > 5 and angle(after, (m[0] - r["b"][0], m[1] - r["b"][1])) < 16]
                    aim = min(ahead, key=lambda m: math.dist(m, r["b"]), default=(r["b"][0] + after[0] / n * 15, r["b"][1] + after[1] / n * 15))
                passes.append((who, features(r["b"], aim, others, side, before), int(kept)))
                if at is not None:
                    at.append((who, r, before, aim, kept))
                holds.append((who, r["t"] - since))
            since, i = None, j + 1
            continue
        if v0 > 1.5 and v1 > 1.5 and max(v0, v1) < 9.5:
            carries.append((who, v1, angle(before, after), min((math.dist(o, r["b"]) for o in others), default=20)))
        i += 1
    return passes, carries, holds


def fit(x, y, steps=1500, keep=0.02):
    """Plain logistic regression on scaled numbers."""
    x, y = np.array(x, float), np.array(y, float)
    mid, wide = x.mean(0), x.std(0) + 1e-6
    z, w, b = (x - mid) / wide, np.zeros(x.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        w -= 0.3 * (z.T @ (p - y) / len(y) + keep * w)
        b -= 0.3 * (p - y).mean()
    return mid, wide, w, b


def ranked(p, y):
    """Chance that an arrived pass was rated above a lost one: 0.5 is guessing, 1 is perfect."""
    good, bad = [a for a, k in zip(p, y) if k], [a for a, k in zip(p, y) if not k]
    return sum((g > b) + 0.5 * (g == b) for g in good for b in bad) / max(1, len(good) * len(bad))


def study():
    passes, carries, holds = [], [], []
    for f in sorted(TRACES.glob("*.jsonl"))[-40:]:                # the newest forty matches
        p, c, h = moments(load(f))
        passes += p
        carries += c
        holds += h
    for f in sorted((ROOT / "LOGS" / "watched").glob("ai_*.jsonl"))[-40:]:      # matches in which the game's own AI played my team
        p, c, h = moments(load(f))
        name = {"us": "ai", "them": "them"}
        passes += [(name[q[0]], *q[1:]) for q in p]
        carries += [(name[q[0]], *q[1:]) for q in c]
        holds += [(name[q[0]], *q[1:]) for q in h]
    return passes, carries, holds


def main():
    passes, carries, holds = study()
    book = {}
    print("              passes  arrive  length  forward  marked  pressure  turn before | on the ball  speed  sharp turns  pressed turns")
    mid = (lambda v: st.median(v) if v else 0)
    for who in ("them", "us", "ai"):
        p, c, h = [q for q in passes if q[0] == who], [q for q in carries if q[0] == who], [q[1] for q in holds if q[0] == who]
        f = [q[1] for q in p if q[2]]
        near = [q for q in c if q[3] < 4]
        book[who] = {"passes": len(p), "arrive": sum(q[2] for q in p) / max(1, len(p)), "length": 10 * mid([q[3] for q in f]), "forward": 10 * mid([q[4] for q in f]),
                     "marked": mid([q[1] for q in f]), "pressure": mid([q[2] for q in f]), "turn": 90 * mid([q[5] for q in f]), "hold": mid(h),
                     "speed": mid([q[1] for q in c]), "sharp": sum(q[2] > 60 for q in c) / max(1, len(c)), "sharp_pressed": sum(q[2] > 60 for q in near) / max(1, len(near))}
        b = book[who]
        print(f"{who:12} {b['passes']:7} {100 * b['arrive']:6.0f}% {b['length']:6.0f} m {b['forward']:6.1f} m {b['marked']:6.1f} m {b['pressure']:7.1f} m {b['turn']:9.0f} deg | {b['hold']:8.1f} s {b['speed']:6.1f} {100 * b['sharp']:10.0f}% {100 * b['sharp_pressed']:12.0f}%")
    x, y = [q[1] for q in passes], [q[2] for q in passes]
    if len(y) > 60 and 10 < sum(y) < len(y) - 10:
        rng = np.random.default_rng(1)
        part = rng.integers(0, 6, len(y))
        guess = np.zeros(len(y))
        for k in range(6):                                        # judged only on passes it has not studied
            m, s, w, b = fit([a for a, q in zip(x, part) if q != k], [a for a, q in zip(y, part) if q != k])
            guess[part == k] = ((np.array(x)[part == k] - m) / s) @ w + b
        old = [0.6 * min(max(a[0] - 1.6 * a[3] * 0.7, 0), 6) / 6 + 0.4 * min(a[1], 8) / 8 for a in x]
        m, s, w, b = fit(x, y)
        book["pass"] = {"mid": m.tolist(), "wide": s.tolist(), "weights": w.tolist(), "base": float(b), "studied": len(y), "skill": ranked(guess, y), "old_skill": ranked(old, y)}
        print(f"\nlearned from {len(y)} passes: tells good from lost ones {book['pass']['skill']:.2f}, my hand-made rule {book['pass']['old_skill']:.2f} (0.5 = guessing)")
        print("  what makes a pass arrive:", ", ".join(f"{n} {v:+.2f}" for n, v in zip(NAMES, w)))
    from attack_lessons import GOAL, attacks
    shots = [a["path"][a["shot"]] for f in sorted(TRACES.glob("*.jsonl"))[-40:] for a in attacks(load(f)) if a["who"] == "them" and a["shot"] is not None]
    if shots:                                                     # from where, and with how much room, opponents shoot
        far = sorted(math.dist(p[1:3], GOAL) for p in shots)
        book["finish"] = {"shots": len(shots), "middle": mid(far), "far": far[int(0.75 * (len(far) - 1))], "room": mid([p[4] for p in shots])}
        print("their shots:", {k: round(v, 1) for k, v in book["finish"].items()})
    BOOK.write_text(json.dumps(book, indent=1))
    return book


if __name__ == "__main__":
    sys.exit(0 if main() else 1)