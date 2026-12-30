"""Learns WHERE the game's AI leads its man when my team defends, from the matches in which it played my team.

python imitate_defence.py       study, then test on play it has not studied, against the bot's own rules

Everything is measured along the line from the ball to my goal, so left and right, first and second half are the same.
"""
import json
import math
import sys

import numpy as np

from match_review import ROOT, load

WATCHED = ROOT / "LOGS" / "watched"
OUT = ROOT / "LOGS" / "defence.json"
EDGES = (35, 60)                                  # metres from the ball to my goal: near, middle, far


def frame_of(ball, own):
    n = math.dist(ball, own) or 1
    g = ((own[0] - ball[0]) / n, (own[1] - ball[1]) / n)
    return g, (-g[1], g[0]), n


def into(v, g, s):
    return v[0] * g[0] + v[1] * g[1], v[0] * s[0] + v[1] * s[1]


def numbers(me, ball, speed, own, mates=()):
    """What the man can see: where he stands towards the ball, how the ball moves, how many men are behind him."""
    g, s, n = frame_of(ball, own)
    front, side = into((me[0] - ball[0], me[1] - ball[1]), g, s)
    toward, across = into(speed, g, s)
    d = math.hypot(front, side)
    deeper = sum(math.dist(m, own) < math.dist(me, own) for m in mates)
    return [1.0, front / 10, side / 10, toward / 10, across / 10, front / (d + 2), side / (d + 2), n / 50, min(deeper, 6) / 5]


def gather(files):
    """[(file, zone, numbers, where the AI moved him in 0.4 s along and across, what the bot would do in the same units)]"""
    from autoplay import defend
    out = []
    for f in files:
        rows = [r for r in load(f) if "me" in r]
        for i in range(3, len(rows) - 4):
            p, a, b = rows[i - 3], rows[i], rows[i + 4]
            dt, dp = b["t"] - a["t"], a["t"] - p["t"]
            if any(q["p"] != "defend" for q in rows[i - 3:i + 5]) or not 0.25 < dt < 0.7 or not 0.15 < dp < 0.6:
                continue
            speed = ((a["b"][0] - p["b"][0]) / dp, (a["b"][1] - p["b"][1]) / dp)
            if math.hypot(*speed) > 25 or any(math.dist(x["me"], y["me"]) > 2.5 for x, y in zip(rows[i:i + 4], rows[i + 1:i + 5])):
                continue                          # a bad reading, or another man was taken
            own = (0.0 if a["s"] > 0 else 105.0, 34.0)
            g, s, n = frame_of(a["b"], own)
            mine = [tuple(m) for m in a["m"] if math.dist(m, a["me"]) > 1.5]
            move = into(((b["me"][0] - a["me"][0]) / dt, (b["me"][1] - a["me"][1]) / dt), g, s)
            kind, way, _ = defend(tuple(a["me"]), tuple(a["b"]), speed, mine, a["s"], False, [tuple(o) for o in a["o"]], can_tackle=False)
            out.append((f.stem, int(np.searchsorted(EDGES, n)), numbers(a["me"], a["b"], speed, own, mine), move, into(way, g, s)))
    return out


def fit(data, keep=3.0):
    """One ridge regression for each zone: numbers -> velocity."""
    out = []
    for zone in range(3):
        d = [q for q in data if q[1] == zone]
        if len(d) < 60:
            out.append(None)
            continue
        x, y = np.array([q[2] for q in d]), np.array([q[3] for q in d])
        out.append(np.linalg.solve(x.T @ x + keep * np.eye(x.shape[1]), x.T @ y))
    return out


def degrees(a, b):
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def judge(train, test):
    """-> per zone [moments, learned within 45 degrees, bot within 45 degrees], only where the AI really moved."""
    w, got = fit(train), {0: [], 1: [], 2: []}
    for _, zone, x, move, mine in test:
        if math.hypot(*move) < 2 or w[zone] is None:
            continue
        got[zone].append((degrees(np.array(x) @ w[zone], move) < 45, math.hypot(*mine) > 0.1 and degrees(mine, move) < 45))
    return got


def main():
    files = [f for f in sorted(WATCHED.glob("ai_*.jsonl")) if f.stat().st_size > 5000]
    data = gather(files)
    names = sorted({q[0] for q in data})
    print(f"{len(data)} moments of the AI defending, from {len(names)} files")
    if len(data) < 300:
        return None
    big = [n for n in names if sum(q[0] == n for q in data) > 150]
    if len(big) >= 2:                             # whole matches it has not studied
        folds, how = [([q for q in data if q[0] != n], [q for q in data if q[0] == n]) for n in big], "unseen matches"
    else:                                         # one match only: later play of the same match
        cut = np.array_split(np.arange(len(data)), 5)
        folds, how = [([data[i] for k, c in enumerate(cut) if k != j for i in c], [data[i] for i in cut[j]]) for j in range(5)], "unseen parts of one match"
    total = {0: [], 1: [], 2: []}
    for train, test in folds:
        for z, v in judge(train, test).items():
            total[z] += v
    use = []
    for z, name in enumerate(("near my goal", "middle", "far")):
        q = np.array(total[z], float).reshape(-1, 2)
        a, b = (100 * q.mean(0)) if len(q) else (0, 0)
        use.append(bool(len(q) >= 100 and a > b + 8))
        print(f"  {name:13}{len(q):5} moments, same way as the AI on {how}: learned {a:.0f}%, the bot's rules {b:.0f}%")
    w = fit(data)
    book = {"weights": [None if x is None else x.tolist() for x in w], "use": [u and len(big) >= 2 for u in use], "matches": len(big), "studied": len(data)}
    OUT.write_text(json.dumps(book, indent=1))
    return book


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
