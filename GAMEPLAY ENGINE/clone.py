"""A copy of the game's own AI: every moment of its recorded matches with what it did next. The bot looks for the moments most like
the present one and does the same.

    python "GAMEPLAY ENGINE/clone.py"      LOGS/watched/ai_*.jsonl -> LOGS/clone.json

The recordings show where the ball and the players go, not which button is pressed: tackles and changes of the led man are not in here."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "LOGS" / "clone.json"
NEAR = 15                                     # so many like moments decide
GOAL = (105.0, 34.0)


def norm(p, side):
    return (p[0], p[1]) if side > 0 else (105 - p[0], 68 - p[1])


def attack_view(ball, speed, mates, foes, side, held):
    """What the man with the ball sees -> (numbers, flip). Always playing to the right, always in the upper half."""
    b = norm(ball, side)
    flip = -1 if b[1] > 34 else 1
    rel = lambda q: (norm(q, side)[0] - b[0], (norm(q, side)[1] - b[1]) * flip)
    O, M = sorted((rel(o) for o in foes), key=lambda q: math.hypot(*q)), [rel(m) for m in mates]
    near = O[0] if O else (15, 0)
    d = math.hypot(*near)
    k = min(1.0, 8 / max(d, 0.1))
    ahead = min((math.hypot(*o) for o in O if o[0] > 0 and abs(o[1]) < 0.85 * o[0]), default=25)
    free = min((math.hypot(*m) for m in M if m[0] > 3 and all(math.hypot(m[0] - o[0], m[1] - o[1]) > 3 for o in O)), default=30)
    return [b[0] / 8, abs(b[1] - 34) / 9, min(d, 12) / 3, near[0] * k / 5, near[1] * k / 5, min(ahead, 25) / 7, speed[0] * side / 4, speed[1] * side * flip / 4,
            min(held, 2.5) / 0.7, sum(0 < o[0] < 25 for o in O) / 3, min(free, 30) / 15], flip


def attack_moments(path):
    """Yields (numbers, seconds until the ball is kicked, kind of kick, run x, run y). Kinds: 0 pass, 1 into space, 2 shot, -1 none came."""
    from compare_passes import flights, load, spells
    rows = [r for r in load(path) if "b" in r and "me" in r and len(r["o"]) > 5 and len(r["m"]) > 5]
    for s in spells(rows, "us"):
        if s[-1]["t"] - s[0]["t"] < 1:
            continue
        side, kicks = s[0]["s"], []
        for a, b, _ in flights(s, "us")[0]:
            x, y = norm(a["b"], side), norm(b["b"], side)
            mates = [norm(m, side) for m in a["m"] if math.dist(m, a["b"]) > 4]
            run = min((math.dist(m, y) for m in mates), default=50)
            at = x[1] + (y[1] - x[1]) * (105 - x[0]) / (y[0] - x[0]) if y[0] - x[0] > 3 else 99
            far = max(norm(r["b"], side)[0] for r in rows if a["t"] <= r["t"] < a["t"] + 2.5)
            shot = math.dist(x, GOAL) < 32 and abs(at - 34) < 7 and far > 98 and run > 5
            kicks.append((a["t"], b["t"], 2 if shot else 1 if run > 7 and y[0] - x[0] > 6 else 0))
        for i, r in enumerate(s[:-4]):
            t = r["t"]
            if math.dist(r["b"], r["me"]) > 2.6 or any(a < t < b for a, b, _ in kicks):
                continue
            come = max([b for _, b, _ in kicks if b <= t], default=s[0]["t"])
            after = next(((a - t, k) for a, _, k in kicks if a >= t), (9.0, -1))
            old = next((q for q in s[max(0, i - 3):i]), None)
            v = tuple((r["b"][k] - old["b"][k]) / max(0.1, t - old["t"]) for k in (0, 1)) if old else (0.0, 0.0)
            f, flip = attack_view(r["b"], v if math.hypot(*v) < 10 else (0.0, 0.0), [m for m in r["m"] if math.dist(m, r["b"]) > 4], r["o"], side, t - come)
            z = next((q for q in s[i:] if q["t"] - t >= min(0.6, max(0.25, after[0]))), s[-1])
            dt = max(0.1, z["t"] - t)
            p, q = norm(r["b"], side), norm(z["b"], side)
            run = ((q[0] - p[0]) / dt, (q[1] - p[1]) / dt * flip)
            if math.hypot(*run) < 10:
                yield [*f, after[0], after[1], *run]


def defend_moments(path):
    """Yields (numbers of autoplay.defend_view, metres a second towards my goal and across). As defend_lesson.py, near my goal too."""
    import autoplay as A
    from compare_passes import load
    rows = [r for r in load(path) if "b" in r and "me" in r and r.get("p") == "defend" and len(r["o"]) > 6 and len(r["m"]) > 5]
    for i in range(3, len(rows) - 12, 2):
        r, p = rows[i], rows[i - 3]
        dt = r["t"] - p["t"]
        steps = [q for q in rows[i:i + 12] if q["t"] - r["t"] < 0.9]
        z = next((q for q in steps if q["t"] - r["t"] >= 0.5), None)
        if not 0.05 < dt < 0.6 or p["s"] != r["s"] or z is None or any(math.dist(a["me"], b["me"]) > 2.5 for a, b in zip(steps, steps[1:])):
            continue
        v = ((r["b"][0] - p["b"][0]) / dt, (r["b"][1] - p["b"][1]) / dt)
        mine = [m for m in r["m"] if math.dist(m, r["me"]) > 1.5]
        if math.hypot(*v) > 25 or len(mine) < 5:
            continue
        f, u, w = A.defend_view(r["me"], r["b"], v, mine, r["o"], r["s"])
        t = z["t"] - r["t"]
        q = ((z["me"][0] - r["me"][0]) / t, (z["me"][1] - r["me"][1]) / t)
        yield [*f, q[0] * u[0] + q[1] * u[1], q[0] * w[0] + q[1] * w[1]]


class Clone:
    def __init__(self, data):
        self.a, self.d = np.array(data["attack"], float), np.array(data["defend"], float)
        self.scale = self.d[:, :-2].std(0) + 0.05
        self.scale[[1, 2]] /= 2                # where he stands to the ball counts most

    @staticmethod
    def like(table, now, scale=1.0):
        d = np.sqrt((((table - np.asarray(now, float)) / scale) ** 2).sum(1))
        near = np.argpartition(d, NEAR)[:NEAR]
        return near, 1 / (0.3 + d[near]), float(np.median(d[near]))

    def attack(self, ball, speed, mates, foes, side, held):
        """-> ("pass" | "through" | "shoot" | "run", direction of the run, metres a second), or None when the AI was never in such a place."""
        f, flip = attack_view(ball, speed, mates, foes, side, held)
        scale = np.ones(len(f))
        scale[8] = 4.0                          # the place decides; how long he had the ball is compared below
        near, w, off = self.like(self.a[:, :-4], f, scale)
        if off > 5:
            return None
        rows = self.a[near]
        # the AI let the ball go so many seconds after it came; the kick itself takes me 0.35 s
        whole = np.minimum(rows[:, 8] * 0.7 + rows[:, -4], 9)
        order = np.argsort(whole)
        keeps = whole[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]
        run = (w[:, None] * rows[:, -2:]).sum(0) / w.sum()
        kinds = rows[rows[:, -4] < 1.0, -3]
        act = "run"
        if (kinds == 2).sum() >= 2:
            act = "shoot"
        elif len(kinds) and held + 0.35 >= keeps:
            act = "through" if (kinds == 1).sum() * 2 > len(kinds) else "pass"
        n = float(np.hypot(*run))              # the mean of different ways is short: his pace is the mean of the paces
        pace = float((w * np.hypot(rows[:, -2], rows[:, -1])).sum() / w.sum())
        return act, (float(run[0]) * side / (n or 1), float(run[1]) * side * flip / (n or 1)), pace

    def defend(self, me, ball, speed, mine, theirs, side):
        """-> (direction, metres a second) of the led man, or None."""
        import autoplay as A
        f, u, w2 = A.defend_view(me, ball, speed, mine, theirs, side)
        near, w, off = self.like(self.d[:, :-2], f, self.scale)
        if off > 8:
            return None
        a, b = (w[:, None] * self.d[near, -2:]).sum(0) / w.sum()
        n = math.hypot(a, b)
        pace = float((w * np.hypot(self.d[near, -2], self.d[near, -1])).sum() / w.sum())
        return ((float(a * u[0] + b * w2[0]) / (n or 1), float(a * u[1] + b * w2[1]) / (n or 1)), pace)


def main(log=print):
    sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
    files = [f for f in sorted((ROOT / "LOGS" / "watched").glob("ai_*.jsonl")) if f.stat().st_size > 60_000]
    a, d = [m for f in files for m in attack_moments(f)], [m for f in files for m in defend_moments(f)]
    if len(a) < 300 or len(d) < 300:
        log("clone: too few recordings of the AI")
        return None
    new = OUT.with_suffix(".tmp")
    new.write_text(json.dumps({"attack": np.round(a, 3).tolist(), "defend": np.round(d, 3).tolist(), "matches": len(files)}))
    os.replace(new, OUT)
    k = np.array(a)[:, -3]
    log(f"clone: {len(files)} recordings of the AI, {len(a)} moments on the ball ({(k == 0).sum()} before a pass, {(k == 1).sum()} before a ball into space, {(k == 2).sum()} before a shot), {len(d)} in defence")
    return len(a), len(d)


if __name__ == "__main__":
    main()