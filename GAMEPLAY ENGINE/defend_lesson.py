"""How the game's own AI moves the led man while it defends, learned from the recordings of its matches (LOGS/watched/ai_*.jsonl).

    python "GAMEPLAY ENGINE/defend_lesson.py"      -> LOGS/defend.json, used by autoplay.defend_like_ai

Only written when, on matches left out, it is closer to the AI than the bot's own rules are."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
import autoplay as A                       # noqa: E402
from match_review import load              # noqa: E402

OUT = ROOT / "LOGS" / "defend.json"


def moments(path):
    """Yields (what he sees, metres a second along and across, the way my rules would send him)."""
    rows = [r for r in load(path) if "b" in r and "me" in r and r.get("p") == "defend" and len(r["o"]) > 6 and len(r["m"]) > 5]
    for i in range(3, len(rows) - 12, 3):
        r, p = rows[i], rows[i - 3]
        dt = r["t"] - p["t"]
        if not 0.05 < dt < 0.6 or p["s"] != r["s"]:
            continue
        steps = [q for q in rows[i:i + 12] if q["t"] - r["t"] < 1.1]
        z = next((q for q in steps if q["t"] - r["t"] >= 0.7), None)
        if z is None or any(A.gap(a["me"], b["me"]) > 2.5 for a, b in zip(steps, steps[1:])):      # another man was taken
            continue
        ball, me, side = r["b"], r["me"], r["s"]
        speed = ((ball[0] - p["b"][0]) / dt, (ball[1] - p["b"][1]) / dt)
        mine = [m for m in r["m"] if A.gap(m, me) > 1.5]
        if math.hypot(*speed) > 25 or len(mine) < 5 or A.gap(me, ball) > 10 or A.gap(ball, (0 if side > 0 else 105, 34)) > 75:
            continue
        f, u, w = A.defend_view(me, ball, speed, mine, r["o"], side)
        t = z["t"] - r["t"]
        q = ((z["me"][0] - me[0]) / t, (z["me"][1] - me[1]) / t)
        way = A.defend(tuple(me), tuple(ball), speed, [tuple(m) for m in mine], side, may_switch=False, theirs=[tuple(o) for o in r["o"]], can_tackle=False)[1]
        yield f, (q[0] * u[0] + q[1] * u[1], q[0] * w[0] + q[1] * w[1]), (way[0] * u[0] + way[1] * u[1], way[0] * w[0] + way[1] * w[1])


def fit(x, y):
    return np.linalg.solve(x.T @ x + 3 * np.eye(x.shape[1]), x.T @ y)


def wrong_by(p, q):
    return np.degrees(np.arccos(np.clip((p * q).sum(1) / (np.hypot(*p.T) * np.hypot(*q.T) + 1e-9), -1, 1)))


def main(log=print):
    x, y, rules, match = [], [], [], []
    for k, f in enumerate(sorted((ROOT / "LOGS" / "watched").glob("ai_*.jsonl"))):
        if f.stat().st_size > 60_000:
            for a, b, c in moments(f):
                x.append(a), y.append(b), rules.append(c), match.append(k)
    if len(set(match)) < 4 or len(x) < 300:
        log("defending like the AI: too few recordings yet")
        return None
    x, y, rules, match = np.array(x, float), np.array(y), np.array(rules) + 1e-6, np.array(match)
    guess = np.zeros_like(y)
    for k in set(match):
        guess[match == k] = x[match == k] @ fit(x[match != k], y[match != k])
    go = np.hypot(*y.T) > 1.5
    mine, theirs = float(np.median(wrong_by(guess[go], y[go]))), float(np.median(wrong_by(rules[go], y[go])))
    log(f"defending like the AI: {len(x)} moments of {len(set(match))} recordings; on matches left out its way is missed by {mine:.0f} degrees, by my rules {theirs:.0f}")
    if mine >= theirs - 2:
        log("  no better than my rules: not used")
        return None
    w = fit(x, y)
    new = OUT.with_suffix(".tmp")
    new.write_text(json.dumps({"along": w[:, 0].tolist(), "across": w[:, 1].tolist(), "moments": len(x), "missed": mine, "rules": theirs}))
    os.replace(new, OUT)
    return mine, theirs


if __name__ == "__main__":
    main()