"""Learns the owner's own way of passing, for the areas in which the owner beats the game's AI (the owner's wish, 30 December 2026).

python owner_style.py       study LOGS/watched/owner_*.jsonl, judge it on play it has not studied, write LOGS/owner_choice.json

Same method as imitate.py: at every pass that arrived, which man was taken out of all who were free. The AI has 914 such
passes, the owner a few hundred, so the study starts from the AI's weights and only moves as far as the owner's passes ask for.
"""
import json
import math
import sys

import numpy as np

from imitate import OUT as AI_CHOICE, options
from match_review import ROOT, load
from playbook import angle, moments_at

WATCHED = ROOT / "LOGS" / "watched"
OUT = ROOT / "LOGS" / "owner_choice.json"
AREA = 66          # metres from my own goal line: up to here the owner builds up better than the AI, beyond it the AI is better


def gather():
    """-> one entry per pass of the owner that arrived. Parts of three minutes, so that it can be judged on play not studied."""
    out = []
    for f in sorted(WATCHED.glob("owner_*.jsonl")):
        if f.stat().st_size < 20_000:
            continue
        for r, before, to, kept in moments_at(load(f), "us"):
            side = r["s"]
            mates = [m for m in r["m"] if 4 < math.dist(m, r["b"]) < 45]
            if not kept or len(mates) < 3 or len(r["o"]) < 6:
                continue
            aim = (to[0] - r["b"][0], to[1] - r["b"][1])
            fit = [angle(aim, (m[0] - r["b"][0], m[1] - r["b"][1])) + 1.5 * abs(math.dist(m, r["b"]) - math.hypot(*aim)) for m in mates]
            k = int(np.argmin(fit))
            if fit[k] > 35:
                continue
            out.append({"part": f"{f.stem} {int(r['t'] // 180)}", "ball": r["b"], "mates": mates, "others": r["o"], "side": side, "facing": before,
                        "x": options(r["b"], mates, r["o"], side, before), "took": k, "at": r["b"][0] if side > 0 else 105 - r["b"][0]})
    return out


def fit(data, start, keep, steps=500):
    """Like imitate.fit, but pulled towards the AI's weights instead of towards nothing."""
    mid, wide, w0 = (np.array(start[k]) for k in ("mid", "wide", "weights"))
    z, w = [(d["x"] - mid) / wide for d in data], w0.copy()
    for _ in range(steps):
        g = keep * (w - w0)
        for x, d in zip(z, data):
            s = x @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            g = g - (x[d["took"]] - p @ x) / len(data)
        w = w - 0.3 * g
    return mid, wide, w


def same_man(data, mid, wide, w):
    way = (lambda d, i: (d["mates"][i][0] - d["ball"][0], d["mates"][i][1] - d["ball"][1]))
    return [angle(way(d, int(np.argmax(((d["x"] - mid) / wide) @ w))), way(d, d["took"])) < 15 for d in data]


def main():
    if not AI_CHOICE.exists():
        return None
    ai = json.loads(AI_CHOICE.read_text())
    data = [d for d in gather() if d["at"] < AREA]
    parts = sorted({d["part"] for d in data})
    print(f"{len(data)} passes of the owner up to {AREA} m that arrived, from {len(parts)} parts of play")
    if len(data) < 80 or len(parts) < 5:
        return None
    a = [np.array(ai[k]) for k in ("mid", "wide", "weights")]
    old, best = np.mean(same_man(data, *a)), None
    for keep in (0.01, 0.03, 0.1, 0.3):
        right = []
        for k in range(5):
            out = set(parts[k::5])
            right += same_man([d for d in data if d["part"] in out], *fit([d for d in data if d["part"] not in out], ai, keep))
        print(f"   pull towards the AI {keep}: the same man as the owner, on unseen play, {100 * np.mean(right):.0f}%")
        if best is None or np.mean(right) > best[0]:
            best = (float(np.mean(right)), keep)
    mid, wide, w = fit(data, ai, best[1])
    chance = np.mean([1 / len(d["mates"]) for d in data])
    print(f"the same man as the owner: the AI's lesson {100 * old:.0f}%, the owner's lesson {100 * best[0]:.0f}%, guessing {100 * chance:.0f}%")
    book = {"mid": mid.tolist(), "wide": wide.tolist(), "weights": w.tolist(), "studied": len(data), "skill": best[0], "old_skill": float(old), "area": AREA}
    OUT.write_text(json.dumps(book, indent=1))
    return book


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
