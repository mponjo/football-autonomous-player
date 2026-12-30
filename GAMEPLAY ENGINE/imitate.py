"""Learns WHOM the game's AI passes to: from every opponent we met and from the matches in which the AI played my team.

python imitate.py       study, then test on matches it has not studied, against the hand-made rule of the bot

At every pass the AI had several free men and took one of them. A conditional logit finds the weights that make the
men it took score higher than the men it left.
"""
import json
import math
import sys

import numpy as np

from match_review import ROOT, TRACES, load
from playbook import angle, moments_at

WATCHED = ROOT / "LOGS" / "watched"
OUT = ROOT / "LOGS" / "choice.json"
NAMES = ("lane", "marked", "far", "far2", "ahead", "back", "turn", "ahead at the back", "wide")


def options(ball, mates, others, side, facing):
    """Numbers of every man who could get the ball. side 1: the passing team attacks towards x = 105."""
    from autoplay import pass_lane
    here = ball[0] if side > 0 else 105 - ball[0]
    out = []
    for m in mates:
        far, ahead = math.dist(ball, m), (m[0] - ball[0]) * side
        turn = angle(facing, (m[0] - ball[0], m[1] - ball[1])) / 90 if facing and math.hypot(*facing) > 0.3 else 0.5
        out.append([min(pass_lane(ball, m, others), 6), min(min((math.dist(o, m) for o in others), default=12), 10), far / 10, (far / 10) ** 2,
                    max(0.0, ahead) / 10, max(0.0, -ahead) / 10, turn, max(0.0, ahead) / 10 * (here < 35), abs(m[1] - 34) / 34])
    return np.array(out, float)


def gather():
    """-> one entry per pass that arrived: match, who, situation, options, index of the man who got it."""
    out = []
    files = [(f, "them") for f in sorted(TRACES.glob("*.jsonl"))[-40:]] + [(f, w) for f in sorted(WATCHED.glob("ai_*.jsonl")) for w in ("them", "us")]
    for f, who in files:
        for r, before, to, kept in moments_at(load(f), who):
            if not kept:
                continue
            side = r["s"] if who == "us" else -r["s"]
            mates = [m for m in (r["m"] if who == "us" else r["o"]) if 4 < math.dist(m, r["b"]) < 45]
            others = r["o"] if who == "us" else r["m"] + [r["me"]]
            if len(mates) < 3 or len(others) < 6:
                continue
            aim = (to[0] - r["b"][0], to[1] - r["b"][1])
            fit = [angle(aim, (m[0] - r["b"][0], m[1] - r["b"][1])) + 1.5 * abs(math.dist(m, r["b"]) - math.hypot(*aim)) for m in mates]
            k = int(np.argmin(fit))
            if fit[k] > 35:                       # a ball into space or a bad reading: nobody to compare with
                continue
            out.append({"match": f.stem, "who": who, "ball": r["b"], "mates": mates, "others": others, "side": side, "facing": before,
                        "x": options(r["b"], mates, others, side, before), "took": k})
    return out


def fit(data, steps=600, keep=0.01):
    rows = np.vstack([d["x"] for d in data])
    mid, wide = rows.mean(0), rows.std(0) + 1e-6
    z, w = [(d["x"] - mid) / wide for d in data], np.zeros(rows.shape[1])
    for _ in range(steps):
        g = keep * w
        for x, d in zip(z, data):
            s = x @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            g = g - (x[d["took"]] - p @ x) / len(data)
        w = w - 0.5 * g
    return mid, wide, w


def main():
    from autoplay import attack
    data = gather()
    matches = sorted({d["match"] for d in data})
    print(f"{len(data)} passes of the AI that arrived, from {len(matches)} matches; {sum(d['who'] == 'us' for d in data)} of them while it played my team; {np.mean([len(d['mates']) for d in data]):.1f} men to choose from")
    if len(data) < 60 or len(matches) < 5:
        return None
    right, hand, chance, hand_ahead, ai_ahead, my_ahead, taught, taught_ahead = [], [], [], [], [], [], [], []
    for k in range(5):                            # judged only on whole matches it has not studied
        out = set(matches[k::5])
        mid, wide, w = fit([d for d in data if d["match"] not in out])
        for d in (d for d in data if d["match"] in out):
            way = (lambda i: (d["mates"][i][0] - d["ball"][0], d["mates"][i][1] - d["ball"][1]))
            best = int(np.argmax(((d["x"] - mid) / wide) @ w))
            right.append(angle(way(best), way(d["took"])) < 15)
            chance.append(np.mean([angle(way(i), way(d["took"])) < 15 for i in range(len(d["mates"]))]))
            ai_ahead.append(way(d["took"])[0] * d["side"])
            my_ahead.append(way(best)[0] * d["side"])
            n = math.hypot(*d["facing"])
            now = (lambda book: attack(tuple(d["ball"]), [tuple(m) for m in d["mates"]], [tuple(o) for o in d["others"]], d["side"], False, True, facing=(d["facing"][0] / n, d["facing"][1] / n) if n > 0.3 else None, held=1.0, book=book))
            act = now({"choice": {"mid": mid, "wide": wide, "weights": w, "studied": 999, "skill": 1, "old_skill": 0}})
            kick = act[0] in ("pass", "through")
            taught.append(kick and angle(act[1], way(d["took"])) < 15)
            if kick:
                taught_ahead.append(act[1][0] * d["side"])
            act = now(None)
            kick = act[0] in ("pass", "through")
            hand.append(kick and angle(act[1], way(d["took"])) < 15)
            if kick:
                hand_ahead.append(act[1][0] * d["side"])
    print(f"the same man as the AI, on unseen matches:  learned {100 * np.mean(right):.0f}%   the bot's rule now {100 * np.mean(hand):.0f}% (it passes at all in {100 * len(hand_ahead) / len(data):.0f}%)   guessing {100 * np.mean(chance):.0f}%")
    print(f"the whole bot with the lesson: the same man {100 * np.mean(taught):.0f}%, passes at all {100 * len(taught_ahead) / len(data):.0f}%, of them forward {100 * np.mean(np.array(taught_ahead) > 0):.0f}%")
    print(f"metres forward: the AI {np.mean(ai_ahead):+.1f}, learned {np.mean(my_ahead):+.1f}; share of passes that go forward: the AI {100 * np.mean(np.array(ai_ahead) > 0):.0f}%, learned {100 * np.mean(np.array(my_ahead) > 0):.0f}%, the bot now {100 * np.mean(np.array(hand_ahead) > 0):.0f}%")
    mid, wide, w = fit(data)
    print("what the AI looks for:", ", ".join(f"{n} {v:+.2f}" for n, v in sorted(zip(NAMES, w), key=lambda q: -abs(q[1]))))
    book = {"mid": mid.tolist(), "wide": wide.tolist(), "weights": w.tolist(), "studied": len(data), "matches": len(matches),
            "skill": float(np.mean(right)), "old_skill": float(np.mean(hand)), "guess": float(np.mean(chance))}
    OUT.write_text(json.dumps(book, indent=1))
    return book


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
