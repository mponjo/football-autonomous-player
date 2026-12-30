"""How do the opponents get their shots, and where do our own attacks stop? Read from LOGS/trace.

Everything is seen from the attacking team: it plays towards x = 105, the goal is at (105, 34).
"""
import math
import statistics as st
import sys
import time
from collections import Counter

from match_review import TRACES, load

GOAL = (105, 34)


def seen(p, side):
    return (p[0], p[1]) if side > 0 else (105 - p[0], 68 - p[1])


def attacks(rows):
    """-> [{who, path: [(t, x, y, defenders between ball and goal, nearest defender)], shot}]"""
    rows = [r for r in rows if "a" in r and len(r["o"]) + len(r["m"]) >= 12]      # not the moments when a banner covers the map
    out, now = [], None
    for r in rows:
        who = "us" if r["p"] == "attack" else "them"
        side = r["s"] if who == "us" else -r["s"]
        b = seen(r["b"], side)
        foes = [seen(q, side) for q in (r["o"] if who == "us" else r["m"] + [r["me"]])]
        point = (r["t"], *b, sum(q[0] > b[0] and abs(q[1] - (b[1] + (34 - b[1]) * (q[0] - b[0]) / max(1, 105 - b[0]))) < 8 for q in foes), min((math.dist(q, b) for q in foes), default=20), r["a"])
        if now and now["who"] == who and r["t"] - now["path"][-1][0] < 1.6:
            now["path"].append(point)
        else:
            if now:
                now["pause"] = r["t"] - now["path"][-1][0]
                out.append(now)
            now = {"who": who, "path": [point], "pause": 0}
    for a in out:
        a["shot"] = None
        p = a["path"]
        for i in range(len(p) - 4):          # a shot: the ball leaves fast, towards the goal, from less than 32 m
            q = p[i + 3]
            dt = q[0] - p[i][0]
            if dt <= 0 or dt > 0.8 or math.dist(p[i][1:3], GOAL) > 32:
                continue
            v = (math.dist(p[i][1:3], GOAL) - math.dist(q[1:3], GOAL)) / dt
            if v > 13 and max(k[1] for k in p[i:i + 14]) > 99:
                a["shot"] = i
                break
        if a["shot"] is None and a["pause"] > 4 and p[-1][1] > 85 and abs(p[-1][2] - 34) < 16:      # it ended in the goal or in the keeper's hands
            a["shot"] = next((i for i in range(len(p)) if p[i][1] > p[-1][1] - 8), len(p) - 1)
    return out


def main():
    every = [a for f in sorted(TRACES.glob("*.jsonl"))[-40:] for a in attacks(load(f))]
    mid = (lambda v: st.median(v) if v else 0)
    for who in ("them", "us"):
        k = [a for a in every if a["who"] == who and a["path"][-1][0] - a["path"][0][0] > 1.5]
        far = lambda x: [a for a in k if max(p[1] for p in a["path"]) > x]
        shots = [a for a in k if a["shot"] is not None]
        print(f"{who}: {len(k)} attacks, over 70 m {len(far(70))}, over 80 m {len(far(80))}, over 88 m {len(far(88))}, shots {len(shots)}")
        if shots:
            s = [a["path"][a["shot"]] for a in shots]
            print(f"   shot from {mid([math.dist(p[1:3], GOAL) for p in s]):.0f} m, {mid([abs(p[2] - 34) for p in s]):.0f} m beside the middle, {mid([p[3] for p in s]):.0f} men in the way, nearest {mid([p[4] for p in s]):.1f} m")
            back = [[p for p in a["path"] if 0 < a["path"][a["shot"]][0] - p[0] < 4] for a in shots]
            print(f"   last 4 s before it: gains {mid([a['path'][a['shot']][1] - b[0][1] for a, b in zip(shots, back) if b]):.0f} m, moves {mid([abs(a['path'][a['shot']][2] - 34) - abs(b[0][2] - 34) for a, b in zip(shots, back) if b]):.0f} m outwards")
            print("   entered the last 35 m at y (34 = middle):", sorted(round(next((p[2] for p in a["path"] if p[1] > 70), -1)) for a in shots))
        final = [(p, q) for a in k for p, q in zip(a["path"], a["path"][4:]) if p[1] > 65 and 0.2 < q[0] - p[0] < 0.9]
        if final:
            v = [math.dist(p[1:3], q[1:3]) / (q[0] - p[0]) for p, q in final]
            run = [(p, q, w) for (p, q), w in zip(final, v) if w < 10]
            print(f"   in the last 40 m: {100 * sum(w >= 10 for w in v) // len(v)}% of the time a pass is rolling; running {mid([w for *_, w in run]):.1f} m/s, forward {mid([(q[1] - p[1]) / (q[0] - p[0]) for p, q, _ in run]):.1f} m/s, nearest defender {mid([p[4] for p, *_ in run]):.1f} m")
        end = [a["path"][-1] for a in k if a["shot"] is None and max(p[1] for p in a["path"]) > 65]
        if end:
            print(f"   attacks past 65 m without a shot end at {mid([p[1] for p in end]):.0f} m, {mid([p[3] for p in end]):.0f} men in the way; doing", Counter(p[5] for p in end).most_common(5) if who == "us" else "")
    if "--list" in sys.argv:
        for a in every:
            if a["who"] == "us" and max(p[1] for p in a["path"]) > 72:
                p, last = a["path"], 0
                print("\n", time.strftime("%H:%M:%S", time.localtime(p[0][0])), "shot" if a["shot"] is not None else "")
                for q in p:
                    if q[1] > 60 and q[0] - last > .4:
                        last = q[0]
                        print(f"    {q[1]:5.0f},{q[2]:3.0f}  {q[3]} in the way, nearest {q[4]:4.1f}  {q[5]}")


if __name__ == "__main__":
    main()