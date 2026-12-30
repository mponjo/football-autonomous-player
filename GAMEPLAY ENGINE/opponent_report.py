"""How does the opponent play? Read from the recorded match (LOGS/trace), not from our own mistakes.

python opponent_report.py          the newest match          --all   every recorded match
"""
import math
import statistics as st
import sys
from collections import Counter

from match_review import TRACES, load, pressure


def flip(p, s):
    """Seen from the opponent: he attacks towards x = 105."""
    return (105 - p[0], p[1]) if s > 0 else (p[0], p[1])


def study(rows):
    rows = [r for r in rows if "a" in r and len(r["o"]) > 6]
    spells, now = [], []
    for r in rows:                           # his possessions: at least 1.5 s in a row
        if r["p"] == "defend" and (not now or r["t"] - now[-1]["t"] < 1.5):
            now.append(r)
        else:
            if now and now[-1]["t"] - now[0]["t"] > 1.5:
                spells.append(now)
            now = [r] if r["p"] == "defend" else []
    if now and now[-1]["t"] - now[0]["t"] > 1.5:
        spells.append(now)
    out = {"spells": len(spells), "wing": Counter(), "passes": [], "carry": [], "fast": [], "danger": 0, "won": Counter(), "entry": Counter()}
    for s in spells:
        b = [(r["t"], *flip(r["b"], r["s"])) for r in s]
        out["won"][min(int(b[0][1] // 35), 2)] += 1
        i = 0
        while i < len(b) - 1:                # straight fast pieces are passes, slow ones are runs with the ball
            j = i + 1
            while j < len(b) and b[j][0] - b[i][0] < 0.35:
                j += 1
            if j >= len(b):
                break
            v = math.dist(b[i][1:], b[j][1:]) / (b[j][0] - b[i][0])
            if v > 11:
                k = j
                while k + 1 < len(b) and math.dist(b[k][1:], b[k + 1][1:]) / max(0.05, b[k + 1][0] - b[k][0]) > 8:
                    k += 1
                far = math.dist(b[i][1:], b[k][1:])
                if 4 < far < 60:
                    out["passes"].append((far, b[k][1] - b[i][1]))
                i = k
            else:
                out["carry"].append((v, b[j][1] - b[i][1]))
                i = j
        deep = next((q for q in b if q[1] > 80), None)
        if deep:
            out["danger"] += 1
            out["fast"].append(deep[0] - b[0][0])
            out["entry"]["far side" if deep[2] < 23 else "near side" if deep[2] > 45 else "middle"] += 1
    mine = [r for r in rows if r["p"] == "attack" and not r["c"]]
    out["press"] = [pressure(r) for r in mine]
    out["line"] = [sorted((flip(o, r["s"])[0] for o in r["o"]))[1] for r in mine]
    out["block"] = [max(flip(o, r["s"])[0] for o in r["o"]) - sorted(flip(o, r["s"])[0] for o in r["o"])[1] for r in mine]
    out["ahead"] = [sum(flip(o, r["s"])[0] > flip(r["b"], r["s"])[0] for o in r["o"]) for r in rows if r["p"] == "defend"]
    return out


def show(name, o):
    mid = (lambda v: st.median(v) if v else 0)
    long = [p for p in o["passes"] if p[0] > 22]
    fwd = [p for p in o["passes"] if p[1] > 4]
    n = max(1, len(o["passes"]))
    print(f"{name}: {o['spells']} possessions, {o['danger']} reached our last 25 m, after {mid(o['fast']):.1f} s (median)")
    print(f"  wins the ball in (his own, middle, our third): {[o['won'][k] for k in range(3)]}")
    print(f"  enters our last 25 m through: {dict(o['entry'])}")
    print(f"  passes {len(o['passes'])}: median {mid([p[0] for p in o['passes']]):.0f} m, forward {100 * len(fwd) // n}%, longer than 22 m {100 * len(long) // n}%")
    print(f"  with the ball at his feet: {mid([c[0] for c in o['carry']]):.1f} m/s, runs forward {100 * sum(c[1] > 0.7 for c in o['carry']) // max(1, len(o['carry']))}% of the time")
    print(f"  when we have it: nearest man {mid(o['press']):.1f} m, his defence {mid(o['line']):.0f} m from his goal, his team {mid(o['block']):.0f} m long")
    print(f"  players in front of the ball when he attacks: {mid(o['ahead']):.0f}")


if __name__ == "__main__":
    files = sorted(TRACES.glob("*.jsonl"))
    for f in files if "--all" in sys.argv else files[-1:]:
        show(f.stem[4:], study(load(f)))