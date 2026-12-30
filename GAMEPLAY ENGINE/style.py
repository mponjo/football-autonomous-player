"""The opponents' way of playing, measured from LOGS/trace and kept for later matches.

python style.py      write LOGS/playing_style.json: "learned" (their numbers), "us" (ours, to compare),
                     and "own" (our additions: any number written there by hand wins over the learned one)
"""
import json
import math
import statistics as st
import sys

from attack_lessons import GOAL, seen
from match_review import ROOT, TRACES, load

STYLE = ROOT / "LOGS" / "playing_style.json"
mid = (lambda v: round(st.median(v), 2) if v else None)


def spells(rows):
    """Every time one man has the ball: (who, seconds, metres run, how it ended, nearest opponent, x at the start)."""
    rows = [r for r in rows if "a" in r and len(r["o"]) > 6 and len(r["m"]) > 6]
    out, cur = [], None
    for a, b in zip(rows, rows[3:]):
        dt = b["t"] - a["t"]
        if not 0.15 < dt < 0.8:
            cur = None
            continue
        who = "us" if a["p"] == "attack" else "them"
        side = a["s"] if who == "us" else -a["s"]
        p, v = seen(a["b"], side), math.dist(a["b"], b["b"]) / dt
        team = a["m"] + [a["me"]] if who == "us" else a["o"]
        foes = a["o"] if who == "us" else a["m"] + [a["me"]]
        near = min(math.dist(q, a["b"]) for q in foes)
        feet = v < 9 and min(math.dist(q, a["b"]) for q in team) < 3
        if cur and (cur["who"] != who or not feet):
            if a["t"] - cur["t0"] > 0.25:
                end = "lost" if cur["who"] != who else "pass"
                out.append((cur["who"], a["t"] - cur["t0"], cur["run"], end, mid(cur["near"]), cur["x"]))
            cur = None
        if feet:
            if cur is None:
                cur = {"who": who, "t0": a["t"], "run": 0.0, "near": [], "x": p[0], "last": a["b"]}
            cur["run"] += math.dist(cur["last"], a["b"])
            cur["last"] = a["b"]
            cur["near"].append(near)
    return out


def shape(rows, who):
    """How the team stands while the other one has the ball, seen with its own goal at x = 0."""
    first, second, line, long_ = [], [], [], []
    for r in rows:
        if "a" not in r or len(r["o"]) < 9 or len(r["m"]) < 8 or (r["p"] == "attack") == (who == "us"):
            continue
        side = r["s"] if who == "us" else -r["s"]
        team = sorted(seen(q, side) for q in (r["m"] + [r["me"]] if who == "us" else r["o"]))
        b = seen(r["b"], side)
        if b[0] < 35:
            continue
        d = sorted(math.dist(q, b) for q in team)
        first.append(d[0])
        second.append(d[1])
        line.append(b[0] - st.mean(q[0] for q in team[1:5]))      # metres between the ball and the back four
        long_.append(team[-1][0] - team[1][0])
    return {"nearest": mid(first), "second": mid(second), "line_behind_ball": mid(line), "length": mid(long_)}


def main():
    files = [load(f) for f in sorted(TRACES.glob("*.jsonl"))[-40:]]
    every = [s for rows in files for s in spells(rows)]
    flat = [r for rows in files for r in rows]
    result = {}
    for who in ("them", "us"):
        k = [s for s in every if s[0] == who]
        ends = lambda q: round(100 * sum(s[3] == "lost" for s in q) / max(1, len(q)))
        long_ = [s for s in k if s[1] > 1.5]
        short = [s for s in k if s[1] <= 1.5]
        result[who] = {"spells": len(k), "seconds_on_ball": mid([s[1] for s in k]), "metres_run": mid([s[2] for s in k]), "lost_percent": ends(k),
                       "long_share": round(100 * len(long_) / max(1, len(k))), "lost_when_long": ends(long_), "lost_when_short": ends(short),
                       "lost_when_pressed": ends([s for s in k if s[4] < 4]), **shape(flat, who)}
        print(who, result[who])
    try:
        own = json.loads(STYLE.read_text(encoding="utf-8")).get("own", {})
    except (OSError, ValueError):
        own = {}
    STYLE.write_text(json.dumps({"learned": result["them"], "us": result["us"], "own": own}, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
