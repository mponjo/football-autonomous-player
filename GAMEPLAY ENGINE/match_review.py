"""Goes through a whole match, tenth of a second by tenth of a second, and lists every mistake with its cause.

python match_review.py            the newest match
python match_review.py --all      one line for each match, to see whether the bot gets better
"""
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "LOGS" / "trace"
KICKS = ("pass", "through", "shoot", "clear")


def load(path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                             # the last line of a running match
    return out


def forward(r):
    return r["b"][0] if r["s"] > 0 else 105 - r["b"][0]


def pressure(r):
    return min((math.dist(o, r["b"]) for o in r["o"]), default=50)


def number(text, key):
    m = re.search(key + r" (-?[\d.]+)", text)
    return float(m[1]) if m else None


def why_pass_failed(k, after):
    lane, body = number(k["w"], "lane") or 9, number(k["w"], "body") or 0
    far = number(k["w"], "pass") or 0
    if k["a"] == "through":
        return "through ball did not arrive"
    if body > 32:
        return "pass with the body turned away"
    if lane < 3.5:
        return "pass through a guarded lane"
    if pressure(k) < 2:
        return "pass kicked under pressure"
    if far >= 25:
        return "long pass did not arrive"
    return "pass to a man who was not free enough" if after < 2.5 else "receiver lost it at once"


def review(rows):
    goals = [r for r in rows if "goal" in r]
    rows = [r for r in rows if "a" in r]
    faults, seconds, passes, gone, attacks = [], Counter(), Counter(), Counter(), Counter()
    owner, own_since, best, kick, beaten = None, None, 0, None, 0.0
    for i, r in enumerate(rows):
        dt = min(rows[i + 1]["t"] - r["t"], 0.5) if i + 1 < len(rows) else 0
        seconds["mine" if r["p"] == "attack" else "theirs"] += dt
        if r["p"] == "attack":
            if owner != "me":
                owner, own_since, best = "me", r["t"], 0
                attacks["all"] += 1
            best = max(best, forward(r))
            if r["a"] in KICKS and (kick is None or r["t"] - kick["t"] > 0.6):
                kick = r
                passes["shots" if r["a"] == "shoot" else "clears" if r["a"] == "clear" else "tried"] += 1
        else:
            goal = (0 if r["s"] > 0 else 105, 34)
            if math.dist(r["me"], goal) > math.dist(r["b"], goal) and math.dist(r["me"], r["b"]) < 15:
                beaten += dt
            stays = [q for q in rows[i:i + 12] if q["t"] - r["t"] < 0.9]
            if owner == "me" and len(stays) > 3 and all(q["p"] != "attack" for q in stays):
                owner = "them"
                attacks["last third"] += best > 70
                attacks["box"] += best > 88
                recent = kick if kick and r["t"] - kick["t"] < 4 and kick["t"] >= own_since else None
                if recent and recent["a"] == "shoot":
                    continue
                if recent and recent["a"] == "clear":
                    cause = "cleared to an opponent"
                elif recent:
                    cause = why_pass_failed(recent, r["t"] - recent["t"])
                    passes["lost"] += 1
                else:
                    last = [q for q in rows[max(0, i - 15):i] if r["t"] - q["t"] < 1.5]
                    act = Counter(q["a"] for q in last).most_common(1)[0][0] if last else "nothing"
                    cause = {"turn": "tackled while turning", "dribble": "tackled while dribbling", "sprint": "tackled while sprinting",
                             "collect": "did not reach the loose ball", "receive": "pass taken before my man got there",
                             "shield": "tackled while shielding"}.get(act, "lost the ball")
                where = min(int(forward(r) // 35), 2)
                faults.append({"t": r["t"], "cause": cause, "third": where, "press": round(pressure(rows[max(0, i - 3)]), 1), "why": (recent or r)["w"]})
    for g in goals:                          # which mistake started it
        before = [r for r in rows if g["t"] - 60 < r["t"] < g["t"] and r["p"] != "none"]
        kicked = [r for r, n in zip(before, before[1:]) if n["t"] - r["t"] > 4] or before[-1:]
        if not kicked:
            continue
        end = kicked[-1]
        if forward(end) > 60:
            gone["scored"] += 1
            continue
        gone["conceded"] += 1
        start = [f for f in faults if f["t"] <= end["t"] + 0.2 and end["t"] - f["t"] < 40]
        if start:
            start[-1]["goal"] = True
    lost = len(faults)
    mine = seconds["mine"] / max(1, sum(seconds.values()))
    return {"faults": faults, "possession": round(100 * mine), "passes": passes["tried"], "passes_lost": passes["lost"], "shots": passes["shots"],
            "attacks": attacks["all"], "last_third": attacks["last third"], "box": attacks["box"], "lost": lost,
            "beaten": round(100 * beaten / max(1, seconds["theirs"])), "scored": gone["scored"], "conceded": gone["conceded"],
            "minutes": round(sum(seconds.values()) / 60, 1)}


def line(name, r):
    ok = 100 * (1 - r["passes_lost"] / max(1, r["passes"]))
    return (f"{name:16} possession {r['possession']:3}%  passes ok {ok:3.0f}% of {r['passes']:3}  shots {r['shots']:2}  attacks {r['attacks']:3} "
            f"(last third {r['last_third']}, box {r['box']})  balls lost {r['lost']:3}  defender beaten {r['beaten']:3}% of the time  goals {r['scored']}-{r['conceded']}")


def main():
    files = sorted(TRACES.glob("*.jsonl"))
    if not files:
        sys.exit("No match has been recorded yet.")
    if "--all" in sys.argv:
        for f in files:
            print(line(f.stem[4:], review(load(f))))
        return
    r = review(load(files[-1]))
    print(line(files[-1].stem[4:], r))
    print(f"\nMistakes in {r['minutes']} minutes of play, most frequent first (own / middle / last third):")
    for cause, n in Counter(f["cause"] for f in r["faults"]).most_common():
        s = [f for f in r["faults"] if f["cause"] == cause]
        print(f"{n:4}  {cause:42} {'/'.join(str(sum(f['third'] == k for f in s)) for k in range(3)):8}" + ("  LED TO A GOAL x%d" % sum(f.get("goal", 0) for f in s) if any(f.get("goal") for f in s) else ""))
    print("\nEvery ball lost:")
    for f in r["faults"]:
        print(time.strftime("%H:%M:%S", time.localtime(f["t"])), f["cause"], "|", f["why"][:70], "| nearest opponent", f["press"], "m", "GOAL" if f.get("goal") else "")


if __name__ == "__main__":
    main()