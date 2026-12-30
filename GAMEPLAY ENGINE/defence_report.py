"""Compares the ways of defending the bot tries in turn, from LOGS/autoplay.jsonl.

A spell starts when the ball is lost. Won back = my team has the ball at a player's feet again.
"""
import collections
import json
import math
import re
from pathlib import Path

rows = [json.loads(x) for x in (Path(__file__).resolve().parents[1] / "LOGS" / "autoplay.jsonl").open(encoding="utf-8")]
spells, now = collections.defaultdict(list), None
for r in rows:
    m = re.match(r"\[(\w+)\]", r["why"])
    if m:
        if not now or now["style"] != m[1] or r["t"] - now["end"] > 6:
            if now:
                spells[now["style"]].append(now)
            now = {"style": m[1], "start": r["t"], "end": r["t"], "won": False, "near": 99}
        now["end"] = r["t"]
        now["near"] = min(now["near"], math.dist(r["ball"], (0 if r["side"] > 0 else 105, 34)))
    elif now and r["action"] in ("sprint", "dribble", "shield", "turn", "pass", "through", "shoot", "clear"):
        now["won"], now["end"] = r["t"] - now["end"] < 6, r["t"]
        spells[now["style"]].append(now)
        now = None
print("style     spells  won back  median seconds  reached 20 m from my goal")
for style, s in spells.items():
    t = sorted(q["end"] - q["start"] for q in s)
    print(f"{style:8} {len(s):7} {100 * sum(q['won'] for q in s) / len(s):8.0f}% {t[len(t) // 2]:14.1f} {100 * sum(q['near'] < 20 for q in s) / len(s):12.0f}%")