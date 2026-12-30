"""How well the self-playing bot does its basics, per match, from LOGS/autoplay.jsonl.

A pass counts as kept when my team still has the ball at the next decision that is not on its way
(at most 5 seconds later). This is the bot's own reading of the game, not eFootball's statistics.
"""
import json
import time
from pathlib import Path

JOURNAL = Path(__file__).resolve().parents[1] / "LOGS" / "autoplay.jsonl"
KICKS, LOST = ("pass", "through"), ("press", "switch", "contain", "tackle", "hold")


def matches(rows, pause=75):
    """Split the journal where nothing happened for a while."""
    part = []
    for r in rows:
        if part and r["t"] - part[-1]["t"] > pause:
            yield part
            part = []
        part.append(r)
    if part:
        yield part


def score(rows):
    out = {"kicks": 0, "kept": 0, "shots": 0, "straight": 0, "bodies": 0, "near": 0, "turns": 0}
    for i, r in enumerate(rows):
        a = r["action"]
        out["turns"] += a == "turn"
        if a == "shoot":
            out["shots"] += 1
            out["near"] += int(r["why"].split()[0]) <= 16
        if a in KICKS or a == "shoot":
            if "body" in r["why"]:
                out["bodies"] += 1
                out["straight"] += float(r["why"].rsplit(" ", 1)[1]) <= 60
        if a in KICKS:
            for q in rows[i + 1:i + 40]:
                if q["t"] - r["t"] > 5:
                    break
                if q["action"] == "receive" or q["t"] - r["t"] < 0.4:
                    continue
                out["kicks"] += 1
                out["kept"] += q["action"] not in LOST
                break
    return out


def share(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


if __name__ == "__main__":
    rows = [json.loads(line) for line in JOURNAL.open(encoding="utf-8")]
    print("start  minutes  passes kept   shots  within 16 m  body turned to the kick")
    for m in matches(rows):
        s = score(m)
        if len(m) > 60:
            print(time.strftime("%H:%M", time.localtime(m[0]["t"])), f"{(m[-1]['t'] - m[0]['t']) / 60:7.1f}  {s['kept']:3}/{s['kicks']:<3} {share(s['kept'], s['kicks']):>4}"
                  f"  {s['shots']:5}  {share(s['near'], s['shots']):>10}  {share(s['straight'], s['bodies']):>10}")