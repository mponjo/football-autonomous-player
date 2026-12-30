"""Match after match until something needs the owner. Each match starts with the newest approved code.

    python "GAMEPLAY ENGINE/league.py" DEBUG_FOLDER [--owner-leads]
--owner-leads: My League. In menus the bot does not know it presses nothing and waits for the owner.
Every match is written to LOGS/league_matches.jsonl. Goals are in the order of the score board (left, right).
Stop it with STOP PLAYING in the dashboard or by creating LOGS/STOP_PLAYING.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP = ROOT / "LOGS" / "STOP_PLAYING"
BOOK = ROOT / "LOGS" / "league_matches.jsonl"
ALIVE = ROOT / "LOGS" / "league.alive"        # touched while this runs: START in the dashboard must not start a second bot


def is_on():
    return ALIVE.exists() and time.time() - ALIVE.stat().st_mtime < 10


def beat():
    while True:
        ALIVE.touch()
        time.sleep(3)


def newest(pattern, since):
    f = [x for x in (ROOT / "LOGS").glob(pattern) if x.stat().st_mtime >= since]
    return max(f, key=lambda x: x.stat().st_mtime) if f else None


def record(n, start):
    trace, stats = newest("trace/*.jsonl", start), newest("stats_*.jpg", start)
    if not trace or not stats:
        return
    goals = [0, 0]
    for line in trace.read_text(encoding="utf-8").splitlines():
        if '"goal"' in line:
            for i in json.loads(line)["goal"]:
                goals[i] += 1
    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "match": n, "goals_seen": goals, "stats": stats.name, "trace": trace.name,
           "code": (ROOT / "LOGS" / "autoplay.approved").read_text().strip()[:8]}
    with BOOK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(time.strftime("%H:%M:%S"), "Match written down:", row, flush=True)


def main():
    leads = [a for a in sys.argv[1:] if a == "--owner-leads"]
    folder = Path(next(a for a in sys.argv[1:] if not a.startswith("--")))
    STOP.unlink(missing_ok=True)
    threading.Thread(target=beat, daemon=True).start()
    n = failed = 0
    while not STOP.exists():
        n += 1
        start = time.time()
        print(time.strftime("%H:%M:%S"), "=== match", n, flush=True)
        done = subprocess.call([sys.executable, "-u", str(ROOT / "GAMEPLAY ENGINE" / "autoplay.py"), "--go-on", *leads, "--debug", str(folder / time.strftime("%H%M%S"))])
        record(n, start)
        failed = failed + 1 if done else 0
        if done == 2 or done and (not leads or failed > 20):       # 1 = needs the owner, 2 = stopped by the owner
            print(time.strftime("%H:%M:%S"), "The league stops here", flush=True)
            break
        if done:                                                   # the cable, another app or a menu: try again
            time.sleep(20)


if __name__ == "__main__":
    main()