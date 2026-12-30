"""Watches somebody else play my team (the game's own AI, or the owner) and writes down ten times a second
where everybody was and who had the ball. It never touches the phone.

    python "GAMEPLAY ENGINE/watch.py" --who ai --video match.mp4    a screen recording made on the phone
    python "GAMEPLAY ENGINE/watch.py" --who ai                      live, over the cable, until Ctrl+C or LOGS/STOP_WATCHING
    python "GAMEPLAY ENGINE/watch.py" --compare                     what they do differently from the bot

Notes go to LOGS/watched/<who>_<time>.jsonl, in the same form as LOGS/trace, but apart from it: they are not the bot's own play.
"""
import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
from perception.radar import LENGTH, WIDTH, Radar, normal  # noqa: E402

WATCHED = ROOT / "LOGS" / "watched"
STOP = ROOT / "LOGS" / "STOP_WATCHING"
KITS = ROOT / "LOGS" / "kits.json"                        # the dot colours of every match seen, mine and theirs
LESSONS = WATCHED / "lessons.txt"


def kits():
    return json.loads(KITS.read_text()) if KITS.exists() else []


def remembered(a, b, known):
    """Were these two colours met before? 1: a was mine, -1: b was mine, 0: new."""
    for k in reversed(known):
        m, t = np.array(k["mine"]), np.array(k["theirs"])
        if max(np.linalg.norm(a - m), np.linalg.norm(b - t)) < 25:
            return 1
        if max(np.linalg.norm(a - t), np.linalg.norm(b - m)) < 25:
            return -1
    return 0


def remember(mine, theirs):
    known = kits()
    if not remembered(mine, theirs, known):
        known.append({"mine": [round(float(c)) for c in mine], "theirs": [round(float(c)) for c in theirs], "seen": time.strftime("%Y-%m-%d %H:%M")})
        KITS.write_text(json.dumps(known, indent=1))


class Eyes(Radar):
    """Reads the map also when no buttons are shown, as may be the case while the AI plays."""
    pretend = None

    def read_words(self, frame):
        return dict(self.pretend) if self.pretend else super().read_words(frame)

    def look(self, frame):
        """The small map is on the screen: many dots, spread over it, and the ball's yellow mark. -> (view, True/False/None: my team has the ball by the words on the buttons)."""
        self.pretend = None
        words = set(super().read_words(frame).values())
        by_words = None if not words else not words & {"switch", "tackle", "press", "matchup"}
        self.pretend = {"pass": "switch"}               # read as in defence: then the man under the ball mark is kept
        v = self.read(frame)
        self.pretend = None
        v.words = {}
        return v, by_words


# How far my player's mark is from the ball says who has it: the logarithm of (chance when it is ours / chance when it is theirs),
# counted on recorded matches. On the four league matches, which were not counted: right 90 % when ours, 79 % when theirs.
EDGES = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15)
SIGN = (2.63, 2.06, 1.46, 0.23, -0.31, -0.52, -0.6, -0.71, -0.79, -0.62, 0.0, 0.87)


def who_has_it(notes, change=0.02):
    """notes: [(metres from my mark to the ball, True/False/None by the buttons)] in order -> [True when ours]. Looks before and after."""
    if not notes:
        return []
    p = np.array([[1.0, math.exp(-0.5 * SIGN[int(np.searchsorted(EDGES, d, "right"))])] if w is None else [1.0, 1e-3] if w else [1e-3, 1.0] for d, w in notes])
    move = np.array([[1 - change, change], [change, 1 - change]])
    a = np.zeros_like(p)
    a[0] = p[0] / p[0].sum()
    for i in range(1, len(p)):
        a[i] = (a[i - 1] @ move) * p[i]
        a[i] /= a[i].sum()
    b, out = np.ones(2), [False] * len(p)
    for i in range(len(p) - 1, -1, -1):
        out[i] = bool(a[i][0] * b[0] > a[i][1] * b[1])
        b = move @ (p[i] * b)
        b /= b.sum()
    return out


def in_play(eyes, frame):
    """Is this a match, with the small map in sight? A menu or a replay is not."""
    dots = [(x, y) for x, y, _ in eyes.dots(frame)[0] if -2 < x < LENGTH + 2 and -2 < y < WIDTH + 2]
    if not 14 <= len(dots) <= 26 or np.ptp([x for x, _ in dots]) < 45:
        return False
    h, w = frame.shape[:2]                              # the clock, dark figures on yellow, at the top left
    bar = cv2.cvtColor(frame[int(0.035 * h):int(0.085 * h), int(0.095 * w):int(0.26 * w)], cv2.COLOR_BGR2HSV)
    return float((cv2.inRange(bar, (24, 140, 170), (34, 255, 255)) > 0).mean()) > 0.15


class Watcher:
    def __init__(self, out, log=print):
        self.eyes, self.out, self.log = Eyes(), Path(out), log
        self.kit_kept = False
        self.samples, self.side, self.votes, self.team = [], 1, 0, 0
        self.seen = []
        self.last_ball = None
        self.rows = self.skipped = self.with_buttons = 0

    def see(self, frame, now):
        frame = normal(frame)
        if self.eyes.mine_colour is None:
            if in_play(self.eyes, frame):
                self.samples.append(frame)
            if len(self.samples) >= 20:
                if self.eyes.learn_teams(self.samples):
                    old = remembered(self.eyes.mine_colour, self.eyes.theirs_colour, kits())
                    if old < 0:
                        self.eyes.swap()
                    self.log("I have met these colours before" if old else "Learned the colours of two new shirts")
                self.samples = self.samples[10:]
            return
        v, by_words = self.eyes.look(frame)
        if by_words is None and not in_play(self.eyes, frame):
            self.skipped += 1
            return
        if not v.ball or not v.me or len(v.mine) < 7 or len(v.theirs) < 7:      # a menu, a replay or a banner over the map
            self.skipped += 1
            return
        if self.last_ball and now - self.last_ball[0] < 0.35 and math.dist(self.last_ball[1], v.ball) > 14:
            return
        self.last_ball = (now, v.ball)
        if 20 < v.me[0] < LENGTH - 20:                  # the shirt under my mark says which dots are mine
            self.team = max(-12, min(30, self.team + self.eyes.vote(frame)))
            if self.team <= -12:
                self.eyes.swap()
                self.team, self.votes, self.side = 12, -self.votes, -self.side
                self.log("Corrected which team is mine")
                return
        if self.team >= 25 and not self.kit_kept:       # sure which is mine: keep it for later matches
            remember(self.eyes.mine_colour, self.eyes.theirs_colour)
            self.kit_kept = True
        left = min(x for x, _ in v.mine) < min(x for x, _ in v.theirs)
        right = max(x for x, _ in v.mine) > max(x for x, _ in v.theirs)
        if left != right:
            self.votes = max(-40, min(40, self.votes + (1 if left else -1)))
            if abs(self.votes) > 15:
                self.side = 1 if self.votes > 0 else -1
        self.with_buttons += by_words is not None
        self.seen.append((now, by_words, self.side, v.ball, v.me, v.mine, v.theirs))
        self.rows += 1

    def finish(self):
        """Writes everything down again: who had the ball is surer when what came after is known too."""
        lines = []
        spot = (lambda p: [round(float(c), 1) for c in p])
        for (t, _, side, ball, me, mine, theirs), ours in zip(self.seen, who_has_it([(math.dist(q[4], q[3]), q[1]) for q in self.seen])):
            if ours:                                    # the ball's yellow mark hides the colour of the man who has it
                mine, theirs, me = [p for p in mine if math.dist(p, ball) > 2.2], [p for p in theirs if math.dist(p, ball) > 2.2], ball
            lines.append(json.dumps({"t": round(t, 2), "p": "attack" if ours else "defend", "a": "watched", "w": "" if ours else "[watched]", "s": side,
                                       "b": spot(ball), "me": spot(me), "m": [spot(p) for p in mine], "o": [spot(p) for p in theirs]}))
        part = self.out.with_suffix(".part")
        part.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            part.replace(self.out)
        except PermissionError:                         # somebody is reading it; the next time will do
            pass


def from_video(path):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        sys.exit(f"I cannot open {path}")
    due = 0.0
    while video.grab():
        t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t + 1e-6 >= due:
            due = t + 0.095
            ok, f = video.retrieve()
            if ok:
                yield (cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE) if f.shape[0] > f.shape[1] else f), t


def from_phone():
    from adb_controller.adb import Adb, load_config
    from autoplay import somebody_plays
    from scrcpy_manager.link import ScrcpyLink
    settings, adb = load_config("settings.json")["video"], Adb()
    adb.check()
    if somebody_plays(adb):
        sys.exit("The bot is connected to the phone. Stop it first.")
    STOP.unlink(missing_ok=True)
    link, last, fid = ScrcpyLink(adb, 1280, settings["max_fps"], settings["bit_rate"]).start(), 0.0, 0
    try:
        while link.alive and not STOP.exists():
            f = link.wait_frame(fid, 0.5)
            fid = link.frame_id
            if f is not None and time.time() - last >= 0.095:
                last = time.time()
                yield f, last
    except KeyboardInterrupt:
        pass
    finally:
        link.stop()


def watch(who, video=None):
    """Every match gets its own file and learns its own colours, however many are played one after another."""
    WATCHED.mkdir(parents=True, exist_ok=True)
    made = []                                               # the files with a match in them
    recorded = 0.0
    if video:                                               # a video keeps the time at which it was recorded: its name for ever
        c = cv2.VideoCapture(str(video))
        recorded = Path(video).stat().st_mtime - c.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, c.get(cv2.CAP_PROP_FPS))
        c.release()
        done = [f for f in WATCHED.glob(f"{who}_*.jsonl") if (WATCHED / f.stem / "video.txt").exists() and (WATCHED / f.stem / "video.txt").read_text(encoding="utf-8") == f"{Path(video).name} {Path(video).stat().st_size}"]
        if done:
            print(f"{Path(video).name} was watched before", flush=True)
            return done

    def begin(t=None):
        path = WATCHED / f"{who}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(t or recorded or None))}.jsonl"
        path.with_suffix("").mkdir(exist_ok=True)            # a picture every five seconds, to check the notes by eye
        if video:
            (path.with_suffix("") / "video.txt").write_text(f"{Path(video).name} {Path(video).stat().st_size}", encoding="utf-8")
        return Watcher(path), path, path.with_suffix("")

    def end():
        if w.seen:
            w.finish()
            made.append(path)
            print(f"{path.name}: {w.rows / 600:.1f} minutes of play written down, {w.skipped} pictures without a readable map, buttons visible in {100 * w.with_buttons // max(1, w.rows)}%", flush=True)
    (w, path, pictures), shown, saved = begin(), 0.0, 0.0
    try:
        for f, t in ((f, t + recorded) for f, t in from_video(video)) if video else from_phone():
            w.see(f, t)
            if len(w.seen) > 600 and t - w.seen[-1][0] > 60:      # a minute without play: that match is over
                end()
                w, path, pictures = begin(t)
            if t - shown >= 5:
                shown = t
                cv2.imwrite(str(pictures / f"{t % 100000:08.1f}.jpg"), normal(f))
            if t - saved >= 8 and w.seen:                         # live.py learns from these notes while the match runs
                saved = t
                w.finish()
    except KeyboardInterrupt:
        pass
    finally:
        end()
    return made


# ------------------------------------------------ what do they do that the bot does not?
def habits(files):
    from match_review import load
    from playbook import moments
    passes, carries, holds, spells, defence = [], [], [], [], []
    for f in files:
        rows = [r for r in load(f) if "a" in r and "b" in r]
        p, c, h = moments(rows)
        passes += [q for q in p if q[0] == "us"]
        carries += [q for q in c if q[0] == "us"]
        holds += [q[1] for q in h if q[0] == "us"]
        run = []
        for r in rows + [None]:
            if r is None or run and (r["t"] - run[-1]["t"] > 1.5 or r["p"] != "attack"):
                if len(run) > 10:
                    x = [q["b"][0] if q["s"] > 0 else LENGTH - q["b"][0] for q in run]
                    spells.append((run[-1]["t"] - run[0]["t"], x[0], max(x)))
                run = []
            if r is not None and r["p"] == "attack":
                run.append(r)
            if r is not None and r["p"] == "defend" and len(r["m"]) >= 8:
                own = (0.0 if r["s"] > 0 else LENGTH, WIDTH / 2)
                ball = math.dist(r["b"], own)
                team = sorted(math.dist(m, own) for m in r["m"])
                if ball > 25:
                    defence.append((ball - team[2], min(math.dist(m, r["b"]) for m in r["m"]), sum(math.dist(m, own) < ball for m in r["m"])))
    mid = (lambda v: st.median(v) if v else float("nan"))
    good = [q[1] for q in passes if q[2]]
    n = max(1, len(spells))
    return {"passes": len(passes), "passes that arrive %": 100 * sum(q[2] for q in passes) / max(1, len(passes)), "pass length m": 10 * mid([q[3] for q in good]),
            "forward m": 10 * mid([q[4] for q in good]), "receiver free by m": mid([q[1] for q in good]), "opponent near passer m": mid([q[2] for q in good]),
            "turn before pass deg": 90 * mid([q[5] for q in good]), "seconds before passing": mid(holds), "speed with ball m/s": mid([q[1] for q in carries]),
            "spells": len(spells), "seconds a spell": mid([q[0] for q in spells]), "spells past 70 m %": 100 * sum(q[2] > 70 for q in spells) / n, "spells past 88 m %": 100 * sum(q[2] > 88 for q in spells) / n,
            "defending: last line behind ball m": mid([q[0] for q in defence]), "defending: nearest man m": mid([q[1] for q in defence]), "defending: men behind ball": mid([q[2] for q in defence])}


SAY = (("pass length m", "passes of {a:.0f} m, the bot {b:.0f} m", 3), ("forward m", "a pass gains {a:.1f} m, the bot's {b:.1f} m", 2), ("receiver free by m", "passes to a man with {a:.1f} m of room, the bot {b:.1f} m", 2),
       ("opponent near passer m", "lets an opponent come to {a:.1f} m before passing, the bot {b:.1f} m", 2), ("seconds before passing", "keeps the ball {a:.1f} s before passing, the bot {b:.1f} s", 0.4),
       ("speed with ball m/s", "moves at {a:.1f} m/s with the ball, the bot {b:.1f} m/s", 0.7), ("passes that arrive %", "{a:.0f}% of its passes arrive, the bot's {b:.0f}%", 6), ("seconds a spell", "holds the ball {a:.0f} s at a time, the bot {b:.0f} s", 2),
       ("spells past 70 m %", "{a:.0f}% of its attacks pass 70 m, the bot's {b:.0f}%", 8), ("defending: last line behind ball m", "its last line stands {a:.0f} m behind the ball, the bot's {b:.0f} m", 2.5),
       ("defending: nearest man m", "its nearest man stands {a:.1f} m from the ball, the bot's {b:.1f} m", 1.5), ("defending: men behind ball", "{a:.0f} men behind the ball, the bot {b:.0f}", 1))


def lessons(ai, bot):
    """Only the differences that are large enough to mean something."""
    return [text.format(a=ai[k], b=bot[k]) for k, text, least in SAY if abs(ai[k] - bot[k]) >= least]      # nan compares as False


def teach(every=30):
    """While a match is being watched: says every half minute what has been learned. When it is over the bot studies it."""
    from match_review import TRACES
    newest = (lambda: max((f for f in WATCHED.glob("*.jsonl") if f.stat().st_size > 5000), key=lambda f: f.stat().st_mtime))
    path, done = newest(), set()
    bot, told = habits([f for f in sorted(TRACES.glob("*.jsonl")) if f.stat().st_size > 200_000][-4:]), None
    begun = time.time()
    while not (STOP.exists() and STOP.stat().st_mtime > begun):
        path = newest()
        if path in done:                                # wait for the next match
            time.sleep(every)
            continue
        over = time.time() - path.stat().st_mtime > 100
        got = habits([path])
        now = lessons(got, bot)
        if now != told:
            told = now
            text = f"{time.strftime('%H:%M:%S')} after {got['passes']} passes and {got['spells']} spells on the ball the AI: " + "; ".join(now)
            print(text, flush=True)
            with LESSONS.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        if over:
            import playbook
            import imitate
            import imitate_defence
            import school
            import strategy
            playbook.main()
            imitate.main()
            imitate_defence.main()              # only measured: the bot does not use it yet
            school.main()                       # a folder with five lessons, and the exam again
            strategy.main()                     # the training library: ways of attacking, opponents, the examination
            done.add(path)
            told = None
            print(f"The bot has studied {path.name}", flush=True)
        time.sleep(every)


def compare(bot=4):
    from match_review import TRACES
    groups = {}
    for f in sorted(WATCHED.glob("*.jsonl")):
        groups.setdefault(f.name.split("_")[0], []).append(f)
    if not groups:
        sys.exit("Nothing has been watched yet.")
    real = [f for f in sorted(TRACES.glob("*.jsonl")) if f.stat().st_size > 200_000][-bot:]
    table = {"bot": habits(real), **{k: habits(v) for k, v in groups.items()}}
    print(" " * 38 + "".join(f"{k:>10}" for k in table))
    for key in table["bot"]:
        print(f"{key:38}" + "".join(f"{table[k][key]:10.1f}" for k in table))
    return table


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--who", choices=("ai", "owner"), default="ai")
    a.add_argument("--video", type=Path)
    a.add_argument("--compare", action="store_true")
    a.add_argument("--teach", action="store_true")
    o = a.parse_args()
    if o.teach:
        sys.exit(teach())
    if not o.compare:
        watch(o.who, o.video)
    compare()
