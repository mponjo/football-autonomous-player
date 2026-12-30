"""Learns while a match is being watched. It never touches the phone and never slows the recorder: it only reads its notes.

python live.py              until Ctrl+C or LOGS/STOP_WATCHING: every few seconds the new events of the running match
python live.py --study      studies all recorded matches once
python live.py --rollback   gives the bot the techniques of the version before

OBSERVED   an event of either team was seen          EXTRACTED  its technique has a name and a result
SAVED      written in TRAINING_LIBRARY/<folder>/techniques
VALIDATED  better or worse than other actions from the same place, in several matches
INTEGRATED the running bot reads it (only passes: the bot can choose those), and only if techniques picked in some matches
           also proved themselves in the others
PERFORMANCE CONFIRMED  the bot's own passes became better with it than without it

A result is always compared with the same kind of action from the same place under the same pressure. Who won the match plays no part.
"""
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import strategy
from attack_lessons import seen
from match_review import ROOT, TRACES, load
from playbook import moments
from techniques import pass_names

LIVE = ROOT / "LOGS" / "live"
FEED, NOW, PROVEN, MEMORY = LIVE / "feed.jsonl", LIVE / "now.json", ROOT / "LOGS" / "techniques.json", LIVE / "opponents.json"
WATCHED = ROOT / "LOGS" / "watched"
STOP = ROOT / "LOGS" / "STOP_WATCHING"
STEPS = ("OBSERVED", "EXTRACTED", "SAVED", "VALIDATED", "INTEGRATED", "PERFORMANCE CONFIRMED")
AFTER = 4.0                                      # seconds after an action in which its result is read
NEW = "21_NEWLY_DISCOVERED_STRATEGIES"
# technique -> (folder, what it is good for if it works)
PLACES = (("pass:behind", "09_THROUGH_BALLS", "It puts a man alone behind their defence."), ("pass:switch", "05_WING_ATTACKS", "It moves the ball to the side they have left."),
          ("pass:pressed", "17_PRESSING_RESISTANCE", "It gets the ball away from a man who is about to take it."), ("pass:watched", "07_SHORT_PASSING", "It keeps the ball moving before the marker arrives."),
          ("pass:free", "16_BUILDUP_PLAY", "It uses the time on the ball."), ("carry", "04_POSSESSION_FOOTBALL", "It gains ground without risking a pass."),
          ("defend:at once", "22_COUNTERATTACK_DEFENCE", "It wins the ball back before they are in order."), ("defend:closes", "11_AGGRESSIVE_DEFENDING", "It takes away their time on the ball."),
          ("defend:two men", "01_HIGH_PRESSING", "It leaves the man on the ball no way out."), ("defend", "10_DEFENSIVE_POSITIONING", "It keeps a man between the ball and the goal."),
          ("transition", "12_TACTICAL_TRANSITIONS", "It uses the seconds after the ball changes sides."))


def place(tid):
    return next(((f, why) for start, f, why in PLACES if tid.startswith(start)), (NEW, "Not known yet."))


def spoken(tid):
    kind, _, rest = tid.partition(":")
    p = rest.split(":")
    if kind == "pass" and len(p) == 3:
        return f"{p[2] if p[2] != 'middle' else 'medium'} {p[1]} pass, {dict(pressed='pressed by a man within 4 m', watched='a man 4-8 m away', free='nobody within 8 m')[p[0]]}"
    return {"pass": "pass ", "carry": "run with the ball ", "defend": "defending: ", "transition": "after winning the ball: "}[kind] + rest


# ------------------------------------------------------------ OBSERVE and EXTRACT
def events(rows):
    """Every action of both teams with its result: [{t, who, tech, place, worked, happened, result}]. Each team is seen attacking towards x = 105."""
    rows = [r for r in rows if "b" in r and "me" in r and len(r["o"]) > 6 and len(r["m"]) > 6]
    if len(rows) < 60:
        return []
    ts, out = np.array([r["t"] for r in rows]), []

    def later(t, s):
        """The note s seconds after t; None over a break, when nobody knows what came of it."""
        i = int(np.searchsorted(ts, t + s))
        return rows[i] if i < len(ts) and ts[i] - t - s < 0.8 else None

    def view(r, who):
        side = r["s"] if who == "us" else -r["s"]
        us = r["m"] + [r["me"]]
        return seen(r["b"], side), [seen(q, side) for q in (r["o"] if who == "us" else us)], [seen(q, side) for q in (us if who == "us" else r["o"])]

    holds = (lambda r, who: (r["p"] == "attack") == (who == "us"))

    def put(t, who, tech, where, worked, happened, result):
        out.append({"t": round(t, 2), "who": who, "tech": tech, "place": where, "worked": bool(worked), "happened": happened, "result": result})
    zone = (lambda x: "own third" if x < 35 else "midfield" if x < 70 else "their third")
    at = []
    moments([{**r, "a": r.get("a", "")} for r in rows], at)
    kicks = [a[1]["t"] for a in at]
    for who, r, _, aim, kept in at:                                      # passes
        q = later(r["t"], AFTER)
        if q is None:
            continue
        b, foes, _ = view(r, who)
        side = r["s"] if who == "us" else -r["s"]
        to = seen(aim, side)
        names = pass_names(b, to, foes, 1)
        near = min(math.dist(o, b) for o in foes)
        ok = kept and holds(q, who)
        put(r["t"], who, names, f"pass {zone(b[0])} {'near' if near < 4 else 'far'}", ok, f"{math.dist(b, to):.0f} m pass from {zone(b[0])}, nearest opponent {near:.1f} m away",
            f"arrived and the ball was still theirs {AFTER:.0f} s later" if ok else "did not arrive" if not kept else f"arrived, but the ball was lost within {AFTER:.0f} s")
    start = 0
    for i in range(1, len(rows) + 1):                                    # spells on the ball
        if i < len(rows) and rows[i]["p"] == rows[start]["p"] and rows[i]["t"] - rows[i - 1]["t"] < 1.6:
            continue
        run, before = rows[start:i], rows[start - 1] if start else None
        who = "us" if run[0]["p"] == "attack" else "them"
        won = before is not None and before["p"] != run[0]["p"] and run[0]["t"] - before["t"] < 1.6
        t0, start = run[0]["t"], i
        if run[-1]["t"] - t0 < 1.0:
            continue
        # runs with the ball between two kicks
        cut = [t0] + [k for k in kicks if t0 < k < run[-1]["t"]] + [run[-1]["t"]]
        for a, z in zip(cut, cut[1:]):
            part = [r for r in run if a + 0.8 < r["t"] < z]
            if len(part) < 12:
                continue
            q = later(part[-1]["t"], 2.0)
            b, foes, _ = view(part[0], who)
            e = view(part[-1], who)[0]
            if q is None or e[0] - b[0] < 6:
                continue
            near = min(math.dist(o, b) for o in foes)
            tech = "carry:forward " + ("under pressure" if near < 4 else "into free space" if min((o[0] - b[0] for o in foes if abs(o[1] - b[1]) < 6 and o[0] > b[0]), default=30) > 12 else "at a defender")
            put(part[0]["t"], who, [tech], f"carry {zone(b[0])}", holds(q, who), f"run of {e[0] - b[0]:.0f} m with the ball from {zone(b[0])}, nearest opponent {near:.1f} m away", "ball kept" if holds(q, who) else "ball lost at the end of it")
        # how the other team defended it, looked at every four seconds
        foe = "them" if who == "us" else "us"
        t = t0 + 0.6
        while t < run[-1]["t"] - 0.6:
            r, r1, q = later(t, 0), later(t, 0.6), later(t, AFTER)
            t += AFTER
            if None in (r, r1, q) or not holds(r1, who):
                continue
            b, foes, _ = view(r, who)
            b1, foes1, _ = view(r1, who)
            d = sorted(math.dist(o, b) for o in foes)
            d1 = min(math.dist(o, b1) for o in foes1)
            if math.dist(b, b1) > 6:                                     # a pass on its way: nobody can close it down
                continue
            goal = (105, 34)
            behind = sum(math.dist(o, goal) < math.dist(b, goal) for o in foes)
            tech = ["defend:" + ("two men at the ball" if d[1] < 4 else "keeps its distance" if d[0] > 12 else "closes him down fast" if d[0] - d1 > 1.8 else "closes him down calmly" if d[0] - d1 > 0.5 else "stands close" if d[0] < 4 else "keeps its distance")]
            tech.append("defend:" + ("seven or more men behind the ball" if behind >= 8 else "few men behind the ball" if behind <= 5 else "six men behind the ball"))
            gain = view(q, who)[0][0] - b[0]
            ok = not holds(q, who) or gain < 3
            put(r["t"], foe, tech, f"defend {zone(b[0])} {min(2, int(d[0] // 4))}", ok, f"nearest defender {d[0]:.1f} m from the ball, {max(0, behind - 1)} men and the goalkeeper behind it, ball in the attackers' {zone(b[0])}",
                "ball won" if not holds(q, who) else f"attack gained {gain:.0f} m in {AFTER:.0f} s" if gain >= 3 else "attack did not come forward")
        if won:                                                          # the ball has changed sides
            q, far = later(t0, 3), later(t0, 7)
            if q is not None and far is not None and holds(q, who):
                b, foes, _ = view(run[0], who)
                g = view(q, who)[0][0] - b[0]
                put(t0, who, ["transition:goes forward at once" if g > 10 else "transition:keeps the ball first"], f"transition {zone(b[0])}", holds(far, who), f"ball won in {zone(b[0])}, {g:+.0f} m in the next 3 s", "still theirs after 7 s" if holds(far, who) else "lost again within 7 s")
            r = later(t0, 1.5)
            if r is not None and holds(r, who) and far is not None:
                b, foes, _ = view(r, who)
                d = min(math.dist(o, b) for o in foes)
                put(t0, foe, ["defend:at once after losing the ball" if d < 3 else "defend:drops back after losing the ball"], f"lost {zone(b[0])}", not holds(far, who) or view(far, who)[0][0] - b[0] < 5, f"ball lost; 1.5 s later the nearest man was {d:.1f} m from it",
                    "ball won back" if not holds(far, who) else "they came forward" if view(far, who)[0][0] - b[0] >= 5 else "they were held")
    return sorted(out, key=lambda e: e["t"])


# ------------------------------------------------------------ EVALUATE
def bases(all_):
    """How often this kind of action works from this place, whatever the technique."""
    g = defaultdict(list)
    for e in all_:
        g[e["place"]].append(e["worked"])
    return {k: (sum(v) + 1) / (len(v) + 2) for k, v in g.items()}


def judge(all_):
    """all_: events with "match". -> {technique: evidence}. A technique must show itself in several matches."""
    base, g, book = bases(all_), defaultdict(list), {}
    for e in all_:
        for n in e["tech"]:
            g[n].append((e["worked"] - base[e["place"]], e["match"], e["place"], e["worked"], e["result"]))
    for n, v in g.items():
        d = np.array([q[0] for q in v])
        se = math.sqrt((d.var() * len(d) + 0.25 * 4) / (len(d) + 4) / len(d))
        by, where = defaultdict(list), defaultdict(list)
        for q in v:
            by[q[1]].append(q[0])
            where[q[2]].append(q[0])
        z = float(d.mean() / se)
        m = [float(np.mean(x)) for x in by.values() if len(x) >= 2]
        agree = sum((x > 0) == (z > 0) for x in m) / len(m) if m else 0
        spots = {k: float(np.mean(x) / math.sqrt((np.var(x) * len(x) + 1) / (len(x) + 4) / len(x))) for k, x in where.items() if len(x) >= 10}
        mixed = any(s > 2 for s in spots.values()) and any(s < -2 for s in spots.values())
        verdict = "unknown" if len(v) < 12 or len(m) < 3 else "depends on the situation" if mixed else "good" if z > 2 else "bad" if z < -2 else "no better or worse"
        book[n] = {"trials": len(v), "worked": sum(q[3] for q in v), "matches": len(by), "lift": round(float(d.mean()), 3), "unsure": round(se, 3), "verdict": verdict,
                   "valid": verdict in ("good", "bad") and abs(z) > 2.5 and len(m) >= 4 and agree >= 0.7,
                   "why it failed": dict(Counter(q[4] for q in v if not q[3] and "gained" not in q[4]).most_common(3)),
                   "best in": max(spots, key=spots.get) if spots else None, "worst in": min(spots, key=spots.get) if len(spots) > 1 else None}
    return book


def examine(all_):
    """Techniques picked in some matches, tried on the others. -> passes only: that is what the bot can use."""
    all_ = [e for e in all_ if e["place"].startswith("pass")]
    names = sorted({e["match"] for e in all_})
    got = {"good": [], "bad": []}
    for k in range(5):
        out = set(names[k::5])
        rest = [e for e in all_ if e["match"] not in out]
        if len(rest) < 60:
            continue
        book, base = judge(rest), bases(rest)
        for e in all_:
            if e["match"] in out:
                for kind in {book[n]["verdict"] for n in e["tech"] if n in book} & set(got):
                    got[kind].append(e["worked"] - base.get(e["place"], 0.8))
    r = {k: {"passes": len(v), "lift": round(float(np.mean(v)), 3) if v else None, "unsure": round(float(np.std(v) / math.sqrt(len(v))), 3) if len(v) > 1 else None} for k, v in got.items()}
    g, b = r["good"], r["bad"]
    r["passed"] = bool(g["passes"] >= 30 and b["passes"] >= 30 and g["lift"] - b["lift"] > 2 * math.hypot(g["unsure"], b["unsure"]))
    return r


def confirmed():
    """The bot's own passes with and without the techniques (it plays every other attack without them)."""
    got = {True: [], False: []}
    for f in sorted(TRACES.glob("*.jsonl"))[-20:]:
        rows = load(f)
        if any("q" in r for r in rows):
            on = {round(r["t"], 2): r.get("q") for r in rows if r.get("q") is not None}
            for e in events(rows):
                if e["who"] == "us" and e["place"].startswith("pass") and e["t"] in on:
                    got[bool(on[e["t"]])].append(e["worked"])
    a, b = got[True], got[False]
    if min(len(a), len(b)) < 40:
        return False, f"{len(a)} own passes with, {len(b)} without; 40 of each are needed"
    d, se = np.mean(a) - np.mean(b), math.sqrt(np.var(a) / len(a) + np.var(b) / len(b))
    return bool(d > 1.6 * se), f"own passes kept: {100 * np.mean(a):.0f}% with, {100 * np.mean(b):.0f}% without"


# ------------------------------------------------------------ SAVE, with every earlier version
def put_file(path, what):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(what, indent=1), encoding="utf-8")
    for _ in range(5):
        try:
            part.replace(path)
            return
        except PermissionError:                  # somebody is reading it just now
            time.sleep(0.05)


def read(path, other):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return other


class Library:
    def __init__(self):
        for name in (NEW, "22_COUNTERATTACK_DEFENCE"):
            strategy.new_folder(name)
        self.events, self.records = {}, {}
        for f in strategy.LIBRARY.glob("*/techniques/*.json"):
            r = read(f, None)
            if r:
                self.records[r["id"]] = r
        self.exam, self.confirmed = {"passed": False}, (False, "not tried")
        self.changes = Counter()

    def file(self, tid):
        return strategy.LIBRARY / place(tid)[0] / "techniques" / ("".join(c if c.isalnum() else "_" for c in tid) + ".json")

    def update(self, look_deep=False):
        """Judges all techniques again and saves what changed. -> names of techniques never seen before."""
        all_ = [e for v in self.events.values() for e in v]
        if not all_:
            return set()
        book = judge(all_)
        if look_deep:
            self.exam, self.confirmed = examine(all_), confirmed()
        proven = {n: b["lift"] for n, b in book.items() if b["valid"] and n.startswith("pass:")} if self.exam["passed"] else {}
        self.hand_over(proven, look_deep)
        new = set()
        for n, b in book.items():
            old = self.records.get(n)
            status = ["OBSERVED", "EXTRACTED", "SAVED"] + ["VALIDATED"] * b["valid"] + ["INTEGRATED"] * (n in proven) + ["PERFORMANCE CONFIRMED"] * (n in proven and self.confirmed[0])
            if old and old["evidence"] == b and old["status"] == status:
                continue
            r = {"id": n, "name": spoken(n), "folder": place(n)[0], "use": place(n)[1], "evidence": b, "status": status, "first seen": old["first seen"] if old else time.strftime("%Y-%m-%d %H:%M:%S"),
                 "history": (old["history"] if old else [])}
            if not old:
                new.add(n)
                self.changes["new techniques"] += 1
            elif old["evidence"]["verdict"] != b["verdict"] or old["status"] != status:      # the earlier judgement is kept, not overwritten
                r["history"] = (old["history"] + [{"until": time.strftime("%Y-%m-%d %H:%M:%S"), **old["evidence"], "status": old["status"][-1]}])[-30:]
                self.changes["judgements changed"] += 1
            else:
                self.changes["evidence added"] += 1
            self.records[n] = r
            put_file(self.file(n), r)
        return new

    def hand_over(self, proven, examined):
        """The bot reads this file. Every version is kept; without a fresh examination nothing new gets in."""
        old = read(PROVEN, {"techniques": {}})
        if set(old["techniques"]) == set(proven) or not examined:
            return
        if PROVEN.exists():
            put_file(LIVE / "versions" / f"techniques_{old.get('version', 0):04d}.json", old)
        put_file(PROVEN, {"version": old.get("version", 0) + 1, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "techniques": proven, "exam": self.exam})


def rollback():
    v = sorted((LIVE / "versions").glob("techniques_*.json"))
    if not v:
        return None
    old, now = read(v[-1], None), read(PROVEN, {})
    put_file(LIVE / "versions" / f"withdrawn_{now.get('version', 0):04d}.json", now)
    put_file(PROVEN, {**old, "version": now.get("version", 0) + 1})
    v[-1].unlink()                               # it is the running version again; the withdrawn one is kept
    return old


# ------------------------------------------------------------ the opponents
def remember_opponent(mid, rows, evs, name="unknown"):
    """What he does, what hurt him, whom he resembles and whether he has just changed. -> portrait"""
    book = read(strategy.BOOK, None)
    if not book:
        return None
    a = strategy.attacks(rows)
    if len(a) < 6:
        return None
    last = [q for q in a if q["t"] > a[-1]["t"] - 180]
    first = [q for q in a if q not in last]
    look = (lambda part: strategy.profile([q for q in part if not q["us"]], [q for q in part if q["us"]], book["cuts"]))
    whole, now = look(a), look(last)
    base = bases(evs)
    g = defaultdict(list)
    for e in evs:
        if e["who"] == "us":
            for n in e["tech"]:
                g[n].append(e["worked"] - base[e["place"]])
    ranked = sorted(((float(np.mean(v)), n, len(v)) for n, v in g.items() if len(v) >= 5), reverse=True)
    memory = read(MEMORY, {})
    signs = set(whole["style"]) - {"mixed"}
    alike = [m["opponent"] for k, m in memory.items() if k != mid and signs and signs <= set(m["style"])]
    p = {"opponent": name, "style": whole["style"], "confidence": {k: whole["signs"][k] for k in whole["style"] if k in whole["signs"]}, "attacks seen": len(a), "now": now["style"],
         "changed": bool(len(first) >= 8 and len(last) >= 8 and set(look(first)["style"]) != set(now["style"])),
         "worked against him": [f"{spoken(n)} ({k} times, {100 * m:+.0f} points)" for m, n, k in ranked[:3] if m > 0.05], "failed against him": [f"{spoken(n)} ({k} times, {100 * m:+.0f} points)" for m, n, k in ranked[-3:] if m < -0.05],
         "resembles": alike[:4], "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    memory[mid] = p
    put_file(MEMORY, memory)
    return p


# ------------------------------------------------------------ goals: the score board in the recorder's pictures, one every five seconds
def board(picture):
    """The two numbers of the score board as black and white pictures; None when it is not shown."""
    if picture is None or picture.shape[1] != 1280:
        return None
    cells = [picture[18:46, a:b].astype(float) for a, b in ((127, 155), (161, 189))]
    if any(c[..., 1].mean() < 70 or c[..., 2].mean() < 70 or c[..., 0].mean() > 0.6 * c[..., 1].mean() for c in cells):
        return None
    return [cv2.threshold(cv2.cvtColor(c.astype(np.uint8), cv2.COLOR_BGR2GRAY), 110, 255, 0)[1].astype(float) for c in cells]


class Board:
    """Notices that one of the two numbers changed and stays changed."""
    def __init__(self):
        self.old, self.new, self.done = None, None, set()

    def look(self, folder):
        """-> times at which a changed number was first seen"""
        out = []
        for f in sorted(folder.glob("*.jpg"), key=lambda f: f.stat().st_mtime):
            if f in self.done or time.time() - f.stat().st_mtime < 0.5:
                continue
            self.done.add(f)
            b, t = board(cv2.imread(str(f))), f.stat().st_mtime
            if b is None:
                continue
            other = (lambda x: [i for i in (0, 1) if np.abs(x[i] - b[i]).mean() > 25])
            if self.old is None:
                self.old = b
            elif not other(self.old):
                self.new = None
            elif self.new is not None and not other(self.new[0]):
                if len(other(self.old)) == 1:                # both at once is another picture on the board
                    out.append(self.new[1])
                self.old, self.new = b, None
            else:
                self.new = (b, t)
        return out


def goal_story(rows, t):
    """How the goal seen on the board at time t came about: from winning the ball to the shot. None when the end of the attack was not seen."""
    rows = [r for r in rows if t - 45 < r["t"] < t + 1]
    near = [i for i, r in enumerate(rows) if min(r["b"][0], 105 - r["b"][0]) < 22]
    if not near:
        return None
    end = near[-1]
    who = "us" if (rows[end]["b"][0] > 52) == (rows[end]["s"] > 0) else "them"      # whose goal the ball was at
    side = 1 if rows[end]["b"][0] > 52 else -1
    mine, i, wrong = (who == "us"), end, 0
    start = end
    while i >= 0 and wrong < 8 and (i == end or rows[i + 1]["t"] - rows[i]["t"] < 2.5):
        if (rows[i]["p"] == "attack") == mine:
            start, wrong = i, 0
        else:
            wrong += 1
        i -= 1
    run = rows[start:end + 1]
    b = [seen(r["b"], side) for r in run]
    at = []
    moments([{**r, "p": "attack" if mine else "defend", "a": ""} for r in run], at)
    passes = [math.dist(a[1]["b"], a[3]) for a in at if (a[0] == "us") == mine]
    inside = [p for p in b if p[0] < 102]
    shot = inside[-1] if inside else b[-1]
    top = next((p for p in b if p[0] > 70), b[-1])
    return {"t": run[-1]["t"], "who": who, "won at": round(b[0][0]), "seconds": round(run[-1]["t"] - run[0]["t"]), "passes": len(passes), "pass length": round(float(np.median(passes))) if passes else None, "entered": "the wing" if abs(top[1] - 34) > 17 else "the middle" if abs(top[1] - 34) < 11 else "between wing and middle",
            "shot from": round(math.dist(shot, (105, 34))), "path": [[round(float(c), 1) for c in p] for p in b[::5]]}


# ------------------------------------------------------------ the running match
def match_of(path, rows, known):
    """Two halves in two files are one match: the break is short."""
    for stem, (mid, end) in known.items():
        if stem < path.stem and 0 <= rows[0]["t"] - end < 170:
            return mid
    return path.stem[3:16]


def entry(e, lib, new):
    """One line of the feed: only what is really known."""
    n = max(e["tech"], key=lambda q: (q in new, lib.records[q]["evidence"]["valid"], -lib.records[q]["evidence"]["trials"]))
    r = lib.records[n]
    v = r["evidence"]
    seen_ = f"worked {v['worked']} of {v['trials']} times in {v['matches']} matches, {100 * v['lift']:+.0f} points (+-{100 * v['unsure']:.0f}) against other actions from the same place"
    return {"t": e["t"], "clock": time.strftime("%H:%M:%S", time.localtime(e["t"])), "learned at": time.strftime("%H:%M:%S"), "who": "my team (AI)" if e["who"] == "us" else "opponent", "happened": e["happened"], "result": e["result"], "worked": e["worked"],
            "technique": r["name"], "new": n in new, "knowledge": ("first time seen: " if n in new else "") + seen_, "why": r["use"] if v["verdict"] in ("good", "depends on the situation") else "It warns: this usually fails." if v["verdict"] == "bad" else "Not known yet whether it helps.",
            "verdict": v["verdict"], "folder": r["folder"], "status": r["status"], "id": n}


def report(mid, name, evs, lib, opponent, changes):
    """Sums up the live log; the log itself stays."""
    mine, base = Counter(), bases(evs)
    g = defaultdict(list)
    for e in evs:
        for n in e["tech"]:
            g[n].append(e["worked"] - base[e["place"]])
            mine[n] += 1
    ranked = sorted(((float(np.mean(v)), n) for n, v in g.items() if len(v) >= 6), reverse=True)
    rec = {n: lib.records[n] for n in mine if n in lib.records}
    line = (lambda m, n: f"- {spoken(n)}: {mine[n]} times, {100 * m:+.0f} points against other actions from the same place in this match")
    text = [f"# What was learned: {name}, {mid}", "", f"- Events observed: {len(evs)} ({sum(e['who'] == 'us' for e in evs)} of my team, {sum(e['who'] == 'them' for e in evs)} of the opponent)",
            f"- Techniques never seen before: {changes['new techniques']}", f"- Judgements that changed: {changes['judgements changed']}", f"- Records that got more evidence: {len(rec)}", "", "## Worked in this match", *([line(m, n) for m, n in ranked if m > 0.05][:6] or ["- nothing stood out"]),
            "", "## Failed in this match", *([line(m, n) for m, n in reversed(ranked) if m < -0.05][:6] or ["- nothing stood out"]), "", "## The opponent"]
    text += [f"- style: {', '.join(opponent['style'])}", f"- changed during the match: {'yes, now ' + ', '.join(opponent['now']) if opponent['changed'] else 'not noticed'}", *[f"- worked against him: {s}" for s in opponent["worked against him"]]] if opponent else ["- too few attacks for a portrait"]
    wait = [r for r in rec.values() if "VALIDATED" not in r["status"]]
    text += ["", "## State of the knowledge", f"- validated in several matches: {len(rec) - len(wait)}", f"- waiting for more evidence: {len(wait)}", f"- used by the bot: {sum('INTEGRATED' in r['status'] for r in rec.values())}",
             f"- examination on matches left out: {json.dumps(lib.exam)}", f"- effect on the bot's own play: {lib.confirmed[1]}", "", "## Still to learn", *([f"- {r['name']}: seen {r['evidence']['trials']} times" for r in sorted(wait, key=lambda r: r["evidence"]["trials"]) if r["evidence"]["verdict"] == "unknown"][:8] or ["- nothing in particular"])]
    f = LIVE / "reports" / f"{mid}_{name}.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(text) + "\n", encoding="utf-8")
    return f


class Live:
    def __init__(self, say=print):
        self.say, self.lib, self.known, self.told = say, Library(), {}, defaultdict(float)
        self.rows, self.sizes, self.closed, self.changes = {}, {}, set(), Counter()
        self.style, self.boards, self.goals = {}, defaultdict(Board), defaultdict(dict)

    def names(self, mid):
        return read(strategy.SCHOOL / "names.json", {}).get(mid, {}).get("opponent", "unknown")

    def take(self, path, over):
        """Reads the notes of one file. The last seconds wait until their results are known."""
        rows = [r for r in load(path) if "b" in r and "me" in r]
        if len(rows) < 60:
            return None, []
        mid = self.known[path.stem][0] if path.stem in self.known else match_of(path, rows, self.known)
        self.known[path.stem] = (mid, rows[-1]["t"])
        self.rows[path.stem] = rows
        evs = [{**e, "match": mid} for e in events(rows) if over or e["t"] < rows[-1]["t"] - AFTER - 3]
        self.lib.events[path.stem] = evs
        return mid, evs

    def history(self):
        """What earlier matches taught: the measure for everything that is seen now. In the bot's own matches only the opponent teaches."""
        for f in sorted(TRACES.glob("*.jsonl"))[-40:]:
            rows = load(f)
            if len(rows) > 1200:
                self.lib.events[f.stem] = [{**e, "match": f.stem[:13]} for e in events(rows) if e["who"] == "them"]
        for f in sorted(WATCHED.glob("ai_*.jsonl")):
            if f.stat().st_size > 5000 and time.time() - f.stat().st_mtime > 100:
                _, evs = self.take(f, True)
                self.told[f.stem] = evs[-1]["t"] if evs else 0
                self.new_goals(f, self.known[f.stem][0]) if f.stem in self.known else None
                self.closed.add(f.stem)
        self.lib.update(True)
        for mid in sorted({m for m, _ in self.known.values()}):
            self.portrait(mid)

    def of(self, mid):
        stems = sorted(s for s, (m, _) in self.known.items() if m == mid)
        return [r for s in stems for r in self.rows[s]], [e for s in stems for e in self.lib.events[s]]

    def new_goals(self, path, mid):
        """Tells a goal as soon as the board shows it, and how it was made. Kept in 14_ELITE_FINISHING/goals."""
        out = []
        for t in self.boards[mid].look(path.with_suffix("")):
            g = goal_story(self.of(mid)[0], t) or {"t": t, "who": None}
            self.goals[mid][round(t)] = g
            kept = strategy.LIBRARY / "14_ELITE_FINISHING" / "goals" / f"{mid}_{int(t)}.json"
            told = kept.exists()
            put_file(kept, {"match": mid, "opponent": self.names(mid), **g})
            if told:
                continue
            n = Counter(q["who"] for q in self.goals[mid].values())
            how = f"ball won {g['won at']} m from the scorer's own goal, {g['seconds']} s and {g['passes']} passes" + (f" of about {g['pass length']} m" if g["pass length"] else "") + f", came through {g['entered']}, last seen {g['shot from']} m from goal" if g["who"] else "how it was made could not be seen"
            out.append({"t": g["t"], "clock": time.strftime("%H:%M:%S", time.localtime(g["t"])), "learned at": time.strftime("%H:%M:%S"), "who": {"us": "my team (AI)", "them": "opponent", None: "unknown side"}[g["who"]], "happened": f"GOAL! My team {n['us']}, opponent {n['them']}", "result": how, "worked": g["who"] == "us",
                        "technique": "how a goal is made", "new": True, "knowledge": f"the whole attack is kept; {len(list((strategy.LIBRARY / '14_ELITE_FINISHING' / 'goals').glob('*.json')))} goals in the library", "why": "It is a way to copy." if g["who"] == "us" else "It is a way to stop.", "verdict": "unknown",
                        "folder": "14_ELITE_FINISHING", "status": ["OBSERVED", "EXTRACTED", "SAVED"], "id": "goal", "match": mid})
        return out

    def portrait(self, mid):
        return remember_opponent(mid, *self.of(mid), self.names(mid))

    def write(self, lines):
        LIVE.mkdir(parents=True, exist_ok=True)
        with FEED.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in lines)

    def step(self, path, over=False):
        """One look at the running match. -> new lines of the feed"""
        mid, evs = self.take(path, over)
        if not mid:
            return []
        fresh = [e for e in evs if e["t"] > self.told[path.stem] + 0.05]
        before = Counter(self.lib.changes)
        new = self.lib.update(over)
        self.changes.update(self.lib.changes - before)
        lines = [{**entry(e, self.lib, new), "match": mid} for e in fresh]
        if fresh:
            self.told[path.stem] = fresh[-1]["t"]
        lines += self.new_goals(path, mid)
        p = self.portrait(mid) if fresh or over else read(MEMORY, {}).get(mid)
        if p and evs and self.style.get(mid) != p["now"]:
            first, self.style[mid] = mid not in self.style, p["now"]
            lines.append({"t": evs[-1]["t"], "clock": time.strftime("%H:%M:%S", time.localtime(evs[-1]["t"])), "learned at": time.strftime("%H:%M:%S"), "who": "opponent", "happened": "HIS PLAYING STYLE" + ("" if first else " CHANGED"), "result": "in the last three minutes: " + (", ".join(p["now"]) if p["now"] != ["mixed"] else "nothing he does clearly more than others") + (". Against him works: " + p["worked against him"][0] if p["worked against him"] else ""), "worked": None,
                          "technique": "playing style of the opponent", "new": False, "knowledge": "the portrait of this opponent was brought up to date", "why": "What worked against him before may not work now.", "verdict": "unknown", "folder": "18_OPPONENT_ADAPTATION", "status": ["OBSERVED", "EXTRACTED", "SAVED"], "id": "opponent", "match": mid})
        self.write(lines)
        every = self.of(mid)[1]
        r = self.lib.records.values()
        put_file(NOW, {"watching": not over, "updated": time.time(), "match": mid, "opponent": p, "goals": dict(Counter(q["who"] or "unknown" for q in self.goals[mid].values())), "events": len(every), "new": self.changes["new techniques"], "changed": self.changes["judgements changed"], "techniques": len(self.lib.records),
                       "validated": sum("VALIDATED" in q["status"] for q in r), "integrated": sum("INTEGRATED" in q["status"] for q in r), "confirmed": sum("PERFORMANCE CONFIRMED" in q["status"] for q in r), "exam": self.lib.exam, "own": self.lib.confirmed[1], "last": lines[-8:] or read(NOW, {}).get("last", [])})
        if over:
            self.closed.add(path.stem)
            f = report(mid, self.names(mid), every, self.lib, p, self.changes)
            self.say(f"Report: {f}")
        return lines

    def run(self, every=3):
        t = time.time()
        LIVE.mkdir(parents=True, exist_ok=True)
        (LIVE / "alive").touch()
        self.history()
        if FEED.exists():                        # started again in the middle of a match: do not tell the same things twice
            told = [json.loads(x)["t"] for x in FEED.read_text(encoding="utf-8").splitlines()[-400:]]
            self.told = defaultdict(lambda: max(told, default=0.0), self.told)
        self.say(f"{sum(map(len, self.lib.events.values()))} events of earlier matches, {len(self.lib.records)} techniques, examination {self.lib.exam} ({time.time() - t:.0f} s)")
        while not (STOP.exists() and STOP.stat().st_mtime > t):
            (LIVE / "alive").touch()                 # the dashboard sees that the watching goes on
            files = [f for f in sorted(WATCHED.glob("ai_*.jsonl")) if f.stem not in self.closed and f.stat().st_size > 5000]
            for f in files[-2:]:
                size, over = (f.stat().st_size, f.stat().st_mtime), time.time() - f.stat().st_mtime > 100
                if self.sizes.get(f.stem) == size and not over:
                    continue
                self.sizes[f.stem] = size
                try:
                    for x in self.step(f, over):
                        self.say(f"[{x['clock']}] {x['who']}: {x['happened']} -> {x['result']} | {x['technique']}: {x['verdict']}, {x['status'][-1]}")
                except (ValueError, KeyError, IndexError, OSError) as exc:      # one unreadable moment must not end the watching
                    self.say(f"skipped a look: {type(exc).__name__} {exc}")
            time.sleep(every)


if __name__ == "__main__":
    out = (lambda t: print(t, flush=True))
    if "--rollback" in sys.argv:
        sys.exit(0 if rollback() else "There is no earlier version")
    if "--study" in sys.argv:
        one = Live(out)
        one.history()
        for q in sorted(one.lib.records.values(), key=lambda q: -q["evidence"]["lift"] / q["evidence"]["unsure"]):
            v = q["evidence"]
            out(f"{q['name'][:70]:70} {v['worked']:4}/{v['trials']:<4} {v['matches']:2} matches {100 * v['lift']:+5.0f} (+-{100 * v['unsure']:.0f}) {v['verdict']:24} {q['status'][-1]}")
        out(json.dumps(one.lib.exam))
        sys.exit(0)
    Live(out).run()
