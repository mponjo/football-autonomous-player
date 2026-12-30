"""Reads football: which ways of attacking work against which kind of defence, whom are we playing, what should we do now?

python strategy.py                       study the whole TRAINING_LIBRARY, write LOGS/school/strategies.json, examine it
python strategy.py --opponent TRACE      during a match: recognise the opponent and choose (for the bot)

LEVEL 1 what happens (watch.py, radar)      LEVEL 2 the opponent (profile)      LEVEL 3 WHAT to do (choose)
LEVEL 4 HOW to do it (autoplay.attack/defend)      LEVEL 5 did it work? (results of our own attacks, per tactic)

The unit is one attack of one team. HOW it is played is read from its first four seconds only and the result from what came
after: measured over the whole attack, every success would look "quick" because it arrived. It is judged by where it got to, compared with other attacks that began equally far
from goal, whoever won the match. Only attacks led by the game's AI teach a strategy; the bot's own attacks are judged apart.
"""
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from attack_lessons import seen
from match_review import ROOT, load

LIBRARY = ROOT / "TRAINING_LIBRARY"
SCHOOL = ROOT / "LOGS" / "school"
BOOK = SCHOOL / "strategies.json"
NOW = ROOT / "LOGS" / "tactic_now.json"
OPENING = 4.0                                     # seconds that show how an attack is meant
FAR = 80                                          # an attack that brings the ball this far (of 105 m) was a good one
# the ways of attacking: name -> (what it is, what it asks of the player who decides, see autoplay.attack)
WAYS = {
    "wing": ("comes down the side", {"wide": 1.0}),
    "central": ("comes through the middle", {"wide": -1.0}),
    "short": ("passes of less than 13 m", {"long": -1.0}),
    "long": ("passes of more than 18 m", {"long": 1.0}),
    "quick": ("forward at more than 4 m/s", {"hurry": 1.0}),
    "patient": ("less than 1 m/s forward: first the ball, then the way", {"hurry": -1.0}),
}
AGAINST = {("wing", "central"), ("short", "long"), ("quick", "patient")}      # never both at once
FOLDERS = {
    "01_HIGH_PRESSING": "press:high", "02_LOW_BLOCK_DEFENDING": "block:low", "03_COUNTER_ATTACKS": "counter", "04_POSSESSION_FOOTBALL": "patient", "05_WING_ATTACKS": "wing",
    "06_CENTRAL_ATTACKS": "central", "07_SHORT_PASSING": "short", "08_LONG_BALLS": "long", "09_THROUGH_BALLS": "behind", "10_DEFENSIVE_POSITIONING": "stopped", "11_AGGRESSIVE_DEFENDING": "press:high",
    "12_TACTICAL_TRANSITIONS": "won back", "13_GAME_MANAGEMENT": None, "14_ELITE_FINISHING": "shot", "15_ONE_ON_ONE_SITUATIONS": "one on one", "16_BUILDUP_PLAY": "from the back",
    "17_PRESSING_RESISTANCE": "beat the press", "18_OPPONENT_ADAPTATION": None, "19_MIXED_TACTICAL_MATCHES": None, "20_ADVANCED_LEGEND_MATCHES": "all"}


# ------------------------------------------------------------ LEVEL 1: one attack
def attacks(rows):
    """Every attack of both teams as numbers; the attacking team always plays towards x = 105."""
    rows = [r for r in rows if "b" in r and "me" in r and len(r["o"]) > 6 and len(r["m"]) > 5]
    runs, cur = [], []
    for r in rows:
        if cur and (r["p"] != cur[-1]["p"] or r["t"] - cur[-1]["t"] > 1.6):
            runs.append((cur, r))
            cur = []
        cur.append(r)
    if cur:
        runs.append((cur, None))
    out = []
    for run, after in runs:
        if run[-1]["t"] - run[0]["t"] < OPENING + 0.5 or len(run) < 30:
            continue
        us = run[0]["p"] == "attack"
        side = run[0]["s"] if us else -run[0]["s"]
        b = [seen(r["b"], side) for r in run]
        foes = [[seen(q, side) for q in (r["o"] if us else r["m"] + [r["me"]])] for r in run]
        near = [min(math.dist(q, p) for q in f) for q_, p, f in zip(run, b, foes)]
        kicks, i = [], 0
        while i < len(run) - 3:
            j = i + 3
            v = math.dist(b[i], b[j]) / max(0.05, run[j]["t"] - run[i]["t"])
            if v > 11:
                while j < len(run) - 3 and math.dist(b[j], b[j + 2]) / max(0.05, run[j + 2]["t"] - run[j]["t"]) > 8:
                    j += 1
                if math.dist(b[i], b[j]) > 5:
                    kicks.append((math.dist(b[i], b[j]), b[j][0] - b[i][0], b[i][0], i))
                i = j + 1
            else:
                i += 1
        x = [p[0] for p in b]
        top = max(x)
        n = next(i for i, r in enumerate(run) if r["t"] - run[0]["t"] >= OPENING)
        if max(x[:n + 1]) >= FAR or n < 12:
            continue                              # already there: nothing to learn about the way
        kicks = [k for k in kicks if k[3] <= n]
        seconds = run[-1]["t"] - run[0]["t"]
        # their back four: how far up they stand for this place of the ball (1 = level with it, 0 = on their goal line)
        line = [(105 - float(np.mean(sorted((q[0] for q in f), reverse=True)[1:5]))) / max(10, 105 - p[0]) for f, p in zip(foes[:n + 1], b)]
        press = near[:n + 1]
        wide = [abs(p[1] - 34) for p in b[n // 2:n + 1]]
        lost = after is not None and after["p"] != run[-1]["p"] and after["t"] - run[-1]["t"] < 1.6
        why = None
        if top < FAR:
            last = math.dist(b[-1], b[-4]) / max(0.05, run[-1]["t"] - run[-4]["t"])
            why = "a pass was cut out" if lost and last > 9 else "tackled" if lost and near[-1] < 2.5 else "lost the ball" if lost else "out of play or stopped"
        out.append({"t": run[0]["t"], "us": us, "from": x[0], "top": top, "seconds": seconds, "passes": len(kicks), "length": float(np.median([k[0] for k in kicks])) if kicks else None,
                    "speed": (x[n] - x[0]) / (run[n]["t"] - run[0]["t"]), "wide": float(np.mean(wide)) if wide else None, "line": float(np.median(line)) if line else None, "press": float(np.median(press)) if press else None,
                    "good": top >= FAR, "own half": lost and x[-1] < 50, "why": why, "tactic": run[len(run) // 2].get("k")})
    return out


def ways(a):
    """The names that fit this attack; one attack may have several."""
    w = set()
    if a["wide"] is not None:
        w.add("wing" if a["wide"] > 17 else "central" if a["wide"] < 11 else "")
    if a["passes"] >= 1 and a["length"]:
        w.add("short" if a["length"] < 13 else "long" if a["length"] > 18 else "")
    w.add("patient" if a["speed"] < 1 else "quick" if a["speed"] > 4 else "")
    return w - {""}


def condition(a, cuts):
    """How the defending team stood: its press and its block, compared with all defences in the library."""
    c = {}
    if a["press"] is not None:
        c["press"] = "high" if a["press"] < cuts["press"][0] else "low" if a["press"] > cuts["press"][1] else "middle"
    if a["line"] is not None:
        c["block"] = "low" if a["line"] < cuts["line"][0] else "high" if a["line"] > cuts["line"][1] else "middle"
    return c


def folders_of(a, cuts):
    c, w = condition(a, cuts), ways(a)
    names = w | {f"{k}:{v}" for k, v in c.items()} | {"all"}
    names |= {"counter"} if a["from"] < 45 and "quick" in w else set()
    names |= {"behind"} if a["good"] and a["length"] and a["length"] > 15 and a["speed"] > 3 else set()
    names |= {"stopped"} if not a["good"] and a["why"] in ("a pass was cut out", "tackled") else set()
    names |= {"won back"} if a["from"] > 45 else set()
    names |= {"shot"} if a["top"] > 97 else set()
    names |= {"one on one"} if a["press"] is not None and a["press"] < 2.5 else set()
    names |= {"from the back"} if a["from"] < 30 else set()
    names |= {"beat the press"} if c.get("press") == "high" and a["top"] > 60 else set()
    return names


# ------------------------------------------------------------ the library
def open_library():
    """The folders on disk. The owner may add any: folder.json says what belongs in it, videos lie in it."""
    LIBRARY.mkdir(exist_ok=True)
    for name, tag in FOLDERS.items():
        d = LIBRARY / name
        if not (d / "folder.json").exists() and not (LIBRARY / ".made").exists():
            d.mkdir(exist_ok=True)
            (d / "folder.json").write_text(json.dumps({"collects": tag, "matches": []}, indent=1))
    (LIBRARY / ".made").touch()
    out = {}
    for d in sorted(p for p in LIBRARY.iterdir() if p.is_dir()):
        f = d / "folder.json"
        try:
            out[d.name] = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out[d.name] = {"collects": None, "matches": []}
            f.write_text(json.dumps(out[d.name], indent=1))
    return out


def new_folder(name, collects=None):
    clean = "".join(c for c in name.strip().replace(" ", "_") if c.isalnum() or c in "_-")[:60]
    if not clean:
        raise ValueError("Give the folder a name")
    open_library()
    d = LIBRARY / clean
    d.mkdir(exist_ok=True)
    if not (d / "folder.json").exists():
        (d / "folder.json").write_text(json.dumps({"collects": collects, "matches": []}, indent=1))
    return d


def gather():
    """All matches with their attacks: [{id, name, player, attacks}]."""
    from school import NAMES, matches
    names = json.loads(NAMES.read_text(encoding="utf-8")) if NAMES.exists() else {}
    return [{"id": m["id"], "name": names.get(m["id"], {}).get("opponent", "unknown"), "player": m["player"], "attacks": attacks(m["rows"])} for m in matches()]


# ------------------------------------------------------------ strategies: evidence, not opinion
def zone(a):
    return 0 if a["from"] < 30 else 1 if a["from"] < 52 else 2


def expected(all_):
    """Share of good attacks by where they began: who starts near their goal needs no strategy."""
    out = []
    for z in range(3):
        q = [a["good"] for a in all_ if zone(a) == z]
        out.append((sum(q) + 1) / (len(q) + 3))
    return out


def lift(group, base):
    """How much more often it worked than attacks from the same place, with the uncertainty of that number."""
    d = [a["good"] - base[zone(a)] for a in group]
    n = len(d)
    if n < 2:
        return 0.0, 1.0
    return float(np.mean(d)), float(math.sqrt((np.var(d) * n + 0.25 * 4) / (n + 4) / n))


def build(every):
    """every: attacks led by the game's AI. -> (strategies, cuts, base)."""
    cuts = {"press": np.quantile([a["press"] for a in every if a["press"] is not None], [1 / 3, 2 / 3]).tolist(), "line": np.quantile([a["line"] for a in every if a["line"] is not None], [1 / 3, 2 / 3]).tolist()}
    base = expected(every)
    out = []
    for way, (what, _) in WAYS.items():
        for key, value in [(None, None)] + [(k, v) for k in ("press", "block") for v in ("high", "middle", "low")]:
            g = [a for a in every if way in ways(a) and (key is None or condition(a, cuts).get(key) == value)]
            if len(g) < 8:
                continue
            up, unsure = lift(g, base)
            fails = Counter(a["why"] for a in g if a["why"])
            out.append({"id": f"{way}" + (f"|{key}:{value}" if key else ""), "name": f"{way} attack" + (f" against a {value} {key}" if key else ""), "description": f"The ball {what}." if way in ("wing", "central") else f"An attack with {what}." if way in ("short", "long") else f"The first four seconds: {what}.",
                        "category": way, "needs": {key: value} if key else {}, "attacks": len(g), "worked": sum(a["good"] for a in g), "rate": round(sum(a["good"] for a in g) / len(g), 3), "lift": round(up, 3), "unsure": round(unsure, 3),
                        "lost in own half": round(sum(a["own half"] for a in g) / len(g), 3), "fails by": dict(fails.most_common(3)), "verdict": "works" if up > 1.3 * unsure else "works badly" if up < -1.3 * unsure else "not proven"})
    return sorted(out, key=lambda s: -(s["lift"] - s["unsure"])), cuts, base


# ------------------------------------------------------------ LEVEL 2: the opponent
def profile(theirs, ours, cuts):
    """theirs: their attacks (how they attack), ours: our attacks (how they defended). Several signs, each with a confidence."""
    signs = {}

    def say(name, share, n, usual):
        """Confidence that they do it more than others do: the share against the usual one, by the number of actions seen."""
        if n >= 4:
            z = (share - usual) / math.sqrt(usual * (1 - usual) / n)
            signs[name] = round(0.5 * (1 + math.erf(z / math.sqrt(2))), 2)
    pressed, block = [a["press"] for a in ours if a["press"] is not None], [a["line"] for a in ours if a["line"] is not None]
    say("presses high", np.mean([p < cuts["press"][0] for p in pressed]) if pressed else 0, len(pressed), 1 / 3)
    say("defends deep", np.mean([p < cuts["line"][0] for p in block]) if block else 0, len(block), 1 / 3)
    say("defends high up", np.mean([p > cuts["line"][1] for p in block]) if block else 0, len(block), 1 / 3)
    usual = cuts.get("usual", {})
    for name, way in (("attacks down the wing", "wing"), ("attacks through the middle", "central"), ("plays long balls", "long"), ("keeps the ball with short passes", "short"), ("breaks quickly", "quick"), ("builds patiently", "patient")):
        say(name, np.mean([way in ways(a) for a in theirs]) if theirs else 0, len(theirs), min(0.9, max(0.05, usual.get(way, 0.3))))
    sure = {k: v for k, v in signs.items() if v >= 0.8}
    return {"signs": signs, "style": sorted(sure, key=lambda k: -sure[k]) or ["mixed"], "seen": len(theirs) + len(ours)}


# ------------------------------------------------------------ LEVEL 3: what to do
def choose(book, against, results=None):
    """against: {"press": .., "block": ..} as last seen. -> tactical parts that fit together, each with its proof."""
    results = results or {}
    best = {}
    for s in book["strategies"]:
        if any(against.get(k) != v for k, v in s["needs"].items()):
            continue
        up, unsure = s["lift"], s["unsure"]
        mine = results.get(s["category"])
        if mine and mine["attacks"] >= 6:         # what happened when WE did it counts too
            w = mine["attacks"] / (mine["attacks"] + 20)
            up, unsure = (1 - w) * up + w * mine["lift"], math.hypot((1 - w) * unsure, w * mine["unsure"])
        value = up - unsure
        if value > best.get(s["category"], (0,))[0]:
            best[s["category"]] = (value, s["id"])
    chosen = {}
    for way, (value, sid) in sorted(best.items(), key=lambda q: -q[1][0]):
        if not any(tuple(sorted(p)) == tuple(sorted((way, other))) for other in chosen for p in AGAINST):
            chosen[way] = {"strategy": sid, "value": round(value, 3)}
    do = {}
    for way in chosen:
        for k, v in WAYS[way][1].items():
            do[k] = do.get(k, 0) + v
    return {"parts": chosen, "do": do}


# ------------------------------------------------------------ LEVEL 5: is it working for us?
def own_results(rows_or_attacks, base):
    """Our own attacks, by the tactic that was on; '-' is play without a tactic, the comparison."""
    group = defaultdict(list)
    for a in rows_or_attacks:
        if a["us"] and a["tactic"]:
            group["-" if a["tactic"] == "-" else "+"].append(a)
            for way in (a["tactic"].split("+") if a["tactic"] != "-" else []):
                group[way].append(a)
    return {k: {"attacks": len(g), "worked": sum(a["good"] for a in g), "lift": round(lift(g, base)[0], 3), "unsure": round(lift(g, base)[1], 3)} for k, g in group.items()}


def opponent(trace):
    """During a match, every 45 s: the last three minutes count, so a change of their tactics is noticed."""
    book = json.loads(BOOK.read_text(encoding="utf-8"))
    a = attacks([r for r in load(trace) if "b" in r])
    if not a:
        return None
    last = [q for q in a if q["t"] > a[-1]["t"] - 180]
    ours, theirs = [q for q in last if q["us"]], [q for q in last if not q["us"]]
    who = profile(theirs, ours, book["cuts"])
    seen_ = [condition(q, book["cuts"]) for q in ours]
    against = {}
    for key in ("press", "block"):
        votes = Counter(c[key] for c in seen_ if key in c)
        if sum(votes.values()) >= 4 and votes.most_common(1)[0][1] >= 0.5 * sum(votes.values()):
            against[key] = votes.most_common(1)[0][0]
    results = own_results(a, book["base"])
    out = {"trace": trace.name, "opponent": who, "against": against, "results": results, **choose(book, against, {**book.get("own", {}), **{k: v for k, v in results.items() if v["attacks"] >= 6}})}
    part = NOW.with_suffix(".part")
    part.write_text(json.dumps(out, indent=1), encoding="utf-8")
    part.replace(NOW)
    return out


# ------------------------------------------------------------ the examination
def examine(all_):
    """Each match left out in turn: do the ways the library recommends really work better there? Is an opponent recognised twice?"""
    got = {"recommended": [], "advised against": [], "others": []}
    for m in all_:
        rest = [a for o in all_ if o is not m for a in o["teach"]]
        if len(m["teach"]) < 8 or len(rest) < 60:
            continue
        s, cuts, base = build(rest)
        book = {"strategies": s, "cuts": cuts}
        bad = [q for q in s if q["verdict"] == "works badly"]
        for a in m["teach"]:
            c, w = condition(a, cuts), ways(a)
            plan = choose(book, c)["parts"]
            kind = "recommended" if w & set(plan) else "advised against" if any(q["category"] in w and all(c.get(k) == v for k, v in q["needs"].items()) for q in bad) else "others"
            got[kind].append(a["good"] - base[zone(a)])
    twice = []
    for m in all_:
        d = [a for a in m["attacks"] if a["us"] and a["press"] is not None and a["line"] is not None]
        if len(d) >= 12:
            twice.append([[np.mean([a[k] for a in half]) for k in ("press", "line")] for half in (d[::2], d[1::2])])
    same = None
    if len(twice) >= 4:                           # portrait from every second attack: is the nearest other portrait the same opponent?
        t = np.array(twice)
        t = t / t.std(axis=(0, 1))
        same = (sum(int(np.argmin([math.dist(t[i, 0], t[j, 1]) for j in range(len(t))])) == i for i in range(len(t))), len(t))
    return {k: {"attacks": len(v), "lift": round(float(np.mean(v)), 3) if v else None, "unsure": round(float(np.std(v) / math.sqrt(len(v))), 3) if len(v) > 1 else None} for k, v in got.items()}, same


def import_videos(folder, paths, say=print):
    """Watches recorded matches one after another and puts them in a folder. The same video is not watched twice."""
    import watch
    d = new_folder(folder)
    f = json.loads((d / "folder.json").read_text(encoding="utf-8"))
    f.setdefault("by hand", [])
    for i, p in enumerate(map(Path, paths), 1):
        say(f"Video {i} of {len(paths)}: {p.name}")
        try:
            made = watch.watch("ai", p)
        except (SystemExit, OSError) as exc:      # one broken file must not stop the others
            say(f"{p.name}: {exc}")
            continue
        for m in made:
            if m.stem[3:16] not in f["by hand"]:
                f["by hand"].append(m.stem[3:16])
        if not made:
            say(f"{p.name}: no football with a small map was found in it")
        (d / "folder.json").write_text(json.dumps(f, indent=1), encoding="utf-8")


def main(say=print):
    begin = time.time()
    folders = open_library()
    all_ = gather()
    for m in all_:                                # a teacher is the game's AI: always the opponent, and my team when the AI led it
        m["teach"] = [a for a in m["attacks"] if not a["us"] or m["player"] == "ai"]
    every = [a for m in all_ for a in m["teach"]]
    if len(every) < 60:
        say("Too few attacks to learn from yet")
        return None
    strategies, cuts, base = build(every)
    cuts["usual"] = {w: float(np.mean([w in ways(a) for a in every])) for w in WAYS}
    counts = {}
    for name, f in folders.items():
        inside, events = [], 0
        for m in all_:
            n = sum(f["collects"] in folders_of(a, cuts) for a in m["teach"]) if f["collects"] else 0
            if f["collects"] and n >= (1 if f["collects"] == "all" else 3) or m["id"] in f.get("by hand", []):
                inside.append({"id": m["id"], "opponent": m["name"], "events": n})
                events += n
        f["matches"] = inside
        (LIBRARY / name / "folder.json").write_text(json.dumps(f, indent=1), encoding="utf-8")
        counts[name] = {"matches": len(inside), "events": events, "worked": sum(a["good"] for m in all_ for a in m["teach"] if f["collects"] and f["collects"] in folders_of(a, cuts)),
                        "strategies": sum(f["collects"] in (s["category"], *(f"{k}:{v}" for k, v in s["needs"].items())) for s in strategies) if f["collects"] else 0,
                        "status": "empty" if not events else "needs more matches" if len(inside) < 5 or events < 30 else "studied"}
    exam, same = examine(all_)
    own = own_results([a for m in all_ if m["player"] == "bot" for a in m["attacks"]], base)
    use = bool(exam["recommended"]["attacks"] >= 40 and exam["recommended"]["lift"] - exam["others"]["lift"] > 1.3 * math.hypot(exam["recommended"]["unsure"], exam["others"]["unsure"]))
    teams = {m["id"]: {"opponent": m["name"], "player": m["player"], "attacks": len(m["attacks"]), **profile([a for a in m["attacks"] if not a["us"]], [a for a in m["attacks"] if a["us"]], cuts)} for m in all_}
    book = {"made": time.strftime("%Y-%m-%d %H:%M"), "matches": len(all_), "attacks": len(every), "strategies": strategies, "cuts": cuts, "base": base, "folders": counts, "exam": exam, "use": use, "same opponent": same, "own": own, "opponents": teams}
    SCHOOL.mkdir(parents=True, exist_ok=True)
    BOOK.write_text(json.dumps(book, indent=1), encoding="utf-8")
    say(f"{len(all_)} matches, {len(every)} attacks led by the game's AI, {len(strategies)} strategies ({time.time() - begin:.0f} s)")
    say(f"an attack gets past {FAR} m: from my own third {100 * base[0]:.0f}%, from the middle {100 * base[1]:.0f}%, from their half {100 * base[2]:.0f}%")
    for s in strategies:
        if s["verdict"] != "not proven":
            say(f"  {s['verdict']:12} {s['name']:38} {s['worked']}/{s['attacks']} good, {100 * s['lift']:+.0f} points (+-{100 * s['unsure']:.0f})")
    for t in teams.values():
        say(f"  {t['opponent']:10} played by the {t['player']}: {', '.join(t['style'])}")
    say("on matches left out: " + "; ".join(f"{k} {v['attacks']} attacks {100 * v['lift']:+.1f} points (+-{100 * (v['unsure'] or 0):.1f})" for k, v in exam.items() if v["attacks"]) + f" -> {'the bot may use it' if use else 'not proven, the bot does not use it'}")
    if same:
        say(f"an opponent is recognised again from his other attacks: {same[0]} of {same[1]}")
    return book


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--opponent":
        print(opponent(Path(sys.argv[2])))
        sys.exit(0)
    if len(sys.argv) > 3 and sys.argv[1] == "--import":
        import_videos(sys.argv[2], sys.argv[3:])
    sys.exit(0 if main() else 1)
