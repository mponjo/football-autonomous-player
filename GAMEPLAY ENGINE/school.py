"""The bot's school: every match gets its own folder with five lessons and a portrait of the opponent.

python school.py        (re)write LOGS/school/<match>/: attack, defend, passing, shooting, control, opponent (.json)
                        then test whether lessons from similar opponents teach more than all lessons together

A match is a lesson from both sides: the opponent is the game's AI as well. "we" is whoever played my team: the AI or the bot.
Names and results are written by hand in LOGS/school/names.json, for they are not read from the screen.
"""
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

import imitate
from attack_lessons import GOAL, attacks, seen
from match_review import ROOT, TRACES, load
from playbook import moments
from style import shape, spells

WATCHED = ROOT / "LOGS" / "watched"
SCHOOL = ROOT / "LOGS" / "school"
NAMES = SCHOOL / "names.json"
PLAN = SCHOOL / "plan.json"                        # what was done against whom
PASSES = SCHOOL / "passes.json"                    # every pass to learn from, with the match it belongs to
EXAM = SCHOOL / "exam.json"
NOW = ROOT / "LOGS" / "opponent_now.json"          # what the bot reads during a match
mid = (lambda v: round(float(st.median(v)), 2) if v else None)
share = (lambda v: round(100 * sum(v) / len(v), 1) if v else None)


def matches():
    """[{name, player, rows}]; the two halves of a match may lie in two files."""
    out = []
    for f in sorted(WATCHED.glob("ai_*.jsonl")):
        rows = [r for r in load(f) if "b" in r and "me" in r]
        if len(rows) < 100:
            continue
        # a break of half-time is short, and the teams change ends; a new match comes after the menus
        if out and out[-1]["player"] == "ai" and rows[0]["t"] - out[-1]["rows"][-1]["t"] < 170:
            out[-1]["rows"] += rows
        else:
            out.append({"id": f.stem[3:16], "player": "ai", "rows": rows})
    for f in sorted(TRACES.glob("*.jsonl"))[-40:]:
        rows = [r for r in load(f) if "b" in r and "me" in r]
        if len(rows) > 1200:
            out.append({"id": f.stem[:13], "player": "bot", "rows": rows})
    return sorted(out, key=lambda m: m["id"])


def lesson(rows, who):
    """The five subjects for one of the two teams, each seen with its own attack towards x = 105."""
    passes, carries, holds = moments(rows)
    p, c, h = [q for q in passes if q[0] == who], [q for q in carries if q[0] == who], [q[1] for q in holds if q[0] == who]
    good = [q[1] for q in p if q[2]]
    a = [x for x in attacks(rows) if x["who"] == who and x["path"][-1][0] - x["path"][0][0] > 1.5]
    top = [max(q[1] for q in x["path"]) for x in a]
    shots = [x["path"][x["shot"]] for x in a if x["shot"] is not None]
    s = [q for q in spells(rows) if q[0] == who]
    theirs = [r for r in rows if (r["p"] == "attack") != (who == "us") and len(r["o"]) > 8 and len(r["m"]) > 7]
    behind, middle = [], []
    for r in theirs:
        side = r["s"] if who == "us" else -r["s"]
        b, team = seen(r["b"], side), [seen(q, side) for q in (r["m"] + [r["me"]] if who == "us" else r["o"])]
        n = sum(math.dist(q, (0, 34)) < math.dist(b, (0, 34)) for q in team)
        (behind if math.dist(b, (0, 34)) < 35 else middle).append(n)
    entry = [next((q[2] for q in x["path"] if q[1] > 70), None) for x in a]
    entry = [e for e in entry if e is not None]
    return {
        "attack": {"attacks": len(a), "past 70 m %": share([t > 70 for t in top]), "past 88 m %": share([t > 88 for t in top]), "seconds": mid([x["path"][-1][0] - x["path"][0][0] for x in a]),
                   "metres a second": mid([(max(q[1] for q in x["path"]) - x["path"][0][1]) / (x["path"][-1][0] - x["path"][0][0]) for x in a]), "by the wing %": share([abs(e - 34) > 17 for e in entry])},
        "defend": {**shape(rows, who), "men behind the ball, middle": round(float(np.mean(middle)), 1) if middle else None, "men behind the ball, near goal": round(float(np.mean(behind)), 1) if behind else None},
        "passing": {"passes": len(p), "arrive %": share([q[2] for q in p]), "length": mid([10 * q[3] for q in good]), "forward": mid([10 * q[4] for q in good]), "receiver free by": mid([q[1] for q in good]),
                    "opponent near": mid([q[2] for q in good]), "seconds before": mid(h)},
        "shooting": {"shots": len(shots), "from": mid([math.dist(q[1:3], GOAL) for q in shots]), "beside the middle": mid([abs(q[2] - 34) for q in shots]), "room": mid([q[4] for q in shots]), "men in the way": mid([q[3] for q in shots])},
        "control": {"seconds on the ball": mid([q[1] for q in s]), "metres run": mid([q[2] for q in s]), "lost %": share([q[3] == "lost" for q in s]), "speed": mid([q[1] for q in c]), "sharp turns %": share([q[2] > 60 for q in c])},
    }


# what makes an opponent different from another one: (subject, number)
PORTRAIT = (("defend", "nearest"), ("defend", "line_behind_ball"), ("defend", "length"), ("defend", "men behind the ball, middle"), ("attack", "metres a second"),
            ("passing", "length"), ("passing", "forward"), ("control", "seconds on the ball"), ("control", "speed"))


def portrait(their):
    return [their[a][b] for a, b in PORTRAIT]


def alike(me, others):
    """Weight of every known opponent for this one: 1 for a twin, towards 0 for a stranger."""
    x = np.array([[np.nan if v is None else v for v in o] for o in others], float)
    wide = np.nanstd(x, axis=0) + 1e-6
    d = (x - np.array([np.nan if v is None else v for v in me], float)) / wide
    return np.exp(-np.nanmean(d ** 2, axis=1))


def write(all_):
    SCHOOL.mkdir(exist_ok=True)
    names = json.loads(NAMES.read_text(encoding="utf-8")) if NAMES.exists() else {}
    for m in all_:
        n = names.get(m["id"], {})
        folder = SCHOOL / f"{m['id']}_{n.get('opponent', 'unknown')}_{m['player']}"
        for old in SCHOOL.glob(f"{m['id']}_*"):      # its name has become known since
            if old != folder and old.is_dir():
                old.rename(folder)
        folder.mkdir(exist_ok=True)
        us, them = lesson(m["rows"], "us"), lesson(m["rows"], "them")
        for subject in us:
            (folder / f"{subject}.json").write_text(json.dumps({"we": us[subject], "opponent": them[subject]}, indent=1), encoding="utf-8")
        m["us"], m["them"], m["portrait"] = us, them, portrait(them)
        (folder / "opponent.json").write_text(json.dumps({"opponent": n.get("opponent"), "result": n.get("result"), "played by": m["player"],
                                                          "portrait": {f"{a}: {b}": v for (a, b), v in zip(PORTRAIT, m["portrait"])}}, indent=1), encoding="utf-8")
        m["folder"] = folder.name
    return all_


def weighted_fit(data, weight, steps=400, keep=0.01):
    """imitate.fit, but passes against similar opponents count more."""
    rows, mark = np.vstack([d["x"] for d in data]), np.concatenate([np.full(len(d["x"]), i) for i, d in enumerate(data)])
    mid_, wide = rows.mean(0), rows.std(0) + 1e-6
    z, n = (rows - mid_) / wide, len(data)
    took = np.zeros(len(rows))
    start = np.concatenate([[0], np.cumsum([len(d["x"]) for d in data])[:-1]])
    took[start + np.array([d["took"] for d in data])] = 1
    v, w = np.asarray(weight, float) / np.sum(weight), np.zeros(rows.shape[1])
    for _ in range(steps):
        s = z @ w
        e = np.exp(s - np.maximum.reduceat(s, start)[mark])
        p = e / np.bincount(mark, e, n)[mark]
        w -= 0.5 * (z.T @ ((p - took) * v[mark]) + keep * w)
    return mid_, wide, w


def examine(all_):
    """Pass by pass, on matches left out: does the opponent's portrait help to choose the way of playing?"""
    data = [d for d in imitate.gather() if d["who"] == "them" or d["match"].startswith("ai_")]
    owner = {}
    for d in data:
        key = d["match"].removeprefix("ai_")[:13]
        near = [m for m in all_ if m["id"] <= key]
        owner[id(d)] = near[-1]["id"] if near else None
    ids = [m["id"] for m in all_ if sum(owner[id(d)] == m["id"] for d in data) >= 10]
    known = {m["id"]: m["portrait"] for m in all_}
    data = [d for d in data if owner[id(d)] in ids]
    score = {"all lessons alike": [], "similar opponents first": []}
    for left in ids:
        train, test = [d for d in data if owner[id(d)] != left], [d for d in data if owner[id(d)] == left]
        a = dict(zip(ids, alike(known[left], [known[i] for i in ids])))
        for name, weight in (("all lessons alike", [1.0] * len(train)), ("similar opponents first", [0.15 + a[owner[id(d)]] for d in train])):
            m, s, w = weighted_fit(train, weight)
            for d in test:
                best = int(np.argmax(((d["x"] - m) / s) @ w))
                score[name].append(imitate.angle([d["mates"][best][k] - d["ball"][k] for k in (0, 1)], [d["mates"][d["took"]][k] - d["ball"][k] for k in (0, 1)]) < 15)
    PASSES.write_text(json.dumps([{"match": owner[id(d)], "x": d["x"].round(3).tolist(), "took": d["took"]} for d in data]))
    result = {k: (100 * float(np.mean(v)), len(v)) for k, v in score.items()}
    a, b = score["all lessons alike"], score["similar opponents first"]
    better, worse = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
    # the way for one kind of opponent is used only when that is clearly better, not by luck
    use = better - worse > 1.6 * math.sqrt(max(1, better + worse))
    EXAM.write_text(json.dumps({**result, "better": better, "worse": worse, "matches": len(ids), "use": bool(use)}, indent=1))
    return result, len(ids)


def opponent(trace):
    """During a match: whom is this opponent like, and how did the AI play against that one?"""
    rows = [r for r in load(trace) if "b" in r and "me" in r]
    if len(rows) < 600 or not PLAN.exists():
        return None
    me = portrait(lesson(rows, "them"))
    known = [m for m in json.loads(PLAN.read_text(encoding="utf-8")) if m["id"] != trace.stem[:13]]
    w = alike(me, [m["portrait"] for m in known])
    order = np.argsort(-w)
    out = {"trace": trace.name, "like": [(known[i]["match"], round(float(w[i]), 2)) for i in order[:3]]}
    taught = [i for i in order if known[i]["do"]]
    if taught:
        out["do"] = known[taught[0]]["do"]
    exam = json.loads(EXAM.read_text()) if EXAM.exists() else {}
    if exam.get("use") and PASSES.exists():
        near = dict(zip([m["id"] for m in known], w))
        data = [{"x": np.array(d["x"]), "took": d["took"], "w": 0.15 + near[d["match"]]} for d in json.loads(PASSES.read_text()) if d["match"] in near]
        if len(data) >= 150:
            mid_, wide, v = weighted_fit(data, [d["w"] for d in data])
            out["choice"] = {"mid": mid_.tolist(), "wide": wide.tolist(), "weights": v.tolist(), "studied": len(data)}
    part = NOW.with_suffix(".part")
    part.write_text(json.dumps(out, indent=1), encoding="utf-8")
    part.replace(NOW)
    return out


def plan(all_):
    """What worked against each kind of opponent; the bot looks up the most similar one."""
    out = []
    for m in all_:
        out.append({"id": m["id"], "match": m["folder"], "portrait": m["portrait"], "do": None if m["player"] != "ai" else {"seconds_on_ball": m["us"]["control"]["seconds on the ball"], "pass_forward": m["us"]["passing"]["forward"], "pass_length": m["us"]["passing"]["length"],
                                                                                "metres_a_second": m["us"]["attack"]["metres a second"], "wing": m["us"]["attack"]["by the wing %"], "nearest": m["us"]["defend"]["nearest"],
                                                                                "line_behind_ball": m["us"]["defend"]["line_behind_ball"], "shot_from": m["us"]["shooting"]["from"]}})
    PLAN.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    begin = time.time()
    all_ = write(matches())
    print(f"{len(all_)} matches in LOGS/school")
    for m in all_:
        u, t = m["us"], m["them"]
        print(f"  {m['folder']:38} we: past 70 m {u['attack']['past 70 m %']}%, men behind {u['defend']['men behind the ball, middle']}, passes {u['passing']['forward']} m forward, {u['shooting']['shots']} shots, lost {u['control']['lost %']}% |"
              f" they: line {t['defend']['line_behind_ball']} m, nearest {t['defend']['nearest']} m, {t['attack']['metres a second']} m/s, passes {t['passing']['forward']} m forward, {t['shooting']['shots']} shots")
    plan(all_)
    result, n = examine(all_)
    print(f"the same man as the AI, each of {n} matches left out in turn:", ", ".join(f"{k} {v[0]:.1f}% of {v[1]}" for k, v in result.items()), f"({time.time() - begin:.0f} s)")
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--opponent":
        print(opponent(Path(sys.argv[2])))
        sys.exit(0)
    sys.exit(0 if main() else 1)
