"""LEARN: everything that must survive between sessions lives in these files."""
import json
import shutil
import time
from pathlib import Path

from learning import analytics, experiments, findings

ROOT = Path(__file__).resolve().parents[2]
LEARNING = ROOT / "LEARNING SYSTEM"
KNOWLEDGE = ROOT / "KNOWLEDGE BASE"
REPORTS = ROOT / "MATCH REPORTS"
BACKUPS = ROOT / "BACKUPS"
HISTORY = LEARNING / "match_history.json"
WEIGHTS = LEARNING / "engine_weights.json"

NOTES = {
    "memory": LEARNING / "learning_memory.md",
    "mistake": LEARNING / "mistakes_and_solutions.md",
    "improvement": LEARNING / "improvement_log.md",
    "performance": LEARNING / "performance_analysis.md",
    "tactics": KNOWLEDGE / "tactical_philosophy.md",
    "research": KNOWLEDGE / "professional_research.md",
}


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def matches():
    return read_json(HISTORY, {"matches": []})["matches"]


def add_note(kind, text):
    path = NOTES[kind]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n### {time.strftime('%Y-%m-%d %H:%M')}\n\n{text.strip()}\n")
    return path


def knowledge():
    """What Claude reads before playing: the tactics and lessons, then recent matches."""
    parts = []
    for path in (NOTES["tactics"], KNOWLEDGE / "gameplay_mechanics.md", NOTES["memory"], NOTES["mistake"]):
        text = path.read_text(encoding="utf-8")
        parts.append(f"## FILE: {path.name}\n{text if len(text) < 9000 else text[:5000] + chr(10) + '[...]' + chr(10) + text[-4000:]}")
    played = matches()
    brief = [{k: m.get(k) for k in ("id", "opponent", "goals_for", "goals_against", "formation", "playstyle",
                                    "mistakes", "next_plan")} for m in played[-5:]]
    parts.append("## RECENT MATCHES\n" + json.dumps(brief, indent=1, ensure_ascii=False))
    parts.append("## PERFORMANCE\n" + json.dumps(analytics.summary(played), ensure_ascii=False))
    parts.append("## UNRESOLVED WEAKNESSES\n" + json.dumps(weaknesses(played), ensure_ascii=False))
    parts.append("## RUNNING EXPERIMENT\n" + json.dumps(experiments.running(), ensure_ascii=False))
    ideas = [f"[{r['status']}, {r['confidence']:.0%}] {r['claim']}" for r in findings.search(limit=100)
             if r["status"] in ("verified", "failed") or r["confidence"] >= 0.6]
    parts.append("## STRONGEST FINDINGS (search_knowledge finds more)\n" + "\n".join(ideas))
    parts.append("## MEASURED ACTION RESULTS (estimates)\n" + json.dumps(read_json(WEIGHTS, {})))
    return "\n\n".join(parts)


def weaknesses(played):
    """Mistakes noted in the last five matches, latest first."""
    return [{"match": m["id"], "mistake": text} for m in reversed(played[-5:]) for text in m["mistakes"]][:8]


def record_match(match):
    """match holds only values read from the real screen; unknown values stay null."""
    history = read_json(HISTORY, {"matches": []})
    match = {"id": len(history["matches"]) + 1, "date": time.strftime("%Y-%m-%d %H:%M"), **match}
    history["matches"].append(match)
    write_json(HISTORY, history)

    def show(value):
        return "not available" if value is None else value

    def bullets(items):
        return "\n".join(f"- {item}" for item in items) or "- none noted"

    title = f"Match {match['id']}: {show(match['goals_for'])}-{show(match['goals_against'])} against {match['opponent']}"
    body = f"""# {title}

- Date: {match['date']}
- Finished: {'yes' if match['completed'] else 'no'}
- Formation and playstyle: {show(match.get('formation'))}, {show(match.get('playstyle'))}
- Possession: {show(match['possession_percent'])}
- Shots / on target: {show(match.get('shots'))} / {show(match.get('shots_on_target'))}
- Pass accuracy: {show(match.get('pass_accuracy_percent'))}
- Tackles won: {show(match.get('tackles_won'))}
- Screenshot of the result: {match['evidence']}

## What worked
{bullets(match['strengths'])}

## Three biggest mistakes
{bullets(match['mistakes'])}

## The opponent
{match.get('opponent_notes') or 'No notes'}

## Plan for the next match
{match['next_plan']}

## Engine numbers (estimated from the video, not official game statistics)
```json
{json.dumps(match['engine'], indent=1)}
```
"""
    report = REPORTS / f"match_{match['id']:03d}_{time.strftime('%Y%m%d')}.md"
    report.write_text(body, encoding="utf-8")
    add_note("performance", f"**{title}**\n\nWorked:\n{bullets(match['strengths'])}")
    if match["mistakes"]:
        add_note("mistake", f"From match {match['id']}:\n{bullets(match['mistakes'])}\n\nPlan: {match['next_plan']}")
    add_note("improvement", f"After match {match['id']}: {match['next_plan']}")
    analytics.write(history["matches"])
    return match, report


def backup():
    """One copy per day of the learning, knowledge and settings."""
    target = BACKUPS / time.strftime("%Y-%m-%d")
    for folder in ("LEARNING SYSTEM", "KNOWLEDGE BASE", "CONFIG", "TACTICAL KNOWLEDGE", "EXPERIMENTS",
                   "OPPONENT PROFILES", "PERFORMANCE ANALYTICS"):
        if not (ROOT / folder).is_dir():
            continue
        shutil.copytree(ROOT / folder, target / folder, dirs_exist_ok=True)
    return target
