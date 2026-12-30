"""Fair comparisons between two tactics.

Variants are played in alternating pairs, so changes over time hit both equally.
A verdict needs enough matches for both. One win never proves anything.
"""
import json
import math
import time
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "EXPERIMENTS" / "experiments.json"
MIN_MATCHES = 8       # for each variant
CERTAINTY = 0.95


def _load():
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else []


def _save(rows):
    FILE.parent.mkdir(exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(FILE)


def chance_b_better(wins_a, tries_a, wins_b, tries_b):
    """Probability that B's true success rate is above A's, starting from no opinion."""
    steps = 400
    grid = [(i + 0.5) / steps for i in range(steps)]

    def curve(wins, tries):
        logs = [wins * math.log(p) + (tries - wins) * math.log(1 - p) for p in grid]
        top = max(logs)
        weights = [math.exp(v - top) for v in logs]
        total = sum(weights)
        return [w / total for w in weights]
    a, b = curve(wins_a, tries_a), curve(wins_b, tries_b)
    below, result = 0.0, 0.0
    for pa, pb in zip(a, b):
        result += pb * (below + pa / 2)
        below += pa
    return result


def verdict(experiment):
    count = {v: [m["success"] for m in experiment["results"] if m["variant"] == v] for v in "AB"}
    a, b = count["A"], count["B"]
    better = chance_b_better(sum(a), len(a), sum(b), len(b)) if a and b else 0.5
    data = {"A": f"{sum(a)}/{len(a)}", "B": f"{sum(b)}/{len(b)}", "chance_B_better": round(better, 3)}
    if min(len(a), len(b)) < MIN_MATCHES:
        return {**data, "verdict": "not enough matches",
                "needed": f"{MIN_MATCHES} each, {MIN_MATCHES - min(len(a), len(b))} more for the shorter side"}
    if better > CERTAINTY:
        return {**data, "verdict": "B is better"}
    if better < 1 - CERTAINTY:
        return {**data, "verdict": "A is better"}
    return {**data, "verdict": "no clear difference"}


def create(question, hypothesis, variant_a, variant_b, success_means):
    rows = _load()
    if any(row["status"] == "running" for row in rows):
        raise ValueError("Finish or close the running experiment first. Two at once would mix their effects.")
    row = {"id": len(rows) + 1, "started": time.strftime("%Y-%m-%d"), "question": question, "hypothesis": hypothesis,
           "A": variant_a, "B": variant_b, "success_means": success_means, "status": "running", "results": []}
    _save(rows + [row])
    return row


def running():
    """The running experiment and the variant to play next."""
    for row in _load():
        if row["status"] == "running":
            order = "ABBA"  # balanced, so neither side always goes first
            variant = order[len(row["results"]) % 4]
            return {**row, "play_next": variant, "play_next_means": row[variant], "so_far": verdict(row)}
    return None


def add_result(variant, success, match_id):
    rows = _load()
    for row in rows:
        if row["status"] == "running":
            if variant not in ("A", "B"):
                raise ValueError("variant must be A or B")
            if any(r["match"] == match_id for r in row["results"]):
                raise ValueError(f"Match {match_id} is already counted")
            row["results"].append({"match": match_id, "variant": variant, "success": bool(success)})
            outcome = verdict(row)
            if outcome["verdict"] in ("A is better", "B is better"):
                row.update(status="finished", conclusion=outcome)
            _save(rows)
            return outcome
    raise ValueError("No experiment is running")


def close(reason):
    rows = _load()
    for row in rows:
        if row["status"] == "running":
            row.update(status="closed", conclusion={**verdict(row), "closed_because": reason})
            _save(rows)
            return row["conclusion"]
    raise ValueError("No experiment is running")


def finished(number):
    """The experiment, if it reached a clear verdict."""
    return next((r for r in _load() if r["id"] == number and r["status"] == "finished"), None)
