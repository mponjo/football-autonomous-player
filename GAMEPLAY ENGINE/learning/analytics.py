"""Performance over all recorded matches. Missing numbers are left out, never guessed."""
import math
import time
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "PERFORMANCE ANALYTICS" / "summary.md"
AVERAGES = {"goals_for": "Goals per match", "goals_against": "Goals conceded per match",
            "possession_percent": "Possession %", "pass_accuracy_percent": "Pass accuracy %",
            "tackles_won": "Tackles won per match", "defensive_errors": "Defensive errors per match"}


def interval(wins, total):
    """95% range for a rate (Wilson). Wide when there are few matches."""
    if not total:
        return None
    z, rate = 1.96, wins / total
    centre = (rate + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return round(max(0, centre - half), 2), round(min(1, centre + half), 2)


def summary(matches):
    known = [m for m in matches if m.get("completed") and m.get("goals_for") is not None and m.get("goals_against") is not None]
    wins = sum(m["goals_for"] > m["goals_against"] for m in known)
    result = {"finished_matches": len(known), "wins": wins,
              "draws": sum(m["goals_for"] == m["goals_against"] for m in known),
              "goal_difference": sum(m["goals_for"] - m["goals_against"] for m in known)}
    if known:
        result["win_rate"], result["win_rate_range_95"] = round(wins / len(known), 2), interval(wins, len(known))
    for key, label in AVERAGES.items():
        values = [m[key] for m in known if m.get(key) is not None]
        if values:
            result[label] = {"average": round(sum(values) / len(values), 2), "matches": len(values)}
    shooting = [m for m in known if m.get("shots")]
    if shooting:
        result["Shot conversion"] = round(sum(m["goals_for"] for m in shooting) / sum(m["shots"] for m in shooting), 2)
    if len(known) >= 10:
        def difference(part):
            return round(sum(m["goals_for"] - m["goals_against"] for m in part) / len(part), 2)
        result["goal_difference_per_match"] = {"last_5": difference(known[-5:]), "before": difference(known[:-5])}
    else:
        result["warning"] = "Fewer than 10 matches: too early to speak of a trend."
    return result


def write(matches):
    data = summary(matches)
    FILE.parent.mkdir(exist_ok=True)
    lines = [f"- {key.replace('_', ' ')}: {value}" for key, value in data.items()]
    FILE.write_text(f"# Performance\n\nUpdated {time.strftime('%Y-%m-%d %H:%M')} from match_history.json.\n\n"
                    + "\n".join(lines) + "\n", encoding="utf-8")
    return data
