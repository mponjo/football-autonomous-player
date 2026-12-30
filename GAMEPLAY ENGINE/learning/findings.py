"""A searchable knowledge base that keeps facts and ideas apart.

status      verified, hypothesis, experimental, failed or unknown
'verified' is refused without proof: an official source, or a finished experiment.
Agreement between guides is only a strong hypothesis, because guides copy each other.
"""
import json
import re
import time
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "TACTICAL KNOWLEDGE"
FILE = FOLDER / "findings.json"
STATUSES = ("verified", "hypothesis", "experimental", "failed", "unknown")


def load():
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else []


def _write(rows):
    FOLDER.mkdir(exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(FILE)
    for name, status, empty in (("SUCCESSFUL STRATEGIES.md", "verified", "Nothing has been proven in play yet."),
                                ("FAILED STRATEGIES.md", "failed", "Nothing has been disproven in play yet.")):
        chosen = [r for r in rows if r["status"] == status and r["category"] == "strategy"]
        lines = [f"- **{r['claim']}** ({r['updated']}; {'; '.join(r['sources'])})" for r in chosen] or [empty]
        (FOLDER / name).write_text(f"# {name[:-3].title()}\n\nWritten automatically from findings.json.\n\n"
                                   + "\n".join(lines) + "\n", encoding="utf-8")


def _check(status, confidence, sources, experiment):
    from learning import experiments
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    official = any(re.match(r"https://([\w-]+\.)*konami\.com/", s) for s in sources)
    proven = experiment is not None and experiments.finished(experiment)
    if status == "verified" and not (official or proven):
        raise ValueError("'verified' needs a KONAMI source or a finished experiment. Use 'hypothesis' instead.")
    if status == "failed" and not proven:
        raise ValueError("'failed' needs a finished experiment. One bad match is not proof; use 'experimental'.")


def add(claim, category, status, confidence, sources, experiment=None):
    """Add a finding, or update the one with the same claim. Earlier states are kept."""
    _check(status, confidence, sources, experiment)
    rows, today = load(), time.strftime("%Y-%m-%d")
    if experiment is not None:
        sources = [*sources, f"experiment {experiment}"]
    fresh = {"claim": claim.strip(), "category": category.strip().lower(), "status": status, "confidence": confidence,
             "sources": sources, "updated": today}
    for row in rows:
        if row["claim"].lower() == fresh["claim"].lower():
            row.setdefault("history", []).append({k: row[k] for k in ("status", "confidence", "updated")})
            row.update(fresh)
            _write(rows)
            return row
    row = {"id": max((r["id"] for r in rows), default=0) + 1, **fresh}
    _write(rows + [row])
    return row


def search(query="", status=None, limit=12):
    words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for row in load():
        if status and row["status"] != status:
            continue
        text = f"{row['claim']} {row['category']}".lower()
        hits = sum(word in text for word in words)
        if hits or not words:
            scored.append((hits, row["confidence"], row))
    scored.sort(key=lambda item: item[:2], reverse=True)
    return [row for _, _, row in scored[:limit]]
