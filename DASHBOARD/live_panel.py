"""The live learning panel at the top of the dashboard. It shows what live.py wrote down, nothing else."""
import json
import os
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "LOGS" / "live"
STOP = ROOT / "LOGS" / "STOP_WATCHING"
CARD, TEXT, MUTED, GOOD, BAD, WAIT = "#17223a", "#f2f5fa", "#9fb0cc", "#3ddc97", "#ff6b6b", "#f5c451"
FONT = "Segoe UI"
STEPS = ("OBSERVED", "EXTRACTED", "SAVED", "VALIDATED", "INTEGRATED", "PERFORMANCE CONFIRMED")
PARTS = (["watch.py", "--who", "ai"], ["live.py"], ["watch.py", "--teach"])      # the recorder, the live lessons, the long studies after a match


def alive():
    try:
        return time.time() - (LIVE / "alive").stat().st_mtime < 20
    except OSError:
        return False


def state():
    try:
        return json.loads((LIVE / "now.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class LivePanel(tk.Frame):
    def __init__(self, parent, say=lambda words: None):
        super().__init__(parent, bg=CARD, padx=16, pady=8)
        self.say, self.started = say, 0.0
        top = tk.Frame(self, bg=CARD)
        top.pack(fill="x")
        self.title = tk.Label(top, bg=CARD, fg=TEXT, font=(FONT, 13, "bold"), text="LIVE MATCH OBSERVATION")
        self.title.pack(side="left")
        self.button = tk.Button(top, text="Watch and learn", command=self.switch, bg="#0d1526", fg=TEXT, activebackground="#0d1526", activeforeground=TEXT, relief="flat", cursor="hand2", font=(FONT, 9, "bold"))
        self.button.pack(side="right", ipadx=8)
        self.count = self.line(MUTED, 9)
        self.lesson = self.line(TEXT, 10)
        self.know = self.line(TEXT, 10)
        steps = tk.Frame(self, bg=CARD)
        steps.pack(fill="x", pady=(3, 3))
        self.steps = {}
        for s in STEPS:
            self.steps[s] = tk.Label(steps, text=s, bg=CARD, fg=MUTED, font=(FONT, 8, "bold"))
            self.steps[s].pack(side="left", padx=(0, 12))
        self.log = tk.Text(self, height=5, bg="#0d1526", fg=TEXT, font=(FONT, 9), relief="flat", wrap="none", state="disabled", cursor="arrow")
        self.log.pack(fill="x")
        for name, colour in (("good", GOOD), ("bad", BAD), ("news", WAIT)):
            self.log.tag_config(name, foreground=colour)
        self.shown = None
        self.tick()

    def line(self, colour, size):
        x = tk.Label(self, bg=CARD, fg=colour, font=(FONT, size), anchor="w", justify="left", wraplength=880)
        x.pack(fill="x")
        return x

    def tick(self):
        self.show(state(), alive())
        self.after(1500, self.tick)

    def show(self, now, running):
        self.button.config(text="Stop watching" if running else "Watch and learn")
        last = now.get("last") or []
        live = running and now.get("watching") and time.time() - now.get("updated", 0) < 60
        self.title.config(text="LIVE MATCH OBSERVATION" + ("  \u25cf learning now" if live else "  \u25cf waiting for a match" if running else "  \u25cb not watching"), fg=GOOD if live else WAIT if running else MUTED)
        if not now:
            self.count.config(text="Nothing has been watched yet. Open a match, press the game's robot button and then Watch and learn.")
            return
        who = now.get("opponent") or {}
        goals = now.get("goals", {})
        self.count.config(text=f"SCORE {goals.get('us', 0)}-{goals.get('them', 0)}. Match {now['match']} against {who.get('opponent', 'unknown')} ({', '.join(who.get('style', ['style not known yet']))}): {now['events']} events, {now['new']} new techniques, {now['changed']} judgements changed. "
                               f"Library: {now['techniques']} techniques, {now['validated']} validated, {now['integrated']} used by the bot, {now['confirmed']} confirmed in its play.")
        if not last:
            return
        e = last[-1]
        self.lesson.config(text=f"[{e['clock']}] OBSERVED, {e['who']}: {e['happened']}. RESULT: {e['result']}.")
        self.know.config(text=f"{'NEW TECHNIQUE' if e['new'] else 'TECHNIQUE'}: {e['technique']}. KNOWLEDGE: {e['knowledge']}. WHY IT MATTERS: {e['why']} CATEGORY: {e['folder']}")
        for s, label in self.steps.items():
            label.config(fg=GOOD if s in e["status"] else MUTED, text=("\u2713 " if s in e["status"] else "") + s)
        key = (e["t"], len(last))
        if key != self.shown:
            self.shown = key
            self.log.config(state="normal")
            self.log.delete("1.0", "end")
            for x in reversed(last[:-1]):
                self.log.insert("end", f"[{x['clock']}] {x['who']}: {x['happened'] if x['id'] in ('opponent', 'goal') else x['technique']}: {x['result']} ({x['verdict']})\n", "news" if x["new"] or x["id"] in ("opponent", "goal") else "good" if x["worked"] else "bad")
            self.log.config(state="disabled")

    def switch(self):
        """Starts or ends the watching. It only looks at the phone."""
        if alive():
            STOP.touch()
            self.say("The watching ends. What was learned is saved.")
            return
        if time.time() - self.started < 30:                  # it is still starting
            return
        self.started = time.time()
        STOP.unlink(missing_ok=True)
        for part in PARTS:
            with (ROOT / "LOGS" / f"{part[0][:-3]}{part[1].strip('-') if len(part) == 2 else ''}.log").open("a", encoding="utf-8") as log:
                subprocess.Popen([sys.executable.replace("pythonw", "python"), "-u", "-W", "ignore", str(ROOT / "GAMEPLAY ENGINE" / part[0]), *part[1:]], stdout=log, stderr=log, cwd=ROOT,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.say("Watching. Open a match and press the game's robot button. Nothing here touches the phone.")
