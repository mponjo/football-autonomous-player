"""The window of the training library: folders, videos, strategies, opponents, the examination.

It only reads videos and notes. It never touches the phone.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "GAMEPLAY ENGINE"), str(ROOT / "AUTOMATION")]
import strategy  # noqa: E402

BG, CARD, TEXT, MUTED, ACCENT = "#0d1526", "#17223a", "#f2f5fa", "#9fb0cc", "#ffe14d"
FONT = "Segoe UI"
VIDEOS = [("Screen recordings", "*.mp4 *.mkv *.mov *.avi *.webm"), ("All files", "*.*")]


def book():
    try:
        return json.loads(strategy.BOOK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def percent(v, sign=False):
    return "-" if v is None else f"{100 * v:+.0f}" if sign else f"{100 * v:.0f}%"


class Library:
    TABS = {
        "Folders": (("Folder", 270), ("Collects", 120), ("Matches", 70), ("Events", 70), ("Worked", 70), ("Strategies", 80), ("Status", 150)),
        "Strategies": (("Strategy", 300), ("Attacks", 70), ("Worked", 70), ("Better by (points)", 120), ("Uncertainty", 90), ("Verdict", 100), ("Fails mostly by", 200)),
        "Opponents": (("Match", 120), ("Opponent", 110), ("My team led by", 110), ("Attacks", 70), ("Style", 420)),
        "Matches": (("Match", 260), ("Past 70 m", 80), ("Men behind ball", 110), ("Pass forward", 100), ("Pass arrives", 90), ("Shots", 60), ("Their shots", 80)),
    }

    def __init__(self, parent):
        self.top = tk.Toplevel(parent, bg=BG)
        self.top.title("Training library")
        self.top.geometry("980x620")
        self.news, self.job = queue.Queue(), None
        self.head = tk.Label(self.top, bg=BG, fg=TEXT, font=(FONT, 12), justify="left", anchor="w", wraplength=940)
        self.head.pack(fill="x", padx=16, pady=(12, 6))
        style = ttk.Style(self.top)
        style.theme_use("clam")
        style.configure("Lib.Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT, rowheight=25, font=(FONT, 10), borderwidth=0)
        style.configure("Lib.Treeview.Heading", background=BG, foreground=MUTED, font=(FONT, 10, "bold"), relief="flat")
        style.map("Lib.Treeview", background=[("selected", "#2c4170")], foreground=[("selected", TEXT)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD, foreground=TEXT, padding=(14, 6), font=(FONT, 10))
        style.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "#1a1a1a")])
        row = tk.Frame(self.top, bg=BG)
        row.pack(side="bottom", pady=12)
        self.buttons = {}
        for label, action in (("Import videos", self.videos), ("New folder", self.folder), ("Study everything again", self.study), ("Open folder", self.show_folder)):
            b = tk.Button(row, text=label, command=action, bg=CARD, fg=TEXT, activebackground=CARD, activeforeground=TEXT, relief="flat", cursor="hand2", font=(FONT, 10, "bold"))
            b.pack(side="left", padx=6, ipadx=10, ipady=4)
            self.buttons[label] = b
        self.line = tk.Label(self.top, bg=BG, fg=MUTED, font=(FONT, 10), wraplength=940, text="Videos are only watched. Nothing here plays or touches the phone.")
        self.line.pack(side="bottom")
        pages = ttk.Notebook(self.top)
        pages.pack(fill="both", expand=True, padx=16)
        self.tables = {}
        for name, columns in self.TABS.items():
            page = tk.Frame(pages, bg=CARD)
            pages.add(page, text=name)
            t = ttk.Treeview(page, columns=[c for c, _ in columns], show="headings", style="Lib.Treeview")
            for c, w in columns:
                t.heading(c, text=c, anchor="w")
                t.column(c, width=w, anchor="w")
            bar = tk.Scrollbar(page, command=t.yview)
            t.configure(yscrollcommand=bar.set)
            bar.pack(side="right", fill="y")
            t.pack(fill="both", expand=True)
            self.tables[name] = t
        self.pages = pages
        self.fill()
        self.poll()

    def fill(self):
        folders, b = strategy.open_library(), book()
        for t in self.tables.values():
            t.delete(*t.get_children())
        for name, f in folders.items():
            c = b.get("folders", {}).get(name, {})
            self.tables["Folders"].insert("", "end", iid=name, values=(name, f.get("collects") or "by hand", c.get("matches", 0), c.get("events", 0), c.get("worked", 0), c.get("strategies", 0), c.get("status", "not studied yet")))
        for s in b.get("strategies", []):
            self.tables["Strategies"].insert("", "end", values=(s["name"], s["attacks"], percent(s["rate"]), percent(s["lift"], True), "+-" + percent(s["unsure"])[:-1], s["verdict"], ", ".join(f"{k} {v}" for k, v in list(s["fails by"].items())[:2])))
        for i, o in b.get("opponents", {}).items():
            self.tables["Opponents"].insert("", "end", values=(i, o["opponent"], o["player"], o["attacks"], ", ".join(o["style"])))
        for d in sorted(p for p in strategy.SCHOOL.glob("*_*") if p.is_dir()):
            try:
                a, e, p, s = (json.loads((d / f"{k}.json").read_text(encoding="utf-8")) for k in ("attack", "defend", "passing", "shooting"))
            except (OSError, ValueError):
                continue
            show = (lambda v, unit="": "-" if v is None else f"{v}{unit}")
            self.tables["Matches"].insert("", "end", values=(d.name, show(a["we"]["past 70 m %"], "%"), show(e["we"]["men behind the ball, middle"]), show(p["we"]["forward"], " m"), show(p["we"]["arrive %"], "%"), s["we"]["shots"], s["opponent"]["shots"]))
        if not b:
            self.head.config(text="Nothing has been studied yet. Import videos or let the AI play a match while it is watched.")
            return
        x = b["exam"]
        said = "The bot uses the strategies." if b["use"] else "The strategies are not proven yet, so the bot does not use them."
        self.head.config(text=f"{b['matches']} matches, {b['attacks']} attacks studied, {len(b['strategies'])} strategies. Last study {b['made']}.\n"
                              f"Test on matches left out: recommended attacks {percent(x['recommended']['lift'], True)} points, the others {percent(x['others']['lift'], True)}. {said}")

    def chosen(self):
        s = self.tables["Folders"].selection()
        return s[0] if s else None

    def videos(self):
        paths = filedialog.askopenfilenames(parent=self.top, title="Choose one or more recorded matches", filetypes=VIDEOS)
        if paths:
            self.run(["--import", self.chosen() or "19_MIXED_TACTICAL_MATCHES", *paths], f"Watching {len(paths)} video(s). A match takes a few minutes.")

    def folder(self):
        name = simpledialog.askstring("New folder", "Name of the training folder:", parent=self.top)
        if name:
            try:
                strategy.new_folder(name)
            except ValueError as exc:
                messagebox.showerror("New folder", str(exc), parent=self.top)
            self.fill()

    def show_folder(self):
        os.startfile(strategy.LIBRARY / (self.chosen() or ""))

    def study(self):
        self.run([], "Studying all matches again...")

    def run(self, arguments, words):
        """In a process of its own, so the window stays alive."""
        if self.job:
            return
        self.line.config(text=words)
        for b in self.buttons.values():
            b.config(state="disabled")
        self.job = subprocess.Popen([sys.executable.replace("pythonw", "python"), "-u", "-W", "ignore", str(ROOT / "GAMEPLAY ENGINE" / "strategy.py"), *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        def listen(job):
            for text in job.stdout:
                self.news.put(text.strip())
            self.news.put(("done", job.wait()))
        threading.Thread(target=listen, args=(self.job,), daemon=True).start()

    def poll(self):
        if not self.top.winfo_exists():
            return
        while not self.news.empty():
            n = self.news.get()
            if isinstance(n, tuple):
                self.job = None
                for b in self.buttons.values():
                    b.config(state="normal")
                if n[1]:
                    self.line.config(text="It did not finish. Last words: " + self.line.cget("text"))
                self.fill()
            elif n:
                self.line.config(text=n)
        self.top.after(300, self.poll)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    window = Library(root)
    window.top.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
