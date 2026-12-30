"""The launch dashboard. Every light shows the result of a real check."""
import queue
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]

from adb_controller.adb import Adb, PhoneError, find_tool, load_config  # noqa: E402
from connection_manager import claude_launcher, phones, session  # noqa: E402
from learning import store  # noqa: E402
from live_panel import LivePanel  # noqa: E402

BG, CARD, TEXT, MUTED = "#0d1526", "#17223a", "#f2f5fa", "#9fb0cc"
GOOD, BAD, WAIT, ACCENT = "#3ddc97", "#ff6b6b", "#f5c451", "#ffe14d"
FONT = "Segoe UI"
QUESTION = """ARE YOU READY TO START eFOOTBALL?

Please make sure that:

1. Your {phone} is connected.
2. eFootball is open.
3. You have navigated to the desired gameplay environment.
4. The game is ready for the AI to take control.

Offline matches against the AI only. KONAMI's terms forbid automated play, so this account could be banned.

Do you want the bot to begin playing?"""


PLAYER = ROOT / "LOGS" / "player.txt"          # read by autoplay.who_plays
PLAYERS = {"bot": "Bot", "clone": "Clone (copies the AI)"}


def check_all():
    """name -> (state, message). state: good, bad or wait."""
    result = {}
    phone_ok = False
    try:
        adb = Adb()
        result["ADB"] = ("good", "Ready")
        try:
            adb.check()
            phone_ok = True
            level = adb.battery()
            low = level < load_config("settings.json")["minimum_battery_percent"]
            result["Phone"] = ("wait" if low else "good", f"Connected, battery {level}%" + (" - charge it first" if low else ""))
            in_front = adb.foreground() == adb.cfg["game_package"]
            result["eFootball"] = ("good", "Open on the phone") if in_front else ("wait", "Not open yet")
        except PhoneError as exc:
            result["Phone"] = ("bad", str(exc))
            result["eFootball"] = ("wait", "Waiting for the phone")
    except PhoneError as exc:
        result["ADB"] = result["Phone"] = ("bad", str(exc))
        result["eFootball"] = ("wait", "Waiting for the phone")
    try:
        find_tool("scrcpy.exe"), find_tool("scrcpy-server")
        result["scrcpy"] = ("good", "Ready")
    except PhoneError as exc:
        result["scrcpy"] = ("bad", str(exc))

    status = store.read_json(session.BRIDGE_STATUS, {})
    if time.time() - status.get("time", 0) < 10:
        word = "Playing now" if status.get("playing") else "Connected to Claude"
        result["Automation bridge"] = ("good", word)
    else:
        result["Automation bridge"] = ("good" if phone_ok else "wait", "Installed, starts with Claude")

    exe = claude_launcher.find_claude()
    if not exe:
        result["Claude Code"] = ("wait", "Not found. The bot plays without it")
    elif claude_launcher.is_signed_in(exe):
        result["Claude Code"] = ("good", "Signed in")
    else:
        result["Claude Code"] = ("wait", "Not signed in. The bot plays without it")
    try:
        result["Learning database"] = ("good", f"{len(store.matches())} matches saved")
    except ValueError:
        result["Learning database"] = ("bad", "match_history.json is damaged; restore it from BACKUPS")
    return result


class Dashboard:
    NAMES = ("Phone", "eFootball", "ADB", "scrcpy", "Automation bridge", "Claude Code", "Learning database")

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("eFootball Playing Trial")
        self.root.configure(bg=BG)
        self.root.geometry(f"960x{min(980, self.root.winfo_screenheight() - 90)}")
        self.root.minsize(760, 640)
        self.results = queue.Queue()
        self.checking = False
        self.busy = False
        self.recheck = False
        tk.Label(self.root, text="PROJECT: eFOOTBALL PLAYING TRIAL", bg=BG, fg=TEXT,
                 font=(FONT, 15, "bold")).pack(pady=(8, 4))
        self.live = LivePanel(self.root, lambda words: self.say(words, GOOD))
        self.live.pack(fill="x", padx=26, pady=(0, 8))
        picker = tk.Frame(self.root, bg=BG)
        picker.pack(pady=(0, 8))
        tk.Label(picker, text="Phone:", bg=BG, fg=MUTED, font=(FONT, 10)).pack(side="left", padx=(0, 6))
        self.phone_buttons = {}
        for phone, (_, label, _) in phones.PHONES.items():
            button = self._button(label, lambda phone=phone: self.choose_phone(phone), CARD, TEXT, 10, picker)
            button.pack(side="left", padx=4, ipadx=8, ipady=2)
            self.phone_buttons[phone] = button
        self.mark_phone()
        tk.Label(picker, text="Play with:", bg=BG, fg=MUTED, font=(FONT, 10)).pack(side="left", padx=(24, 6))
        self.player_buttons = {}
        for player, label in PLAYERS.items():
            button = self._button(label, lambda player=player: self.choose_player(player), CARD, TEXT, 10, picker)
            button.pack(side="left", padx=4, ipadx=8, ipady=2)
            self.player_buttons[player] = button
        self.mark_player()

        body = tk.Frame(self.root, bg=BG)
        body.columnconfigure((0, 1), weight=1, uniform="half")
        self.lights = self._card(body, "Connections", self.NAMES, 0)
        self.facts = self._card(body, "Project", ("Project status", "Research", "Latest match", "Matches completed",
                                                  "Last learning update", "Latest tactics"), 1)

        self.message = tk.Label(self.root, text="Checking everything...", bg=BG, fg=MUTED, font=(FONT, 11), wraplength=700)

        self.start_button = self._button("START GAMEPLAY", self.ask, ACCENT, "#1a1a1a", 14)

        row = tk.Frame(self.root, bg=BG)
        for label, action in (("STOP PLAYING", self.stop), ("Training library", self.library), ("Play with Claude", self.ask_claude), ("Sign in to Claude", self.sign_in),
                              ("Check again", self.refresh)):
            self._button(label, action, CARD, TEXT, 10, row).pack(side="left", padx=6, ipadx=8, ipady=3)
        # The buttons claim their space first, so a small screen never hides them.
        row.pack(side="bottom", pady=9)
        self.start_button.pack(side="bottom", ipadx=30, ipady=3)
        self.message.pack(side="bottom", pady=4)
        body.pack(fill="both", expand=True, padx=20)
        self.refresh()
        self.root.after(200, self.poll)
        self.root.after(8000, self.auto_refresh)

    def _button(self, label, action, bg, fg, size, parent=None):
        return tk.Button(parent or self.root, text=label, command=action, bg=bg, fg=fg, activebackground=bg,
                         activeforeground=fg, relief="flat", cursor="hand2", font=(FONT, size, "bold"))

    @staticmethod
    def _card(parent, title, names, column):
        card = tk.Frame(parent, bg=CARD, padx=16, pady=6)
        card.grid(row=0, column=column, sticky="nsew", padx=6)
        tk.Label(card, text=title, bg=CARD, fg=TEXT, font=(FONT, 11, "bold")).pack(anchor="w", pady=(0, 2))
        labels = {}
        rows = tk.Frame(card, bg=CARD)                    # name and value side by side: the live panel needs the height
        rows.pack(anchor="w")
        for i, name in enumerate(names):
            tk.Label(rows, text=name, bg=CARD, fg=MUTED, font=(FONT, 9)).grid(row=i, column=0, sticky="nw", padx=(0, 10))
            labels[name] = tk.Label(rows, text="...", bg=CARD, fg=TEXT, font=(FONT, 9), wraplength=250, justify="left")
            labels[name].grid(row=i, column=1, sticky="w")
        return labels

    def mark_phone(self):
        """Light up the chosen phone."""
        chosen = phones.selected()
        self.phone = phones.PHONES[chosen][0]
        for phone, button in self.phone_buttons.items():
            bg, fg = (ACCENT, "#1a1a1a") if phone == chosen else (CARD, TEXT)
            button.config(bg=bg, fg=fg, activebackground=bg, activeforeground=fg)

    def choose_phone(self, phone):
        if self.busy:
            return
        try:
            name = phones.select(phone)
        except PhoneError as exc:
            self.say(str(exc), BAD)
            return
        self.mark_phone()
        self.lights["Phone"].config(text="\u25cf Checking...", fg=WAIT)
        self.say(f"{name} chosen. Connect it with the USB cable.", GOOD)
        self.recheck = self.checking  # a check already running still looks at the old phone
        self.refresh()

    def mark_player(self):
        """Light up who plays: the bot, unless the clone was chosen."""
        try:
            chosen = "clone" if PLAYER.read_text(encoding="utf-8").strip() == "clone" else "bot"
        except OSError:
            chosen = "bot"
        for player, button in self.player_buttons.items():
            bg, fg = (ACCENT, "#1a1a1a") if player == chosen else (CARD, TEXT)
            button.config(bg=bg, fg=fg, activebackground=bg, activeforeground=fg)

    def choose_player(self, player):
        """A match that is running takes the new player within seconds."""
        try:
            PLAYER.write_text(player, encoding="utf-8")
        except OSError as exc:
            self.say(f"The choice could not be saved: {exc}", BAD)
            return
        self.mark_player()
        self.say({"bot": "The bot plays: its own rules and the lessons that proved themselves.",
                  "clone": "The clone plays: it copies the game's AI. In its first match it was weaker than the bot (0-4)."}[player], GOOD)

    def background(self, kind, work):
        def run():
            try:
                self.results.put((kind, work(), None))
            except Exception as exc:
                (ROOT / "LOGS" / "dashboard_error.log").write_text(traceback.format_exc(), encoding="utf-8")
                self.results.put((kind, None, str(exc)))
        threading.Thread(target=run, daemon=True).start()

    def refresh(self):
        if not self.checking:
            self.checking = True
            self.background("check", check_all)

    def auto_refresh(self):
        self.refresh()
        self.root.after(8000, self.auto_refresh)

    def poll(self):
        while not self.results.empty():
            kind, value, error = self.results.get()
            if kind == "check":
                self.checking = False
                if self.recheck:
                    self.recheck = False
                    self.refresh()
                elif value:
                    self.show(value)
                else:
                    self.say(f"The check failed: {error}", BAD)
            elif kind == "news":
                self.say(value, GOOD)
            elif kind == "start":
                self.busy = False
                self.start_button.config(state="normal")
                self.say(error or value, BAD if error else GOOD)
        self.root.after(200, self.poll)

    def say(self, words, colour=MUTED):
        self.message.config(text=words, fg=colour)

    def show(self, status):
        for name, (state, words) in status.items():
            self.lights[name].config(text="\u25cf " + words, fg={"good": GOOD, "bad": BAD, "wait": WAIT}[state])
        problems = [name for name, (state, _) in status.items() if state == "bad"]
        self.facts["Project status"].config(text="Needs attention: " + ", ".join(problems) if problems else "Ready")
        research = store.NOTES["research"]
        self.facts["Research"].config(text=f"Saved {time.strftime('%d %b %Y', time.localtime(research.stat().st_mtime))}"
                                      if research.exists() else "Not done")
        played = store.matches()
        done = [m for m in played if m["completed"]]
        self.facts["Matches completed"].config(text=str(len(done)))
        last = played[-1] if played else None
        self.facts["Latest match"].config(
            text=f"{last['goals_for']}-{last['goals_against']} against {last['opponent']}, {last['date']}" if last else "None yet")
        newest = max(p.stat().st_mtime for p in store.LEARNING.iterdir())
        self.facts["Last learning update"].config(text=time.strftime("%d %b %Y %H:%M", time.localtime(newest)))
        tactics = load_config("gameplay_preferences.json")
        self.facts["Latest tactics"].config(text=f"{tactics['formation']}, {tactics['team_playstyle']}")
        if not self.busy and self.message.cget("text").startswith("Checking"):
            self.say("Open an offline match on the phone, then press START GAMEPLAY.")

    def ask_claude(self):
        self.ask(with_claude=True)

    def ask(self, with_claude=False):
        """The confirmation window. Closing it counts as NOT NOW."""
        if self.busy:
            return
        window = tk.Toplevel(self.root, bg=CARD, padx=26, pady=20)
        window.title("Start eFootball?")
        window.transient(self.root)
        tk.Label(window, text=QUESTION.format(phone=self.phone), bg=CARD, fg=TEXT, font=(FONT, 12),
                 justify="left", wraplength=520).pack()
        row = tk.Frame(window, bg=CARD)
        row.pack(pady=(18, 0))

        def answer(yes):
            window.destroy()
            if yes:
                self.begin(with_claude)
            else:
                self.say("Nothing was started. The project stays ready.")
        self._button("YES, START PLAYING", lambda: answer(True), ACCENT, "#1a1a1a", 12, row).pack(side="left", padx=8, ipadx=10, ipady=5)
        self._button("NOT NOW", lambda: answer(False), BG, TEXT, 12, row).pack(side="left", padx=8, ipadx=10, ipady=5)
        window.protocol("WM_DELETE_WINDOW", lambda: answer(False))
        window.grab_set()
        self.dialog = window

    def begin(self, with_claude=False):
        self.busy = True
        self.start_button.config(state="disabled")
        self.say("Checking the phone and starting Claude..." if with_claude else "Checking the phone and the match...", WAIT)
        self.background("start", start_session if with_claude else lambda: play_here(lambda text: self.results.put(("news", text, None))))

    def library(self):
        """Folders, videos, strategies and opponents. It only reads."""
        from library import Library
        self.books = Library(self.root)

    def stop(self):
        (ROOT / "LOGS" / "STOP_PLAYING").touch()          # the league too, not only this match
        session.revoke()
        self.say("Stopped. Nothing can touch the phone until you press START GAMEPLAY again.", WAIT)

    def sign_in(self):
        exe = claude_launcher.find_claude()
        if not exe:
            messagebox.showerror("Claude Code", "Claude Code was not found. Install the Claude desktop app first.")
            return
        claude_launcher.open_window([exe, "auth", "login"])
        self.say("Finish signing in inside the new window, then press Check again.", WAIT)


def play_here(say):
    """Play one match on this computer, without Claude. Returns when the match ends or STOP is pressed."""
    import autoplay
    import league

    if league.is_on():
        raise PhoneError("The bot is already switched on and waits for the match. Open the match on the phone; START is not needed.")
    if time.time() - store.read_json(session.BRIDGE_STATUS, {}).get("time", 0) < 10:
        raise PhoneError("A gameplay session with Claude is open. Close its window first.")
    adb = Adb()
    adb.check()
    if adb.battery() < load_config("settings.json")["minimum_battery_percent"]:
        raise PhoneError(f"The phone battery is at {adb.battery()}%. Charge it before playing.")
    if autoplay.somebody_plays(adb):         # before grant(): the end of this function would take the permission from the other one
        raise PhoneError("The bot is already playing (the league is running). There is nothing to start.")
    session.grant()
    try:
        say("Playing. Leave the phone alone. Press STOP PLAYING at any time.")
        result = autoplay.main(log=say)
    finally:
        stopped = not session.is_granted()
        session.revoke()
    done = result["actions"]
    words = f"{done.get('pass', 0) + done.get('through', 0)} passes, {done.get('shoot', 0)} shots tried"
    if stopped:
        return f"Stopped by you. {words}."
    return f"The match is over: {words}. The result is on the phone and saved in LOGS."


def start_session(open_window=claude_launcher.open_window):
    """Everything that happens after YES. Raises a readable error if anything is not ready."""
    from screen_capture import capture
    from scrcpy_manager.link import ScrcpyLink

    status = store.read_json(session.BRIDGE_STATUS, {})
    if time.time() - status.get("time", 0) < 10:
        raise PhoneError("A gameplay session is already open. Close its window first.")
    adb = Adb()
    adb.check()
    if adb.battery() < load_config("settings.json")["minimum_battery_percent"]:
        raise PhoneError(f"The phone battery is at {adb.battery()}%. Charge it before playing.")
    if adb.foreground() != adb.cfg["game_package"]:
        raise PhoneError("eFootball is not open on the phone. Open it, go to an offline match and try again.")
    exe = claude_launcher.find_claude()
    if not exe or not claude_launcher.is_signed_in(exe):
        raise PhoneError("Claude Code is not signed in. Press 'Sign in to Claude' once, then try again.")
    link = ScrcpyLink(adb).start()
    try:
        capture.save(link.frame, "session_start")
    finally:
        link.stop()
    store.backup()
    claude_launcher.write_bridge_config()
    session.grant()
    try:
        open_window(claude_launcher.play_command(exe))
    except OSError:
        session.revoke()
        raise
    return "Claude is starting in a new window and will take control. Press STOP PLAYING at any time."


if __name__ == "__main__":
    Dashboard().root.mainloop()
