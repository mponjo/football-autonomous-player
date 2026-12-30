"""Opens the real dashboard and presses its buttons. No Claude session is opened and nothing is touched.

Optional argument: a folder for pictures of the dashboard and the question.
"""
import sys
import time
import tkinter as tk
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "DASHBOARD"), str(ROOT / "AUTOMATION")]
import dashboard  # noqa: E402
from adb_controller.adb import Adb, PhoneError  # noqa: E402
from connection_manager import claude_launcher, session  # noqa: E402

if session.is_granted():
    sys.exit("A gameplay session is authorized right now. Press STOP PLAYING before running this test.")
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def pump(app, condition, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline and not condition():
        app.root.update()
        time.sleep(0.03)
    app.root.update()
    return condition()


def press(parent, label):
    for widget in parent.winfo_children():
        if isinstance(widget, tk.Button) and widget.cget("text") == label:
            widget.invoke()
            return True
        if press(widget, label):
            return True
    return False


def photo(window, name):
    if len(sys.argv) > 1:
        from PIL import ImageGrab
        window.attributes("-topmost", True)
        window.update()
        time.sleep(0.5)
        window.update()
        x, y = window.winfo_rootx(), window.winfo_rooty()
        zoom = ImageGrab.grab().width / window.winfo_screenwidth()  # Windows display scaling
        box = (x, y, x + window.winfo_width(), y + window.winfo_height())
        ImageGrab.grab(tuple(int(v * zoom) for v in box)).save(Path(sys.argv[1]) / name)


app = dashboard.Dashboard()
check("dashboard finishes its checks", pump(app, lambda: app.lights["Phone"].cget("text") != "...", 40))
for name, label in {**app.lights, **app.facts}.items():
    print(f"    {name}: {label.cget('text')}".encode("ascii", "replace").decode())
photo(app.root, "dashboard.png")

press(app.root, "START GAMEPLAY")
app.root.update()
photo(app.dialog, "question.png")
press(app.dialog, "NOT NOW")
check("NOT NOW starts nothing", not session.is_granted() and not app.busy, app.message.cget("text"))

press(app.root, "START GAMEPLAY")
with mock.patch.object(dashboard, "play_here", lambda say: "started by test"):
    press(app.dialog, "YES, START PLAYING")
    check("YES runs the start workflow", pump(app, lambda: app.message.cget("text") == "started by test", 10))

press(app.root, "Play with Claude")
with mock.patch.object(dashboard, "start_session", lambda: "claude by test"):
    press(app.dialog, "YES, START PLAYING")
    check("Play with Claude runs the Claude workflow", pump(app, lambda: app.message.cget("text") == "claude by test", 10))

try:  # the real workflow with the real phone and the real sign-in state
    opened = []
    dashboard.start_session(open_window=opened.append)
    check("start workflow", bool(opened) and session.is_granted(), "ready to start Claude for real")
except PhoneError as exc:
    check("start workflow explains what is missing and grants nothing", not session.is_granted(), str(exc))
session.revoke()

try:
    game_open = Adb().foreground() == Adb().cfg["game_package"]
except PhoneError as exc:
    game_open = False
    print("[SKIP] the full YES workflow needs a connected phone with eFootball open:", exc)
if game_open:
    opened = []
    with mock.patch.object(Adb, "battery", lambda self: 80), mock.patch.object(claude_launcher, "is_signed_in", lambda exe: True):
        dashboard.start_session(open_window=opened.append)
    check("with battery and sign-in assumed, it captures the phone and builds the Claude command",
          session.is_granted() and "--mcp-config" in opened[0])
    app.stop()
    check("STOP PLAYING withdraws permission", not session.is_granted())
app.root.destroy()
sys.exit(1 if failures else 0)
