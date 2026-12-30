"""The choice "Play with: Bot / Clone": the dashboard writes it, the bot obeys it. Starts nothing and touches no phone."""
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "DASHBOARD"), str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]
import autoplay  # noqa: E402
import dashboard  # noqa: E402

failures = 0


def check(name, ok):
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


with tempfile.TemporaryDirectory() as folder:
    file = Path(folder) / "player.txt"
    with mock.patch.object(dashboard, "PLAYER", file), mock.patch.object(autoplay, "PLAYER", file), mock.patch.object(dashboard, "check_all", dict):
        check("nothing chosen: the bot plays", autoplay.who_plays() == "bot")
        app = dashboard.Dashboard()
        p = autoplay.AutoPlay.__new__(autoplay.AutoPlay)
        p.log, p.player = (lambda t: None), "bot"
        check("the bot plays without the copy", "clone" not in p.book)
        app.player_buttons["clone"].invoke()
        app.root.update()
        check("the Clone button is lit, the Bot button is not", app.player_buttons["clone"].cget("bg") == dashboard.ACCENT != app.player_buttons["bot"].cget("bg"))
        with mock.patch.object(autoplay, "APPROVED", Path(folder) / "none"):
            p.take_new_code()
            check("a running match changes to the clone", p.player == "clone" and "clone" in p.book)
            app.player_buttons["bot"].invoke()
            p.take_new_code()
            check("and back to the bot", p.player == "bot" and "clone" not in p.book)
        app.root.update()
        wide = app.player_buttons["clone"].winfo_rootx() + app.player_buttons["clone"].winfo_width() <= app.root.winfo_rootx() + app.root.winfo_width()
        check("both buttons fit into the window", wide and app.player_buttons["bot"].winfo_ismapped())
        if len(sys.argv) > 1:
            from PIL import ImageGrab
            app.root.attributes("-topmost", True)
            for _ in range(20):
                app.root.update()
                time.sleep(0.03)
            x, y = app.root.winfo_rootx(), app.root.winfo_rooty()
            zoom = ImageGrab.grab().width / app.root.winfo_screenwidth()
            ImageGrab.grab(tuple(int(v * zoom) for v in (x, y, x + app.root.winfo_width(), y + 420))).save(sys.argv[1])
        app.root.destroy()
print("OK" if not failures else f"{failures} FAILED")
sys.exit(bool(failures))