"""Live test of the phone link: video speed, and one harmless touch.

The touch is a swipe from the top edge, which only makes Android show its
status bar for a moment. It presses nothing in the game.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]

from scrcpy_manager.link import ScrcpyLink  # noqa: E402

link = ScrcpyLink()
began = time.time()
link.start()
print(f"link open in {time.time() - began:.1f}s, video size {link.size}, app {link.adb.foreground()}")

first_id, began = link.frame_id, time.time()
time.sleep(5)
print(f"video: {(link.frame_id - first_id) / (time.time() - began):.1f} frames/s")


def bars():
    out = link.adb.shell("dumpsys window | grep -iE 'transient|InsetsSource.*(statusBars|ITYPE_STATUS_BAR)'")
    return {line.strip() for line in out.splitlines()}


before = bars()
began = time.time()
link.touch(0, 1, 0.5, 0.0)
for step in range(1, 11):
    link.touch(2, 1, 0.5, step * 0.03)
    time.sleep(0.016)
link.touch(1, 1, 0.5, 0.3)
print(f"touch sent in {(time.time() - began) * 1000:.0f} ms")
time.sleep(0.4)
changed = bars() - before
print("TOUCH", "CONFIRMED: Android showed its status bar" if changed else "NOT CONFIRMED")
for line in list(changed)[:4]:
    print("   ", line[:160])
print("app still in front:", link.adb.foreground())
link.stop()
print("link error:", link.error)
