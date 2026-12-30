"""Gameplay permission and the safety guard.

The dashboard's YES button creates the permission file. Deleting it (the STOP
button, or the end of a session) blocks every new touch immediately.
"""
import json
import threading
import time
from pathlib import Path

from adb_controller.adb import PhoneError, load_config

ROOT = Path(__file__).resolve().parents[2]
PERMISSION = ROOT / "LOGS" / "gameplay_permission.json"
BRIDGE_STATUS = ROOT / "LOGS" / "bridge_status.json"


def grant():
    now = time.time()
    hours = load_config("settings.json")["authorization_hours"]
    PERMISSION.write_text(json.dumps({"granted": now, "expires": now + hours * 3600}), encoding="utf-8")


def revoke():
    PERMISSION.unlink(missing_ok=True)


def is_granted():
    try:
        return json.loads(PERMISSION.read_text(encoding="utf-8"))["expires"] > time.time()
    except (OSError, ValueError, KeyError):
        return False


class Guard:
    """Call it before each press. It raises when touching the phone is not allowed."""

    def __init__(self, adb):
        self.adb = adb
        self.package = adb.cfg["game_package"]
        self.front = ""
        self.checked = 0.0
        self.active = True
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while self.active:
            try:
                self.front = self.adb.foreground()
                self.checked = time.time()
            except Exception:
                self.front = ""
            time.sleep(1.0)

    def __call__(self):
        if not is_granted():
            raise PhoneError("Gameplay is not authorized. The owner must press START GAMEPLAY and YES.")
        if time.time() - self.checked > 5:
            raise PhoneError("Could not confirm which app is open on the phone, so nothing was pressed.")
        if self.front != self.package:
            raise PhoneError("eFootball is not the app in front, so nothing was pressed.")

    def close(self):
        self.active = False
