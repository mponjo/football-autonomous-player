"""Checks START.bat runs before opening the dashboard. Exit code 1 means a real blocker."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]


def main():
    for module in ("cv2", "av", "mcp", "numpy", "tkinter"):
        try:
            importlib.import_module(module)
        except ImportError:
            print(f"  [PROBLEM] The Python part '{module}' is missing.")
            print("            Delete the .venv folder in this project and run START.bat again.")
            return 1
    print("  [OK] Python parts")

    from adb_controller.adb import Adb, PhoneError, find_tool, load_config
    from connection_manager import claude_launcher, session
    from learning import store
    try:
        for name in ("settings.json", "device_config.json", "control_mapping.json",
                     "gameplay_preferences.json", "vision_calibration.json"):
            load_config(name)
        print("  [OK] Settings")
        print(f"  [OK] Learning history: {len(store.matches())} matches")
    except (OSError, ValueError) as exc:
        print(f"  [PROBLEM] A saved file is damaged: {exc}. Restore it from the BACKUPS folder.")
        return 1
    try:
        print(f"  [OK] ADB: {find_tool('adb.exe')}")
        find_tool("scrcpy-server")
        print("  [OK] scrcpy")
    except PhoneError as exc:
        print(f"  [PROBLEM] {exc}")
        return 1

    session.revoke()  # permission from an earlier session never carries over
    claude_launcher.write_bridge_config()
    try:
        Adb().check()
        print("  [OK] Phone connected and authorized")
    except PhoneError as exc:
        print(f"  [WAITING] {exc} The dashboard will keep checking.")
    print("  [OK] Claude Code found" if claude_launcher.find_claude() else "  [PROBLEM] Claude Code was not found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
