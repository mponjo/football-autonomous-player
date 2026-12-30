"""Finding Claude Code and opening the gameplay session."""
import glob
import json
import os
import shutil
import subprocess
from pathlib import Path

from adb_controller.adb import NO_WINDOW, load_config

ROOT = Path(__file__).resolve().parents[2]
BRIDGE_CONFIG = ROOT / "CONFIG" / "bridge_mcp.json"
FIRST_MESSAGE = (
    "The owner pressed START GAMEPLAY and confirmed YES. Follow the gameplay procedure in CLAUDE.md now: "
    "check status, load your knowledge, look at the live screen, and play."
)


def find_claude():
    """A normal install if there is one, otherwise the copy inside the Claude desktop app."""
    home = Path.home() / ".local" / "bin" / "claude.exe"
    if home.is_file():
        return str(home)
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    local = os.environ.get("LOCALAPPDATA", "")
    copies = glob.glob(os.path.join(local, "Claude-Data", "*", "claude-code", "*", "*", "claude.exe"))
    return max(copies, key=os.path.getmtime) if copies else None


def is_signed_in(exe):
    try:
        out = subprocess.run([exe, "auth", "status"], capture_output=True, timeout=25,
                             creationflags=NO_WINDOW).stdout
        return bool(json.loads(out).get("loggedIn"))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def write_bridge_config():
    config = {"mcpServers": {"efootball": {
        "command": str(ROOT / ".venv" / "Scripts" / "python.exe"),
        "args": [str(ROOT / "AUTOMATION" / "bridge" / "mcp_server.py")],
    }}}
    BRIDGE_CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")


def play_command(exe):
    """Only this project's phone tools are pre-approved. Anything else still asks the owner."""
    settings = load_config("settings.json")
    command = [exe, FIRST_MESSAGE, "--name", "eFootball gameplay",
               "--mcp-config", str(BRIDGE_CONFIG), "--strict-mcp-config",
               "--tools", "Read,WebSearch", "--allowedTools", "mcp__efootball"]
    if settings.get("claude_model"):
        command += ["--model", settings["claude_model"]]
    if settings.get("claude_effort"):
        command += ["--effort", settings["claude_effort"]]
    return command


def open_window(command):
    return subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)
