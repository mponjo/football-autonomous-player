"""ADB access, limited to the one phone named in CONFIG/device_config.json."""
import glob
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "CONFIG"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class PhoneError(RuntimeError):
    """A problem the user can understand and fix."""


def load_config(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


def save_config(name, data):
    target = CONFIG / name
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)


def find_tool(exe):
    """Locate adb.exe, scrcpy.exe or scrcpy-server. The three must come from one scrcpy install."""
    configured = load_config("device_config.json").get("tool_paths", {}).get(exe)
    if configured and Path(configured).is_file():
        return configured
    base = os.environ.get("LOCALAPPDATA", "")
    found = glob.glob(
        os.path.join(base, "Microsoft", "WinGet", "Packages", "Genymobile.scrcpy*", "*", exe)
    )
    if found:
        return max(found, key=os.path.getmtime)
    on_path = shutil.which(exe)
    if on_path:
        return on_path
    if exe == "adb.exe" and Path(r"C:\platform-tools\adb.exe").is_file():
        return r"C:\platform-tools\adb.exe"
    raise PhoneError(f"{exe} was not found. Install scrcpy with: winget install Genymobile.scrcpy")


class Adb:
    def __init__(self):
        self.cfg = load_config("device_config.json")
        self.exe = find_tool("adb.exe")
        self.serial = self.cfg["serial"]

    def raw(self, *args, timeout=15):
        try:
            return subprocess.run(
                [self.exe, *args], capture_output=True, timeout=timeout, creationflags=NO_WINDOW
            )
        except subprocess.TimeoutExpired as exc:
            raise PhoneError("The phone did not answer in time. Reconnect the USB cable.") from exc

    def run(self, *args, timeout=15):
        if not self.serial:
            self.check()  # finds the chosen phone, or explains what is missing
        result = self.raw("-s", self.serial, *args, timeout=timeout)
        if result.returncode != 0:
            raise PhoneError(result.stderr.decode(errors="replace").strip() or "ADB command failed")
        return result.stdout.decode(errors="replace").strip()

    def shell(self, command, timeout=15):
        return self.run("shell", command, timeout=timeout)

    def connected(self):
        """{serial: state} for every phone on the cable."""
        out = self.raw("devices").stdout.decode(errors="replace")
        rows = [line.split() for line in out.splitlines()[1:]]
        return {row[0]: row[1] for row in rows if len(row) >= 2}

    def device_state(self):
        """'device', 'unauthorized', 'offline' or 'missing' for the configured phone."""
        return self.connected().get(self.serial, "missing")

    def _find_selected(self):
        """The first time a chosen phone is connected, remember which unit it is."""
        phones = self.connected()
        models = {serial: self.raw("-s", serial, "shell", "getprop ro.product.model").stdout.decode().strip()
                  for serial, state in phones.items() if state == "device"}
        fits = [serial for serial, model in models.items() if model.startswith(tuple(self.cfg["models"]))]
        if len(fits) == 1:
            self.serial = fits[0]
            self.cfg.update(serial=self.serial, model=models[self.serial])
            save_config("device_config.json", self.cfg)
        elif fits:
            raise PhoneError(f"Two {self.cfg['name']} phones are connected. Leave only one on the cable.")
        elif models:
            raise PhoneError(f"You chose {self.cfg['name']}, but the connected phone is {', '.join(models.values())}. "
                             "Choose the right phone above or change the cable.")
        elif "unauthorized" in phones.values():
            raise PhoneError("Unlock the phone and tap Allow on the USB debugging message.")

    def check(self):
        if not self.serial:
            self._find_selected()
        state = self.device_state()
        name = self.cfg["name"]
        if state == "missing":
            raise PhoneError(f"{name} is not connected. Plug in the USB cable and unlock the phone.")
        if state == "unauthorized":
            raise PhoneError("Unlock the phone and tap Allow on the USB debugging message.")
        if state != "device":
            raise PhoneError(f"The phone is {state}. Unplug the cable and plug it in again.")
        model = self.shell("getprop ro.product.model")
        if not model.startswith(tuple(self.cfg["models"])):
            raise PhoneError(f"Connected phone is {model}, but you chose {name}.")
        return model

    def foreground(self):
        """Package name of the app in front."""
        out = self.shell("dumpsys window | grep mCurrentFocus")
        match = re.search(r"\s([\w.]+)/[\w.$]+}", out)
        return match.group(1) if match else ""

    def battery(self):
        match = re.search(r"level: (\d+)", self.shell("dumpsys battery"))
        return int(match.group(1)) if match else -1
