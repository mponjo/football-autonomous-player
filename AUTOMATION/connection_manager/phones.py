"""Choosing which phone to play on.

Button positions differ between phones, so each phone keeps its own copy of the
button map and screen areas in CONFIG/phones/<phone>/.
"""
import json
import time

from adb_controller.adb import CONFIG, PhoneError, load_config, save_config
from connection_manager import session

# Samsung model numbers start like this in every region.
PHONES = {
    "note20_ultra": ("Samsung Galaxy Note20 Ultra", "Note20 Ultra", ["SM-N985", "SM-N986"]),
    "note20": ("Samsung Galaxy Note20", "Note20", ["SM-N980", "SM-N981"]),
    "note10": ("Samsung Galaxy Note10", "Note10", ["SM-N970", "SM-N971"]),
    "note10_plus": ("Samsung Galaxy Note10+", "Note10+", ["SM-N975", "SM-N976"]),
}
PER_PHONE = ("device_config.json", "control_mapping.json", "vision_calibration.json")


def selected():
    return load_config("device_config.json").get("id", "note20_ultra")


def _blank(phone):
    device = load_config("device_config.json")
    controls = load_config("control_mapping.json")
    vision = load_config("vision_calibration.json")
    name, _, models = PHONES[phone]
    controls.update(verified=False, verified_on=None, control_type=None,
                    controls=dict.fromkeys(controls["controls"]))
    vision.update(my_kit=[], opponent_kit=[], marker=[], radar_ball=[], radar_box=None, ignore_boxes=[])
    return {
        "device_config.json": {"id": phone, "name": name, "models": models, "model": None, "serial": None,
                               "game_package": device["game_package"], "tool_paths": device["tool_paths"]},
        "control_mapping.json": controls,
        "vision_calibration.json": vision,
    }


def select(phone):
    """Switch to a phone. Choosing the current one again forgets which unit it was, so a
    replacement of the same model can be connected."""
    if phone not in PHONES:
        raise ValueError(f"Unknown phone {phone}")
    try:
        last_seen = json.loads(session.BRIDGE_STATUS.read_text(encoding="utf-8")).get("time", 0)
    except (OSError, ValueError):
        last_seen = 0
    if session.is_granted() or time.time() - last_seen < 10:
        raise PhoneError("Claude is still connected. Press STOP PLAYING and close its window before changing phone.")

    current = selected()
    folder = CONFIG / "phones" / current
    folder.mkdir(parents=True, exist_ok=True)
    for name in PER_PHONE:
        save_config(f"phones/{current}/{name}", load_config(name))

    data = _blank(phone)
    for name in PER_PHONE:
        if (CONFIG / "phones" / phone / name).is_file():
            data[name] = load_config(f"phones/{phone}/{name}")
    data["device_config.json"]["serial"] = None  # found again from the model number when connected
    for name in PER_PHONE:
        save_config(name, data[name])
    return PHONES[phone][0]
