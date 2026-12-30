"""The bridge between Claude and the phone: a local MCP server.

Claude Code starts this program itself. Its tools are the only way the gameplay
session touches the phone, and each touch passes the safety guard first.
"""
import atexit
import functools
import json
import logging
import math
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AUTOMATION"), str(ROOT / "GAMEPLAY ENGINE")]

import cv2  # noqa: E402
from mcp.server.mcpserver import Image, MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from action_controller.actions import REQUIRED, ActionController  # noqa: E402
from adb_controller.adb import Adb, PhoneError, load_config, save_config  # noqa: E402
from autopilot import DECISION_LOG, Autopilot  # noqa: E402
from connection_manager import session  # noqa: E402
from decision_engine.engine import Decision  # noqa: E402
from learning import analytics, experiments, findings, store  # noqa: E402
from opponent.model import OpponentModel  # noqa: E402
from perception.vision import Vision, sample_colour, shrink  # noqa: E402
from screen_capture import capture  # noqa: E402
from scrcpy_manager.link import ScrcpyLink  # noqa: E402
from touch_controller.touch import TouchController  # noqa: E402

logging.basicConfig(
    filename=ROOT / "LOGS" / "bridge.log", level=logging.INFO, encoding="utf-8",
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("bridge")
FORBIDDEN = ("buy", "purchase", "coin", "shop", "store", "pay", "price", "gacha", "contract", "sign player",
             "ranked", "online", "versus", "pvp", "league", "friend match", "delete", "reset", "link account")

server = MCPServer("efootball", instructions="Tools that see and control eFootball on the owner's phone.")

def phone_tool(function):
    """Register a tool so that Claude sees why it refused, not just that it failed."""
    @functools.wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            log.warning("%s refused or failed: %s: %s", function.__name__, type(exc).__name__, exc)
            raise ToolError(str(exc) or type(exc).__name__) from exc
    return server.tool()(run)


class Bridge:
    """Opens the phone link on first use and rebuilds it if the cable drops."""

    def __init__(self):
        self.link = self.guard = self.touch = self.pilot = self.actions = self.vision = None
        self.controls = load_config("control_mapping.json")
        self.calibration = load_config("vision_calibration.json")
        self.offline_evidence = None
        self.before = None  # the match picture while the cable is out
        self.lock = threading.RLock()

    def ready(self):
        with self.lock:
            if self.link and self.link.alive:
                return self
            before = self.before = self.pilot or self.before
            self.close()
            video = load_config("settings.json")["video"]
            adb = Adb()
            for attempt in range(3):  # a loose cable often recovers within seconds
                try:
                    self.link = ScrcpyLink(adb, video["max_size"], video["max_fps"], video["bit_rate"]).start()
                    break
                except PhoneError:
                    if attempt == 2:
                        raise
                    time.sleep(2)
            self.guard = session.Guard(adb)
            self.touch = TouchController(self.link, self.guard)
            self.vision = Vision(self.calibration, self.controls)
            self.actions = ActionController(self.touch, self.controls)
            self.pilot = Autopilot(self.link, self.vision, self.actions, self.touch,
                                   store.read_json(store.WEIGHTS, {}), log.error, DECISION_LOG)
            if before:  # keep the match picture across a reconnect
                self.pilot.opponent = before.opponent
                self.pilot.taken, self.pilot.phase_time = before.taken, before.phase_time
                self.pilot.verifier.counts = before.verifier.counts
                old, new = before.engine, self.pilot.engine
                new.lead, new.minute = old.lead, old.minute
                self.pilot.set_context(old.attack_direction, old.style)
                self.before = None
            log.info("phone link open, video %s", self.link.size)
            return self

    def frame(self, fresh=True):
        self.ready()
        image = self.link.wait_frame(self.link.frame_id, 0.6) if fresh else None
        image = self.link.frame if image is None else image  # a still screen sends no new frames
        if self.link.adb.foreground() != self.link.adb.cfg["game_package"]:
            raise PhoneError("eFootball is not the app in front, so the picture was discarded. Ask the owner to open it.")
        return image

    def close(self):
        if self.pilot:
            self.pilot.stop("bridge closed")
            store.write_json(store.WEIGHTS, self.pilot.weights)
        if self.guard:
            self.guard.close()
        if self.link:
            self.link.stop()
        self.link = self.guard = self.touch = self.pilot = None


bridge = Bridge()
atexit.register(bridge.close)


def heartbeat():
    while True:
        try:
            store.write_json(session.BRIDGE_STATUS, {
                "time": time.time(),
                "link_open": bool(bridge.link and bridge.link.alive),
                "playing": bool(bridge.pilot and bridge.pilot.running),
            })
        except OSError:
            pass
        time.sleep(3)


def touch_claude():
    if bridge.pilot:
        bridge.pilot.last_claude = time.time()


def picture(image):
    return Image(data=capture.to_jpeg(image), format="jpeg")


def text(data):
    return json.dumps(data, ensure_ascii=False)


def need_offline():
    if not bridge.offline_evidence:
        raise PhoneError("First look at the screen and call confirm_offline_match with what you see.")


@phone_tool
def get_status() -> str:
    """Phone, permission, calibration and learning status. Call this first."""
    adb = Adb()
    adb.check()
    return text({
        "phone": adb.cfg["name"], "app_in_front": adb.foreground(), "battery_percent": adb.battery(),
        "gameplay_authorized": session.is_granted(), "offline_match_confirmed": bool(bridge.offline_evidence),
        "buttons_not_located": ActionController(None, bridge.controls).missing(),
        "colours_not_calibrated": Vision(bridge.calibration, bridge.controls).missing(),
        "matches_recorded": len(store.matches()),
        "game_version": (re.search(r"versionName=(\S+)", adb.shell(
            f"dumpsys package {adb.cfg['game_package']} | grep versionName")) or [None, "unknown"])[1],
        "running_experiment": bool(experiments.running()),
        "preferences": load_config("gameplay_preferences.json"),
    })


@phone_tool
def load_knowledge() -> str:
    """Saved tactics, game mechanics, lessons and recent matches. Read before playing."""
    return store.knowledge()


@phone_tool
def observe(grid: bool = False, save_as: str = ""):
    """See the live phone screen. grid=True draws lines labelled .1 to .9 for reading positions."""
    touch_claude()
    frame = bridge.frame()
    note = f"front app: {bridge.link.adb.foreground()}"
    if save_as:
        note += f", saved as {capture.save(frame, save_as).name}"
    return [note, picture(capture.with_grid(frame) if grid else frame)]


@phone_tool
def confirm_offline_match(evidence: str, is_offline_against_ai: bool) -> str:
    """Declare, from what is visible on screen, that this is an offline match against the AI.
    If it could be a match against another person, pass False and stop."""
    bridge.offline_evidence = evidence if is_offline_against_ai else None
    log.info("offline confirmation=%s: %s", is_offline_against_ai, evidence)
    if not is_offline_against_ai:
        bridge.ready().pilot.stop("not an offline match")
        return "Gameplay stays blocked. Tell the owner to open an offline match against the AI."
    return "Confirmed. Gameplay tools are unlocked for this match."


@phone_tool
def tap_menu(x: float, y: float, button_text: str):
    """Tap one ordinary match-flow button (Kick Off, Next, Skip, Resume). x and y are 0..1.
    button_text is the exact label on screen. Shop, coins, online and account buttons are refused."""
    need_offline()
    lowered = button_text.lower()
    if any(word in lowered for word in FORBIDDEN):
        raise PhoneError(f"'{button_text}' is off limits. Ask the owner to handle this screen.")
    b = bridge.ready()
    touch_claude()
    time.sleep(1.1 if not b.guard.checked else 0)
    b.touch.press((x, y), 0.07)
    log.info("menu tap %.3f %.3f %s", x, y, button_text)
    time.sleep(1.2)
    return ["tapped; check the picture to see whether it worked", picture(b.frame())]


@phone_tool
def save_controls(control_type: str, controls: dict[str, dict[str, float]]) -> str:
    """Store button positions read from the real match screen.
    controls maps joystick, pass, through, shoot, dash, pressure, switch, match_up to
    {"x": 0..1, "y": 0..1, "radius": fraction of height}. joystick may add "travel" (default 0.10)."""
    for name, value in controls.items():
        if name not in bridge.controls["controls"]:
            raise ValueError(f"Unknown control {name}")
        if not (0 <= value["x"] <= 1 and 0 <= value["y"] <= 1):
            raise ValueError(f"{name} is outside the screen")
        bridge.controls["controls"][name] = value
    left = ActionController(None, bridge.controls).missing()
    bridge.controls.update(control_type=control_type, verified=not left, verified_on=time.strftime("%Y-%m-%d %H:%M"))
    save_config("control_mapping.json", bridge.controls)
    if bridge.pilot:
        bridge.pilot.verifier.silent.clear()  # give corrected buttons a fresh chance
    return text({"saved": sorted(controls), "still_missing": left})


@phone_tool
def calibrate_colours(kind: str, points: list[list[float]]) -> str:
    """Sample real colours at [x, y] points (0..1). kind: my_kit, opponent_kit, marker
    (the sign over my controlled player) or radar_ball. Point at shirts, not at faces or grass."""
    if kind not in ("my_kit", "opponent_kit", "marker", "radar_ball"):
        raise ValueError("Unknown kind")
    frame = bridge.frame()
    bridge.calibration[kind] = [sample_colour(frame, x, y) for x, y in points]
    save_config("vision_calibration.json", bridge.calibration)
    return text({kind: bridge.calibration[kind]})


@phone_tool
def set_screen_areas(radar_box: list[float] | None = None, ignore_boxes: list[list[float]] | None = None) -> str:
    """Set [x0, y0, x1, y1] boxes (0..1). radar_box is the pitch outline of the small map;
    ignore_boxes cover the scoreboard, names and other fixed overlays."""
    if radar_box is not None:
        bridge.calibration["radar_box"] = radar_box
    if ignore_boxes is not None:
        bridge.calibration["ignore_boxes"] = ignore_boxes
    save_config("vision_calibration.json", bridge.calibration)
    return "saved"


@phone_tool
def preview_vision():
    """Show what the fast vision detects: blue = mine, red = theirs, white = ball, yellow = marker."""
    touch_claude()
    frame = bridge.frame()
    scene = bridge.vision.read(frame)
    image = shrink(frame)
    for points, colour in ((scene.mine, (255, 80, 0)), (scene.theirs, (0, 0, 255))):
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 8, colour, 2)
    if scene.marker:
        cv2.circle(image, tuple(map(int, scene.marker)), 12, (0, 255, 255), 2)
    if scene.ball:
        cv2.circle(image, tuple(map(int, scene.ball)), 6, (255, 255, 255), 2)
    return [text({"mine": len(scene.mine), "theirs": len(scene.theirs), "ball": scene.ball, "marker": scene.marker,
                  "radar_ball": scene.radar_ball, "pitch_fraction": round(scene.pitch_fraction, 2)}),
            picture(cv2.resize(image, None, fx=2, fy=2))]


@phone_tool
def play_action(action: str, direction_degrees: float = 0, seconds: float = 0.1):
    """Do one action yourself. action: pass, through, shoot, dribble, sprint, press, contain, switch, wait.
    direction: 0 = right, 90 = up, 180 = left, 270 = down on screen. Returns the picture afterwards."""
    need_offline()
    b = bridge.ready()
    touch_claude()
    angle = math.radians(direction_degrees)
    seconds = max(0.03, min(seconds, 2.0))
    if action in ("pass", "through", "shoot", "dribble", "sprint", "press", "contain") and b.actions.missing():
        raise PhoneError(f"Buttons not located yet: {b.actions.missing()}")
    b.actions.execute(Decision(action, (math.cos(angle), -math.sin(angle)), power=seconds))
    if action in ("dribble", "contain", "sprint"):
        time.sleep(seconds)
    if not b.pilot.running:
        b.touch.release_stick()
    time.sleep(0.35)
    log.info("action %s %.0f deg %.2fs", action, direction_degrees, seconds)
    return [f"sent {action}; judge the result from the picture", picture(b.frame())]


@phone_tool
def start_autopilot(attack_direction: str, style: str = "balanced") -> str:
    """Start the fast playing loop. attack_direction: right or left (the goal my team attacks now).
    style: balanced, possession, counter, protect_lead or chase_goal."""
    need_offline()
    b = bridge.ready()
    missing = b.actions.missing() + b.vision.missing()
    if missing:
        raise PhoneError(f"Not ready. Still to locate or calibrate: {missing}. Required buttons: {list(REQUIRED)}")
    b.pilot.set_context(1 if attack_direction == "right" else -1, style)
    b.pilot.start()
    log.info("autopilot on, attacking %s, %s", attack_direction, style)
    return "Playing. Call watch at least once a minute; the loop stops if you go quiet."


@phone_tool
def set_tactics(style: str = "", attack_direction: str = "") -> str:
    """Change style during play, or the direction after half-time."""
    touch_claude()
    direction = {"right": 1, "left": -1}.get(attack_direction)
    bridge.ready().pilot.set_context(direction, style or None)
    return "changed"


@phone_tool
def watch(seconds: float = 6):
    """Let play continue for up to 20 seconds, then return a report and the current picture."""
    last = bridge.pilot or bridge.before
    dropped = bool(last and last.began and last.stop_reason.startswith("phone link lost"))
    b = bridge.ready()
    if dropped and bridge.offline_evidence and session.is_granted():
        time.sleep(1.2)  # let the safety guard see which app is in front
        b.pilot.start()
        log.info("resumed after a lost connection")
    touch_claude()
    deadline = time.time() + max(0.0, min(seconds, 20.0))
    while time.time() < deadline and (b.pilot.running or not b.pilot.began):
        time.sleep(0.2)
    touch_claude()
    return [text(b.pilot.report()), picture(b.frame())]


@phone_tool
def set_match_situation(my_goals: int, opponent_goals: int, minute: int) -> str:
    """Tell the engine the score and match clock you read on screen. It then weighs risk by itself:
    more careful when leading late, bolder when losing late. Update after each goal and every 15 minutes."""
    engine = bridge.ready().pilot.engine
    touch_claude()
    engine.lead, engine.minute = my_goals - opponent_goals, max(0, min(minute, 120))
    return text({"lead": engine.lead, "minute": engine.minute, "cost_of_losing_the_ball": round(engine.caution(), 2)})


@phone_tool
def explain_decision() -> str:
    """Why the engine prefers its current option: the moment, the best options and their numbers."""
    touch_claude()
    return text(bridge.ready().pilot.explain())


@phone_tool
def meet_opponent(name: str) -> str:
    """Name the opponent before kick-off. Loads what earlier matches showed about them, as weak evidence."""
    bridge.ready().pilot.opponent = OpponentModel.load(name)
    return text(bridge.pilot.opponent.report())


@phone_tool
def opponent_report() -> str:
    """Measured habits of this opponent, how certain they are, suggested responses and noticed changes."""
    touch_claude()
    return text(bridge.ready().pilot.opponent.report())


@phone_tool
def search_knowledge(query: str = "", status: str = "") -> str:
    """Search findings by words. status: verified, hypothesis, experimental, failed or unknown."""
    return text(findings.search(query, status or None))


@phone_tool
def add_finding(claim: str, category: str, status: str, confidence: float, sources: list[str],
                experiment: int | None = None) -> str:
    """Save or update a finding. 'verified' needs a KONAMI link or a finished experiment;
    'failed' needs a finished experiment. Use category 'strategy' for ways of playing."""
    return text(findings.add(claim, category, status, confidence, sources, experiment))


@phone_tool
def start_experiment(question: str, hypothesis: str, variant_a: str, variant_b: str, success_means: str) -> str:
    """Compare two tactics fairly over many matches. Change one thing only.
    success_means: a yes/no result per match, for example 'won' or 'conceded no goal'."""
    return text(experiments.create(question, hypothesis, variant_a, variant_b, success_means))


@phone_tool
def experiment_status() -> str:
    """The running experiment, which variant to play next and what the results say so far."""
    return text(experiments.running())


@phone_tool
def close_experiment(reason: str) -> str:
    """Stop the running experiment without a clear winner."""
    return text(experiments.close(reason))


@phone_tool
def performance() -> str:
    """Win rate with its uncertainty, goals, passing and trends over all recorded matches."""
    return text(analytics.summary(store.matches()))


@phone_tool
def stop_autopilot(reason: str) -> str:
    """Stop the fast loop and lift all fingers."""
    b = bridge.ready()
    b.pilot.stop(reason)
    store.write_json(store.WEIGHTS, b.pilot.weights)
    return text(b.pilot.report())


@phone_tool
def record_match(opponent: str, completed: bool, goals_for: int | None, goals_against: int | None,
                 strengths: list[str], mistakes: list[str], next_plan: str,
                 possession_percent: int | None = None, formation: str | None = None, playstyle: str | None = None,
                 shots: int | None = None, shots_on_target: int | None = None,
                 pass_accuracy_percent: int | None = None, tackles_won: int | None = None,
                 defensive_errors: int | None = None, opponent_notes: str = "",
                 experiment_variant: str = "", experiment_success: bool | None = None) -> str:
    """Save a match while its result is on screen. Use only values you can read there; otherwise pass null.
    mistakes: the three biggest, each with its cause. defensive_errors: goals conceded through my own error.
    If an experiment is running, give the variant you played (A or B) and whether it succeeded."""
    if experiment_variant and (experiment_variant not in ("A", "B") or not experiments.running()):
        raise ValueError("experiment_variant must be A or B, and an experiment must be running. Nothing was saved.")
    frame = bridge.frame()
    evidence = capture.save(frame, "match_result").name
    pilot = bridge.pilot
    match, report = store.record_match({
        "opponent": opponent, "completed": completed, "goals_for": goals_for, "goals_against": goals_against,
        "possession_percent": possession_percent, "strengths": strengths, "mistakes": mistakes,
        "next_plan": next_plan, "evidence": evidence, "engine": pilot.report(),
        "formation": formation, "playstyle": playstyle, "shots": shots, "shots_on_target": shots_on_target,
        "pass_accuracy_percent": pass_accuracy_percent, "tackles_won": tackles_won,
        "defensive_errors": defensive_errors, "opponent_notes": opponent_notes,
    })
    pilot.opponent.name = opponent
    pilot.opponent.save({"match": match["id"], "score": [goals_for, goals_against]})
    trial = None
    if experiment_variant and experiment_success is not None and completed:
        trial = experiments.add_result(experiment_variant, experiment_success, match["id"])
    store.write_json(store.WEIGHTS, pilot.weights)
    pilot.new_match()
    bridge.offline_evidence = None  # the next match must be confirmed again
    return text({"match": match["id"], "report": report.name, "screenshot": evidence, "experiment": trial})


@phone_tool
def save_lesson(kind: str, lesson: str) -> str:
    """Keep something learned. kind: memory, mistake, improvement, performance, tactics or research."""
    if kind not in store.NOTES:
        raise ValueError(f"kind must be one of {list(store.NOTES)}")
    return f"added to {store.add_note(kind, lesson).name}"


@phone_tool
def end_session(summary: str) -> str:
    """Finish: stop playing, close the phone link and withdraw the gameplay permission."""
    bridge.close()
    session.revoke()
    bridge.offline_evidence = None
    store.add_note("memory", f"Session summary: {summary}")
    return "Session closed. The owner must press START GAMEPLAY for the next one."


if __name__ == "__main__":
    threading.Thread(target=heartbeat, daemon=True).start()
    log.info("bridge started")
    server.run("stdio")
