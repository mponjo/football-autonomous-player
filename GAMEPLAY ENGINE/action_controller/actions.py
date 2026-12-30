"""EXECUTE: turn a decision into touches, using only verified button positions."""
import time

AIM_FIRST = 0.045  # seconds the joystick points at the target before the button goes down

ATTACK = ("joystick", "pass", "through", "shoot", "dash")
DEFENCE = ("pressure", "switch", "match_up")
REQUIRED = ATTACK + ("pressure", "switch")


class ActionController:
    def __init__(self, touch, controls):
        self.touch = touch
        self.controls = controls

    def missing(self):
        table = self.controls.get("controls", {})
        return [name for name in REQUIRED if not table.get(name) or table[name].get("x") is None]

    def point(self, name):
        control = self.controls["controls"].get(name)
        if not control or control.get("x") is None:
            raise KeyError(f"The '{name}' button has not been located on the real screen yet")
        return control["x"], control["y"]

    def steer(self, direction):
        stick = self.controls["controls"]["joystick"]
        self.touch.move_stick(self.point("joystick"), stick.get("travel", 0.10), *direction)

    def _button(self, name, seconds, wait, aimed=False):
        if wait:
            time.sleep(AIM_FIRST if aimed else 0)
            self.touch.press(self.point(name), seconds)
        else:
            self.touch.queue(self.point(name), seconds, AIM_FIRST if aimed else 0, aimed)

    def execute(self, decision, wait=True):
        """wait=False plans the button press and returns at once; the caller then runs touch.tick()."""
        kind = decision.action
        if kind == "wait":
            self.touch.release_stick()
        elif kind == "switch":
            self._button("switch", 0.06, wait)
        elif kind in ("dribble", "contain"):
            self.steer(decision.direction)
        elif kind == "sprint":
            self.steer(decision.direction)
            self._button("dash", 0.22, wait)
        elif kind == "press":
            self.steer(decision.direction)
            self._button("pressure", decision.power, wait)
        elif kind in ("pass", "through", "shoot"):
            self.steer(decision.direction)
            self._button(kind, decision.power, wait, aimed=True)
        else:
            raise ValueError(f"Unknown action {kind}")
