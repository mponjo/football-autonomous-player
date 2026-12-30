"""Two-finger touch control: one finger on the joystick, one on the buttons.

Every new press asks `guard` first, so nothing is pressed when gameplay is not
authorized or when another app is in front. Releases are always allowed.
"""
import math
import threading
import time

DOWN, UP, MOVE = 0, 1, 2
STICK, BUTTON = 1, 2


class TouchController:
    def __init__(self, link, guard):
        self.link = link
        self.guard = guard
        self.stick = None          # (cx, cy, radius) while the joystick is held
        self.queued = None         # [point, press at, hold seconds, lift at or None, aimed]
        self.lock = threading.RLock()
        self.button_lock = threading.Lock()

    def move_stick(self, centre, radius, dx, dy):
        """Hold the joystick towards (dx, dy) in screen directions. (0, 0) lets go."""
        length = math.hypot(dx, dy)
        with self.lock:
            if length < 1e-6:
                return self.release_stick()
            self.guard()
            width, height = self.link.size
            cx, cy = centre
            if self.stick is None:
                self.link.touch(DOWN, STICK, cx, cy)
                self.stick = centre
            # radius is a fraction of screen height, so the travel is circular
            self.link.touch(MOVE, STICK, cx + dx / length * radius * height / width, cy + dy / length * radius)

    def release_stick(self):
        with self.lock:
            if self.stick is not None:
                self.link.touch(UP, STICK, *self.stick)
                self.stick = None

    def press(self, point, seconds=0.06):
        """Press and hold a button, then let go."""
        with self.button_lock:
            self.guard()
            self.link.touch(DOWN, BUTTON, *point)
            try:
                time.sleep(seconds)
            finally:
                self.link.touch(UP, BUTTON, *point)

    @property
    def busy(self):
        return self.queued is not None

    @property
    def aiming(self):
        """True while a pass or shot is on its way and the joystick must keep its direction."""
        return bool(self.queued and self.queued[4])

    def queue(self, point, seconds=0.06, delay=0.0, aimed=False):
        """Plan a press without waiting for it, so the engine keeps watching the game.
        tick() carries it out. Returns False while another press is under way."""
        if self.busy:
            return False
        self.queued = [point, time.time() + delay, seconds, None, aimed]
        self.tick()
        return True

    def tick(self):
        """Call often: presses and lifts the queued button when its moment comes."""
        with self.button_lock:
            if not self.queued:
                return
            point, press_at, seconds, lift_at, _ = self.queued
            now = time.time()
            if lift_at is None and now >= press_at:
                self.guard()
                self.link.touch(DOWN, BUTTON, *point)
                self.queued[3] = now + seconds
            elif lift_at is not None and now >= lift_at:
                self.queued = None
                self.link.touch(UP, BUTTON, *point)

    def flick(self, start, dx, dy, distance=0.12, seconds=0.09):
        """Swipe from a button. distance is a fraction of screen height."""
        width, height = self.link.size
        length = math.hypot(dx, dy) or 1.0
        ex = start[0] + dx / length * distance * height / width
        ey = start[1] + dy / length * distance
        with self.button_lock:
            self.guard()
            self.link.touch(DOWN, BUTTON, *start)
            try:
                for step in range(1, 7):
                    part = step / 6
                    self.link.touch(MOVE, BUTTON, start[0] + (ex - start[0]) * part, start[1] + (ey - start[1]) * part)
                    time.sleep(seconds / 6)
            finally:
                self.link.touch(UP, BUTTON, ex, ey)

    def release_all(self):
        with self.button_lock:
            queued, self.queued = self.queued, None
        try:
            if queued and queued[3] is not None:
                self.link.touch(UP, BUTTON, *queued[0])
        finally:
            self.release_stick()
