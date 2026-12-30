"""VERIFY: did the command happen, and did it work as predicted?

Three outcomes are kept apart:
  worked    - the action did what it should
  failed    - it happened, but the ball was lost or not won
  no_effect - the ball never left the player, so the touch probably did nothing
Results are inferred from the camera, so they are estimates. A goal is never
inferred here: Claude reads the score from the real screen.
"""
from collections import Counter

from game_state.state import dist

WINDOW = 1.6  # seconds to wait for an outcome
FLIGHT = 2.6  # a long pass may still be rolling when WINDOW ends
LOST_FOR = 0.35  # an opponent must keep the ball this long; passing by one is not losing it
CHECKED = ("pass", "through", "press")
DEAD_AFTER = 3  # commands in a row without effect


class Verifier:
    def __init__(self):
        self.pending = None
        self.counts = {}
        self.lost_since = None
        self.silent = Counter()

    def started(self, decision, state, now):
        """Remember an action. Returns False while an earlier one is still being judged."""
        if decision.action not in CHECKED or self.pending:
            return False
        self.lost_since = None
        self.pending = (decision, now, self._place(state), state.holder_number, state.size[1])
        return True

    @staticmethod
    def _place(state):
        """The ball on the grass, not on the screen: the camera follows the ball."""
        return (state.ball[0] - state.camera[0], state.ball[1] - state.camera[1]) if state.ball else None

    def update(self, state, now):
        """Returns (decision, outcome) once it is visible, otherwise None."""
        if not self.pending:
            return None
        decision, began, ball, passer, height = self.pending
        if state.phase == "not_playing" or state.confidence < 0.35:
            self.pending = None  # a replay, a stoppage or a bad picture: no fair verdict
            return None
        action, waited, outcome = decision.action, now - began, None
        if action == "press":
            if state.phase == "attack":
                outcome = "worked"
            elif waited > WINDOW:
                outcome = "failed"
        elif waited > 0.4:
            if state.phase != "defend":
                self.lost_since = None
            place = self._place(state)
            moved = bool(ball and place and dist(ball, place) > height * 0.10)
            if passer is not None and state.holder_number is not None:
                moved = state.holder_number != passer  # carrying the ball along is not a pass
            elif passer is not None and waited <= FLIGHT:
                return None if state.phase != "defend" else self._lost(now)  # still on its way
            if state.phase == "defend":
                return self._lost(now)
            if state.phase == "loose" and waited <= FLIGHT:
                return None
            if state.phase == "attack" and moved:
                outcome = "worked"
            elif waited > WINDOW:
                outcome = "failed" if moved or not state.ball else "no_effect"
        return self._close(outcome) if outcome else None

    def _lost(self, now):
        self.lost_since = self.lost_since or now
        return self._close("failed") if now - self.lost_since >= LOST_FOR else None

    def _close(self, outcome):
        decision, self.pending = self.pending[0], None
        action = decision.action
        if outcome == "no_effect":
            self.silent[action] += 1
        else:
            self.silent[action] = 0
            record = self.counts.setdefault(action, {"tries": 0, "wins": 0})
            record["tries"] += 1
            record["wins"] += int(outcome == "worked")
        return decision, outcome

    def dead_controls(self):
        """Buttons that did nothing several times in a row: their position is probably wrong."""
        return [action for action, times in self.silent.items() if times >= DEAD_AFTER]
