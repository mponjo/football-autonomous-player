"""The fast loop: OBSERVE, INTERPRET, PREDICT, PLAN, EXECUTE, VERIFY, LEARN.

Claude needs seconds to think about a picture, and football does not wait. So
this loop makes the split-second choices while Claude watches, sets the style
and steps in. The loop stops itself if Claude goes quiet.

Each part fails on its own: a bad picture pauses risky commands, and a fault in
the opponent model or the learning only switches that part off and is reported.
"""
import json
import threading
import time
from collections import Counter, deque
from pathlib import Path

from decision_engine.engine import RISKY, STYLES, DecisionEngine
from game_state.state import StateTracker
from opponent.model import OpponentModel
from verification.verify import Verifier

DECISION_LOG = Path(__file__).resolve().parents[1] / "LOGS" / "decisions.jsonl"
CLAUDE_SILENCE_LIMIT = 90  # seconds
STEERING = ("dribble", "contain", "wait")
STILL_PICTURE_LIMIT = 2.0  # seconds without a new frame before all fingers are lifted
MIN_GAP = {"pass": 0.45, "through": 0.6, "shoot": 0.9, "press": 0.55, "switch": 0.8}
PAUSE_BELOW, CAREFUL_BELOW = 0.35, 0.60  # picture confidence
MAX_BAD_FRAMES = 30


class Autopilot:
    def __init__(self, link, vision, actions, touch, weights, on_error=lambda text: None, log_path=None):
        self.link, self.vision, self.actions, self.touch = link, vision, actions, touch
        self.weights = weights
        self.on_error = on_error
        self.log_path = log_path
        self.engine = DecisionEngine(weights)
        self.tracker = StateTracker()
        self.verifier = Verifier()
        self.opponent = OpponentModel()
        self.thread = None
        self.running = False
        self.stop_reason = "not started"
        self.last_claude = time.time()
        self.state = None
        self.recent = deque(maxlen=12)
        self.trace = []
        self.taken = Counter()
        self.phase_time = Counter()
        self.held_back = Counter()
        self.faults = {}
        self.bad_frames = 0
        self.no_pitch_since = None
        self.loops = 0
        self.began = 0.0
        self._last = {}
        self.heading = None  # (direction, time) of the current run

    def set_context(self, attack_direction=None, style=None):
        if style is not None and style not in STYLES:
            raise ValueError(f"Style must be one of {', '.join(STYLES)}")
        if attack_direction is not None:
            self.engine.attack_direction = self.tracker.attack_direction = attack_direction
        if style is not None:
            self.engine.style = style

    def start(self):
        if self.running:
            return
        self.running, self.stop_reason = True, ""
        self.last_claude = self.began = time.time()
        self.loops = self.bad_frames = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self, reason="stopped by Claude"):
        if self.running:
            self.stop_reason = reason
        self.running = False
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(2)
        self._let_go()
        self._save_trace()

    def _let_go(self):
        try:
            self.touch.release_all()
        except Exception:
            pass  # the link is already closed, so no finger is down

    def _save_trace(self):
        if self.log_path and self.trace:
            rows, self.trace = self.trace, []
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    def _loop(self):
        frame_id, before = 0, time.time()
        try:
            while self.running:
                frame = self.link.wait_frame(frame_id, 0.05)
                now = time.time()
                if now - self.last_claude > CLAUDE_SILENCE_LIMIT:
                    self.stop_reason = f"Claude sent nothing for {CLAUDE_SILENCE_LIMIT} seconds"
                    break
                if frame is None:
                    self.touch.tick()
                    if now - before > STILL_PICTURE_LIMIT:
                        self._let_go()  # no new picture: never keep running blind
                    if not self.link.alive:
                        self.stop_reason = f"phone link lost: {self.link.error}"
                        break
                    continue
                frame_id = self.link.frame_id
                self._tick(frame, now, now - before)
                before = now
        except Exception as exc:
            self.stop_reason = f"{type(exc).__name__}: {exc}"
            self.on_error(self.stop_reason)
        finally:
            self.running = False
            self._let_go()

    def _optional(self, part, work):
        """Run a helpful but not essential part. A fault disables it for this match, visibly."""
        if part in self.faults:
            return None
        try:
            return work()
        except Exception as exc:
            self.faults[part] = f"{type(exc).__name__}: {exc}"
            self.on_error(f"{part} switched off: {self.faults[part]}")
            return None

    def _tick(self, frame, now, elapsed):
        try:
            state = self.tracker.update(self.vision.read(frame), now)
        except Exception as exc:
            self.bad_frames += 1
            self._let_go()
            if self.bad_frames >= MAX_BAD_FRAMES:
                raise RuntimeError(f"vision keeps failing: {exc}") from exc
            return
        self.bad_frames = 0
        self.state = state
        self.loops += 1
        self.phase_time[state.phase] += elapsed

        result = self.verifier.update(state, now)
        if result:
            self._optional("learning", lambda: self._learn(*result))
        if state.phase == "not_playing":  # menu, replay or cutscene: hands off
            self.no_pitch_since = self.no_pitch_since or now
            self._let_go()
            return
        self.no_pitch_since = None
        if self._optional("opponent model",
                          lambda: self.opponent.observe(state, self.engine.attack_direction, elapsed) or True):
            self.engine.advice = self._optional("opponent model", self.opponent.advice) or {}
        else:
            self.engine.advice = {}

        if state.confidence < PAUSE_BELOW:
            self.held_back["everything"] += 1
            self._let_go()
            return
        self.touch.tick()
        if self.touch.aiming:
            return  # keep the joystick on the target until the button is released
        options = self.engine.options(state)
        if self.touch.busy:  # a button is held: keep steering, press nothing else
            options = [d for d in options if d.action in STEERING]
        ready = [d for d in options if now - self._last.get(d.action, 0) >= MIN_GAP.get(d.action, 0)]
        dead = self.verifier.dead_controls()
        if state.confidence < CAREFUL_BELOW or dead:
            allowed = [d for d in ready if d.action not in dead
                       and (state.confidence >= CAREFUL_BELOW or d.action not in RISKY)]
            self.held_back["risky actions"] += len(allowed) < len(ready)
            ready = allowed
        if not ready:
            if not self.touch.busy:
                self._let_go()
            return
        decision = self._steady(max(ready, key=lambda d: d.score), ready, now)
        self.actions.execute(decision, wait=False)
        self._last[decision.action] = now
        self.verifier.started(decision, state, now)
        self.taken[decision.action] += 1
        if decision.action in MIN_GAP:
            self.recent.append(f"{decision.action}: {decision.reason}")

    def _steady(self, best, ready, now):
        """Keep running the same way unless another way is clearly better. Without this, small
        differences between frames made the joystick shake several times a second."""
        if best.action not in ("dribble", "sprint") or self.state.phase != "attack":
            return best
        if self.heading and now - self.heading[1] < 0.3:
            old = self.heading[0]
            same = [d for d in ready if d.action in ("dribble", "sprint")
                    and d.direction[0] * old[0] + d.direction[1] * old[1] > 0.9]
            if same:
                keep = max(same, key=lambda d: d.score)
                if keep.score > best.score - 0.001 - 0.05 * abs(best.score):
                    best = keep
        self.heading = (best.direction, now)
        return best

    def _learn(self, decision, outcome):
        """Compare the prediction with what happened."""
        action, chance = decision.action, decision.chance or 0.5
        self.recent.append(f"{action} {outcome} (predicted {chance:.0%})")
        self.trace.append({"time": round(time.time(), 1), "action": action, "predicted": round(chance, 2),
                           "outcome": outcome, "reason": decision.reason, "style": self.engine.style,
                           "moment": self.engine.situation.intent if self.engine.situation else None})
        if outcome == "no_effect":
            return  # says something about the button, nothing about the tactic
        record = self.weights.setdefault(action, {"tries": 0, "wins": 0, "expected": 0.0})
        record["tries"] += 1
        record["wins"] += int(outcome == "worked")
        # undo the correction, so that `expected` stays the raw prediction
        record["expected"] = round(record.get("expected", 0.0) + min(1.0, chance / self.engine.learned(action)), 3)

    def attention(self):
        """What Claude should look at now, most urgent first."""
        notes = []
        if self.no_pitch_since and time.time() - self.no_pitch_since > 8:
            notes.append("No pitch for over 8 seconds: a menu, pop-up or unexpected screen. Look at the picture.")
        for action in self.verifier.dead_controls():
            notes.append(f"'{action}' did nothing {self.verifier.silent[action]} times. Check that button's position.")
        if self.state and self.state.phase != "not_playing" and self.state.confidence < CAREFUL_BELOW:
            notes.append("The picture is uncertain: " + ", ".join(self.state.doubts))
        notes += [f"{part} is switched off: {why}" for part, why in self.faults.items()]
        return notes

    def explain(self):
        if not self.state or not self.state.ball:
            return {"moment": "unknown", "because": ["the ball is not visible"]}
        engine = DecisionEngine(self.weights, self.engine.style, self.engine.attack_direction)
        engine.lead, engine.minute, engine.advice = self.engine.lead, self.engine.minute, self.engine.advice
        return engine.explain(self.state)

    def report(self):
        state = self.state
        return {
            "running": self.running,
            "stopped_because": self.stop_reason,
            "needs_attention": self.attention(),
            "style": self.engine.style,
            "attacking": "right" if self.engine.attack_direction > 0 else "left",
            "decisions_per_second": round(self.loops / max(time.time() - self.began, 0.1), 1) if self.began else 0,
            "phase": state.phase if state else None,
            "moment": self.engine.situation.intent if self.engine.situation else None,
            "sees": None if not state else {
                "my_players": len(state.mine), "opponents": len(state.theirs),
                "ball": state.ball is not None and state.ball_seen_ago < 0.3,
                "progress_to_goal": state.progress, "confidence": state.confidence,
            },
            "seconds_by_phase": {k: round(v) for k, v in self.phase_time.items()},
            "actions_taken": dict(self.taken),
            "frames_held_back": dict(self.held_back),
            "estimated_success": self.verifier.counts,
            "opponent_habits": [f"{n} ({c:.0%} sure): {r}" for n, _, r, c in self.opponent.readings()],
            "recent": list(self.recent),
        }

    def new_match(self):
        """Clear the counters of one match. What was learned stays in the weights."""
        self._save_trace()
        self.verifier = Verifier()
        self.tracker = StateTracker(self.engine.attack_direction)
        self.opponent = OpponentModel()
        self.engine.lead, self.engine.minute, self.engine.advice = 0, None, {}
        for counter in (self.taken, self.phase_time, self.held_back, self.faults, self.recent):
            counter.clear()
