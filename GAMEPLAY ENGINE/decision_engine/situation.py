"""INTERPRET: name the moment (counter, keep the ball, danger) and say why."""
from dataclasses import dataclass, field


@dataclass
class Situation:
    intent: str = "build"       # build, counter, retain, contain, protect_goal, recover
    danger: float = 0.0         # 0 calm .. 1 critical
    reasons: list = field(default_factory=list)


def read_situation(state, forward):
    if state.phase not in ("attack", "defend") or not state.ball:
        return Situation("recover" if state.phase == "loose" else "build")
    height, ball = state.size[1], state.ball
    if state.phase == "attack":
        ahead_theirs = sum((x - ball[0]) * forward > 0 for x, _ in state.theirs)
        ahead_mine = sum((x - ball[0]) * forward > height * 0.05 for x, _ in state.mine)
        if state.possession_age < 4 and state.theirs and ahead_mine and ahead_theirs <= ahead_mine + 1:
            return Situation("counter", reasons=[
                f"ball won {state.possession_age:.0f}s ago", f"{ahead_mine} runners against {ahead_theirs} defenders"])
        if state.pressure < height * 0.12 and ahead_theirs > ahead_mine + 1:
            return Situation("retain", reasons=["under pressure", f"{ahead_theirs} opponents ahead of {ahead_mine} teammates"])
        return Situation("build", reasons=["the defence is set"])

    danger, reasons = 0.2, []
    if state.progress is not None and state.progress < 0.30:
        danger += 0.35
        reasons.append("ball close to my goal")
    if state.lateral is not None and abs(state.lateral - 0.5) < 0.2 and danger > 0.5:
        danger += 0.15
        reasons.append("ball in the centre")
    cover = sum((x - ball[0]) * forward < 0 for x, _ in state.mine)
    beyond = sum((x - ball[0]) * forward < 0 for x, _ in state.theirs)
    if state.mine and cover <= beyond:
        danger += 0.25
        reasons.append(f"only {cover} defenders behind the ball against {beyond} attackers")
    if len(state.theirs_vel) == len(state.theirs):
        runners = sum(vx * forward < -height * 0.12 and (p[0] - ball[0]) * forward < height * 0.1
                      for p, (vx, _) in zip(state.theirs, state.theirs_vel))
        if runners:
            danger += 0.15
            reasons.append(f"{runners} running at my goal")
    danger = min(1.0, danger)
    return Situation("protect_goal" if danger >= 0.6 else "contain", danger, reasons or ["the opponent is in front of my block"])
