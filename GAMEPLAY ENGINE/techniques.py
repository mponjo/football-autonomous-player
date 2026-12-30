"""The names of football techniques. The watcher (live.py) and the player (autoplay.py) use the same names,
so what is learned about a technique is about exactly the thing the bot can choose."""
import math

MOST = 1.5                                       # a proven technique may move a pass by so much, never more


def pass_names(ball, to, foes, side):
    """The techniques in one pass. side: 1 = the passing team attacks towards x = 105."""
    dx, dy = (to[0] - ball[0]) * side, abs(to[1] - ball[1])
    far = math.hypot(dx, dy)
    near = min((math.dist(o, ball) for o in foes), default=20)
    pressed = "pressed" if near < 4 else "watched" if near < 8 else "free"
    way = "back" if dx < -3 else "square" if dy > 2 * abs(dx) else "diagonal" if dy > 0.6 * dx else "straight"
    size = "short" if far < 12 else "middle" if far < 22 else "long"
    names = [f"pass:{pressed}:{way}:{size}"]
    deep = sorted((o[0] * side for o in foes), reverse=True)
    if len(deep) > 1 and dx > 5 and to[0] * side > deep[1] > ball[0] * side:
        names.append("pass:behind the last line")
    if dy > 25:
        names.append("pass:switch of sides")
    return names


def bonus(book, ball, to, foes, side):
    """What the proven techniques add to the worth of a pass (0 when none is proven)."""
    proven = (book or {}).get("techniques")
    if not proven:
        return 0.0
    return max(-MOST, min(MOST, sum(12 * proven.get(n, 0.0) for n in pass_names(ball, to, foes, side))))
