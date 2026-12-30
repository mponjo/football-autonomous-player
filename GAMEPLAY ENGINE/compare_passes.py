# passes from the ball's own movement only, so that recordings of the AI and traces of the bot are counted alike
import sys, math; sys.path.insert(0, 'GAMEPLAY ENGINE')
import numpy as np
from match_review import load, ROOT, TRACES
from attack_lessons import seen
def spells(R, who):
    s = []
    for r in R:
        mine = (r['p'] == 'attack') == (who == 'us')
        if s and (not mine or r['t'] - s[-1]['t'] > 1.8): yield s; s = []
        if mine: s.append(r)
    if s: yield s
def flights(s, who):
    """-> [(row at the start, row at the end, seconds held before)] and the seconds held at the end"""
    t = np.array([r['t'] for r in s]); g = np.arange(t[0], t[-1], .1)
    if len(g) < 8: return [], 0
    X = np.stack([np.interp(g, t, [r['b'][k] for r in s]) for k in (0, 1)], 1); V = np.zeros_like(X); V[1:-2] = (X[3:] - X[:-3]) / .3; v = np.hypot(*V.T); F = []; i = 0; came = 0
    row = lambda k: s[int(np.abs(t - g[k]).argmin())]
    while i < len(g) - 3:
        if v[i] < 8.5: i += 1; continue
        j = i
        while j + 1 < len(g) - 2 and v[j + 1] > 7 and (j - i < 3 or V[j + 1] @ V[i + 1] > .5 * v[j + 1] * v[i + 1]): j += 1
        if np.hypot(*(X[j] - X[i])) > 6: F.append((row(i), row(j), (i - came) * .1)); came = j
        i = j + 1
    return F, (len(g) - came) * .1
def show(n, files, who='us'):
    A, L = [], []
    for f in files:
        R = [r for r in load(f) if 'b' in r and 'me' in r and len(r['o']) > 5 and len(r['m']) > 5]
        for s in spells(R, who):
            T = s[-1]['t'] - s[0]['t']
            if T < 3: continue
            d = s[0]['s'] if who == 'us' else -s[0]['s']; F, last = flights(s, who); x = [seen(r['b'], d)[0] for r in s]; L.append((T, len(F), max(x), x[-1], x[0], last)); foes = lambda r: r['o'] if who == 'us' else r['m'] + ([r['me']] if r['a'] != 'watched' else [])
            for q, (a, b, h) in enumerate(F): A.append((seen(a['b'], d), seen(b['b'], d), h, min(math.dist(o, a['b']) for o in foes(a)), min(math.dist(o, b['b']) for o in foes(b)), s[-1]['t'] - b['t'] > 1.2))
    L = np.array(L); print(f"== {n}: {len(L)} spells, {np.median(L[:, 0]):.0f} s, {np.median(L[:, 1]):.0f} passes, one per {L[:, 0].sum() / max(1, L[:, 1].sum()):.1f} s; past 60 m {100 * (L[:, 2] > 60).mean():.0f}%, 70 m {100 * (L[:, 2] > 70).mean():.0f}%, 80 m {100 * (L[:, 2] > 80).mean():.0f}%; lost at {np.median(L[:, 3]):.0f} m after holding {np.median(L[:, 5]):.1f} s")
    for z, lo, hi in (('own <35', -9, 35), ('mid 35-60', 35, 60), ('att 60-80', 60, 80)):
        q = [p for p in A if lo <= p[0][0] < hi]
        if len(q) > 2: d = np.array([p[1][0] - p[0][0] for p in q]); w = np.array([abs(p[1][1] - p[0][1]) for p in q]); print(f"   {z:10}{len(q):4} held {np.median([p[2] for p in q]):.1f} s | {np.median(np.hypot(d, w)):2.0f} m, forward {np.median(d):+3.0f}, >5 m {100 * (d > 5).mean():2.0f}%, >12 m {100 * (d > 12).mean():2.0f}%, back {100 * (d < -5).mean():2.0f}% | kept {100 * np.mean([p[5] for p in q]):3.0f}% | foe {np.median([p[3] for p in q]):.1f} m, receiver {np.median([p[4] for p in q]):.1f} m, both under 4 m {100 * np.mean([p[4] < 4 for p in q]):.0f}%")
W = [f for f in sorted((ROOT / 'LOGS/watched').glob('ai_*.jsonl')) if f.stat().st_size > 60000]; T = lambda *n: [TRACES / (x + '.jsonl') for x in n]; old = T('20261230_055927', '20261230_061453', '20261230_063349', '20261230_092421')
if __name__ == '__main__':
    show('AI, 4 earlier matches', W[:-1]); show('AI against Santander', W[-1:]); show('bot against Santander', T('20261230_123011')); show('bot, four before', old); show('opponents of the AI', W[:-1], 'them'); show('opponents of the bot', old, 'them')